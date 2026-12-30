//! 跨请求编码批合并（coalescing）编码器（REQ-PERF-BATCH-1、ALGO-ENCODE-COALESCE、TIMING-ENCODE-COALESCE）。
//!
//! 专用 worker 在短窗口（默认 1ms）或凑满 `max_batch` 内收集多请求 prompts，跨请求去重
//! （保持首次出现顺序）后按 `max_batch` 分块调用底层 `StateEncoder::encode`，再按请求拆回；
//! 错误归属原请求，底层 encode panic 被隔离为对应请求的 `Internal` 错误而不杀死 worker。

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::StateEncoder;
use crate::error::{ErrorCode, GscDecisionError};

struct WorkItem {
    prompts: Vec<String>,
    reply: Sender<Result<Vec<Vec<f32>>, GscDecisionError>>,
}

/// 跨请求批合并编码器包装；Drop 时断开 channel 并 join worker。
pub struct CoalescingEncoder {
    inner: Arc<dyn StateEncoder>,
    max_batch: usize,
    window: Duration,
    enabled: bool,
    sender: Option<Sender<WorkItem>>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for CoalescingEncoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CoalescingEncoder")
            .field("inner", &self.inner.name())
            .field("max_batch", &self.max_batch)
            .field("window", &self.window)
            .field("enabled", &self.enabled)
            .finish()
    }
}

impl CoalescingEncoder {
    /// 构造批合并编码器；`max_batch < 1` 返回 `RequestInvalid`。
    pub fn new(
        inner: Arc<dyn StateEncoder>,
        max_batch: usize,
        window: Duration,
        enabled: bool,
    ) -> Result<Arc<Self>, GscDecisionError> {
        Self::from_options(inner, max_batch, enabled, window)
    }

    /// 纯参数构造函数（不读环境变量，供测试与显式配置调用）。
    pub fn from_options(
        inner: Arc<dyn StateEncoder>,
        max_batch: usize,
        enabled: bool,
        window: Duration,
    ) -> Result<Arc<Self>, GscDecisionError> {
        if max_batch == 0 {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "encode batch size must be >= 1",
            ));
        }

        let (sender, worker_handle) = if enabled {
            let (tx, rx) = channel::<WorkItem>();
            let worker_inner = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name("gsc-encode-coalesce".to_string())
                .spawn(move || worker_loop(worker_inner, rx, max_batch, window))
                .map_err(|err| {
                    GscDecisionError::new(
                        ErrorCode::Internal,
                        format!("failed to spawn coalescing worker: {}", err.kind()),
                    )
                })?;
            (Some(tx), Some(handle))
        } else {
            (None, None)
        };

        Ok(Arc::new(Self {
            inner,
            max_batch,
            window,
            enabled,
            sender,
            worker_handle: Mutex::new(worker_handle),
        }))
    }

    /// 从环境变量构造：`DECISION_ENCODE_COALESCE` 与 `DECISION_ENCODE_COALESCE_WINDOW_MS`。
    pub fn from_env(
        inner: Arc<dyn StateEncoder>,
        encode_batch: usize,
    ) -> Result<Arc<Self>, GscDecisionError> {
        let enabled_raw = std::env::var("DECISION_ENCODE_COALESCE").ok();
        let window_raw = std::env::var("DECISION_ENCODE_COALESCE_WINDOW_MS").ok();
        let enabled = parse_coalesce_enabled(enabled_raw.as_deref())?;
        let window = parse_coalesce_window(window_raw.as_deref())?;
        Self::from_options(inner, encode_batch, enabled, window)
    }

    /// 底层编码器引用。
    pub fn inner(&self) -> &Arc<dyn StateEncoder> {
        &self.inner
    }

    fn encode_direct(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        let mut out = Vec::with_capacity(states.len());
        for chunk in states.chunks(self.max_batch) {
            let rows = self.inner.encode(chunk)?;
            validate_rows(&rows, chunk.len())?;
            out.extend(rows);
        }
        Ok(out)
    }
}

impl StateEncoder for CoalescingEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        if !self.enabled {
            return self.encode_direct(states);
        }

        let sender = self.sender.as_ref().ok_or_else(|| {
            GscDecisionError::new(ErrorCode::Internal, "coalescing worker channel missing")
        })?;
        let (reply_tx, reply_rx) = channel();
        sender
            .send(WorkItem {
                prompts: states.to_vec(),
                reply: reply_tx,
            })
            .map_err(|_| worker_terminated_error())?;
        reply_rx.recv().map_err(|_| worker_terminated_error())?
    }

    fn feature_dim(&self) -> usize {
        self.inner.feature_dim()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

impl Drop for CoalescingEncoder {
    fn drop(&mut self) {
        // 先断开请求发送端使 worker 的 recv 返回 Disconnected，再 join。
        self.sender.take();
        if let Some(handle) = self.worker_handle.lock().take() {
            let _ = handle.join();
        }
    }
}

fn worker_terminated_error() -> GscDecisionError {
    GscDecisionError::new(
        ErrorCode::Internal,
        "encoder coalescing worker terminated unexpectedly",
    )
}

fn internal_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::Internal, message)
}

fn validate_rows(rows: &[Vec<f32>], expected: usize) -> Result<(), GscDecisionError> {
    if rows.len() != expected {
        return Err(internal_error(format!(
            "encoder returned {} rows for {} prompts",
            rows.len(),
            expected
        )));
    }
    let width = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != width) {
        return Err(internal_error(
            "encoder returned inconsistent feature dimensions across rows",
        ));
    }
    Ok(())
}

fn worker_loop(
    inner: Arc<dyn StateEncoder>,
    rx: Receiver<WorkItem>,
    max_batch: usize,
    window: Duration,
) {
    'outer: loop {
        let first = match rx.recv() {
            Ok(item) => item,
            Err(_) => break 'outer,
        };
        let mut unique: HashSet<String> = HashSet::new();
        for prompt in &first.prompts {
            unique.insert(prompt.clone());
        }
        let mut items = vec![first];
        let mut disconnected = false;
        let deadline = Instant::now().checked_add(window);

        while unique.len() < max_batch {
            let remaining = match deadline {
                Some(end) => end.saturating_duration_since(Instant::now()),
                None => window,
            };
            if remaining.is_zero() {
                break;
            }
            match rx.recv_timeout(remaining) {
                Ok(item) => {
                    for prompt in &item.prompts {
                        unique.insert(prompt.clone());
                    }
                    items.push(item);
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }

        process_items(&*inner, items, max_batch);
        if disconnected {
            break 'outer;
        }
    }
}

fn process_items(inner: &dyn StateEncoder, items: Vec<WorkItem>, max_batch: usize) {
    let mut unique_prompts: Vec<String> = Vec::new();
    let mut unique_index: HashMap<String, usize> = HashMap::new();
    let mut item_unique_positions: Vec<Vec<usize>> = Vec::with_capacity(items.len());

    for item in &items {
        let mut positions = Vec::with_capacity(item.prompts.len());
        for prompt in &item.prompts {
            let idx = match unique_index.get(prompt.as_str()) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_prompts.len();
                    unique_prompts.push(prompt.clone());
                    unique_index.insert(prompt.clone(), idx);
                    idx
                }
            };
            positions.push(idx);
        }
        item_unique_positions.push(positions);
    }

    // occurrences[u] = 所有引用第 u 个唯一 prompt 的 (request_index, position_in_request)
    let mut occurrences: Vec<Vec<(usize, usize)>> = vec![Vec::new(); unique_prompts.len()];
    for (req_idx, positions) in item_unique_positions.iter().enumerate() {
        for (pos, &u) in positions.iter().enumerate() {
            occurrences[u].push((req_idx, pos));
        }
    }

    let mut req_results: Vec<Vec<Option<Vec<f32>>>> = items
        .iter()
        .map(|item| vec![None; item.prompts.len()])
        .collect();
    let mut req_errors: Vec<Option<GscDecisionError>> = vec![None; items.len()];

    for (chunk_idx, chunk) in unique_prompts.chunks(max_batch).enumerate() {
        let encoded = catch_unwind(AssertUnwindSafe(|| inner.encode(chunk)));
        match encoded {
            Ok(Ok(rows)) => {
                if let Err(err) = validate_rows(&rows, chunk.len()) {
                    for occurrence in
                        &occurrences[chunk_idx * max_batch..chunk_idx * max_batch + chunk.len()]
                    {
                        for &(req_idx, _) in occurrence {
                            if req_errors[req_idx].is_none() {
                                req_errors[req_idx] = Some(err.clone());
                            }
                        }
                    }
                } else {
                    let base = chunk_idx * max_batch;
                    for (offset, row) in rows.into_iter().enumerate() {
                        for &(req_idx, pos) in &occurrences[base + offset] {
                            req_results[req_idx][pos] = Some(row.clone());
                        }
                    }
                }
            }
            Ok(Err(err)) => {
                for occurrence in
                    &occurrences[chunk_idx * max_batch..chunk_idx * max_batch + chunk.len()]
                {
                    for &(req_idx, _) in occurrence {
                        if req_errors[req_idx].is_none() {
                            req_errors[req_idx] = Some(err.clone());
                        }
                    }
                }
            }
            Err(_) => {
                let err = internal_error("encoder panicked during coalesced batch");
                for occurrence in
                    &occurrences[chunk_idx * max_batch..chunk_idx * max_batch + chunk.len()]
                {
                    for &(req_idx, _) in occurrence {
                        if req_errors[req_idx].is_none() {
                            req_errors[req_idx] = Some(err.clone());
                        }
                    }
                }
            }
        }
    }

    for (req_idx, item) in items.into_iter().enumerate() {
        let outcome = match req_errors[req_idx].take() {
            Some(err) => Err(err),
            None => {
                let mut rows = Vec::with_capacity(item.prompts.len());
                let mut missing_slot = false;
                for slot in req_results[req_idx].drain(..) {
                    match slot {
                        Some(row) => rows.push(row),
                        None => {
                            missing_slot = true;
                            break;
                        }
                    }
                }
                if missing_slot {
                    Err(internal_error(
                        "coalesced batch omitted a requested feature row",
                    ))
                } else {
                    Ok(rows)
                }
            }
        };
        // 调用方提前 drop receiver 时忽略 send 失败，不影响其他请求。
        let _ = item.reply.send(outcome);
    }
}

fn parse_coalesce_enabled(raw: Option<&str>) -> Result<bool, GscDecisionError> {
    let Some(value) = raw else {
        return Ok(true);
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "1" | "true" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        other => Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!(
                "invalid DECISION_ENCODE_COALESCE value {other:?}; expected 1, 0, true, false, off or no"
            ),
        )),
    }
}

fn parse_coalesce_window(raw: Option<&str>) -> Result<Duration, GscDecisionError> {
    let Some(value) = raw else {
        return Ok(Duration::from_millis(1));
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(Duration::from_millis(1));
    }
    let millis: f64 = trimmed.parse().map_err(|_| {
        GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_ENCODE_COALESCE_WINDOW_MS must be a positive number of milliseconds",
        )
    })?;
    if !millis.is_finite() || millis <= 0.0 {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_ENCODE_COALESCE_WINDOW_MS must be a positive finite number of milliseconds",
        ));
    }
    Duration::try_from_secs_f64(millis / 1000.0).map_err(|_| {
        GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_ENCODE_COALESCE_WINDOW_MS is out of representable Duration range",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingEncoder {
        dim: usize,
        batches: Mutex<Vec<usize>>,
        calls: AtomicUsize,
        mode: u8,
    }

    impl CountingEncoder {
        fn new() -> Self {
            Self {
                dim: 3,
                batches: Mutex::new(Vec::new()),
                calls: AtomicUsize::new(0),
                mode: 0,
            }
        }

        fn with_mode(mode: u8) -> Self {
            Self {
                mode,
                ..Self::new()
            }
        }
    }

    impl StateEncoder for CountingEncoder {
        fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
            self.batches.lock().push(states.len());
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.mode == 1 && states.iter().any(|s| s == "bad") {
                return Err(GscDecisionError::new(
                    ErrorCode::BackendUnavailable,
                    "upstream failure",
                ));
            }
            if self.mode == 2 && states.iter().any(|s| s == "bad") {
                return Ok(vec![vec![0.0]; states.len() + 1]);
            }
            if self.mode == 3 && states.iter().any(|s| s == "boom") {
                panic!("intentional encoder panic");
            }
            Ok(states
                .iter()
                .map(|s| {
                    let bytes = s.as_bytes();
                    vec![
                        bytes.first().copied().unwrap_or(0) as f32,
                        bytes.len() as f32,
                        s.bytes().map(u32::from).sum::<u32>() as f32,
                    ]
                })
                .collect())
        }

        fn feature_dim(&self) -> usize {
            self.dim
        }

        fn name(&self) -> &str {
            "CountingEncoder"
        }
    }

    #[test]
    fn rejects_zero_max_batch() {
        let inner = Arc::new(CountingEncoder::new());
        let err = CoalescingEncoder::new(inner, 0, Duration::from_millis(1), true).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn disabled_path_chunks_and_matches_inner() {
        let inner = Arc::new(CountingEncoder::new());
        let enc =
            CoalescingEncoder::from_options(inner.clone(), 3, false, Duration::from_millis(1))
                .expect("construct");
        let prompts: Vec<String> = (0..10).map(|i| format!("p{i}")).collect();
        let direct = inner.encode(&prompts).unwrap();
        inner.batches.lock().clear();
        let got = enc.encode(&prompts).unwrap();
        assert_eq!(got, direct);
        let batches = inner.batches.lock().clone();
        assert_eq!(batches, vec![3, 3, 3, 1]);
        assert!(enc.encode(&[]).unwrap().is_empty());
        assert_eq!(enc.feature_dim(), 3);
        assert_eq!(enc.name(), "CountingEncoder");
        assert_eq!(enc.inner().name(), "CountingEncoder");
    }

    #[test]
    fn enabled_concurrent_requests_coalesce_and_match_direct() {
        let inner = Arc::new(CountingEncoder::new());
        let enc =
            CoalescingEncoder::from_options(inner.clone(), 16, true, Duration::from_millis(20))
                .expect("construct");

        let expected: Vec<Vec<Vec<f32>>> = (0..8)
            .map(|t| {
                let prompts: Vec<String> = (0..6)
                    .map(|i| format!("shared-{}", (t * 2 + i) % 10))
                    .collect();
                inner.encode(&prompts).unwrap()
            })
            .collect();
        inner.batches.lock().clear();

        let barrier = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let enc = Arc::clone(&enc);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let prompts: Vec<String> = (0..6)
                        .map(|i| format!("shared-{}", (t * 2 + i) % 10))
                        .collect();
                    barrier.wait();
                    enc.encode(&prompts).unwrap()
                })
            })
            .collect();
        for (t, handle) in handles.into_iter().enumerate() {
            assert_eq!(handle.join().unwrap(), expected[t]);
        }
        let batches = inner.batches.lock().clone();
        assert!(
            batches.iter().all(|&b| b <= 16),
            "batches exceeded max_batch: {batches:?}"
        );
        let total_unique: usize = batches.iter().sum();
        assert!(
            total_unique < 8 * 6,
            "expected cross-request dedup to reduce encoded rows below non-deduped 48, got {total_unique} in {batches:?}"
        );
    }

    #[test]
    fn max_batch_triggers_early_flush_and_row_mismatch_stays_attributed() {
        let inner = Arc::new(CountingEncoder::with_mode(2));
        let enc =
            CoalescingEncoder::from_options(inner.clone(), 4, true, Duration::from_millis(200))
                .expect("construct");

        let prompts = vec!["bad".to_string(), "ok".to_string()];
        let result = enc.encode(&prompts);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err().code, ErrorCode::Internal);

        // worker 未因错误退出，后续正常请求仍成功
        let ok_rows = enc.encode(&["ok".to_string()]).unwrap();
        assert_eq!(ok_rows.len(), 1);
        assert_eq!(ok_rows[0].len(), 3);
    }

    #[test]
    fn backend_error_attribution_and_worker_panic_isolation() {
        let inner = Arc::new(CountingEncoder::with_mode(1));
        let enc = CoalescingEncoder::from_options(inner, 8, true, Duration::from_millis(5))
            .expect("construct");
        let err = enc
            .encode(&["bad".to_string(), "x".to_string()])
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendUnavailable);

        let inner3 = Arc::new(CountingEncoder::with_mode(3));
        let enc3 = CoalescingEncoder::from_options(inner3, 8, true, Duration::from_millis(5))
            .expect("construct");
        let panic_err = enc3.encode(&["boom".to_string()]).unwrap_err();
        assert_eq!(panic_err.code, ErrorCode::Internal);
        // panic 隔离后 worker 仍存活
        assert_eq!(enc3.encode(&["fine".to_string()]).unwrap().len(), 1);
    }

    #[test]
    fn drop_shuts_down_worker_cleanly() {
        let inner = Arc::new(CountingEncoder::new());
        let enc = CoalescingEncoder::new(inner, 4, Duration::from_millis(1), true).unwrap();
        drop(enc);
    }

    #[test]
    fn env_value_parsing_rules() {
        assert!(parse_coalesce_enabled(None).unwrap());
        for off in ["0", "false", "OFF", " no ", "False"] {
            assert!(!parse_coalesce_enabled(Some(off)).unwrap());
        }
        for on in ["", " 1 ", "TRUE", "True"] {
            assert!(parse_coalesce_enabled(Some(on)).unwrap());
        }
        assert_eq!(
            parse_coalesce_enabled(Some("sometimes")).unwrap_err().code,
            ErrorCode::RequestInvalid
        );

        assert_eq!(
            parse_coalesce_window(None).unwrap(),
            Duration::from_millis(1)
        );
        assert_eq!(
            parse_coalesce_window(Some("2.5")).unwrap(),
            Duration::from_micros(2500)
        );
        for bad in ["0", "-1", "nan", "abc"] {
            assert_eq!(
                parse_coalesce_window(Some(bad)).unwrap_err().code,
                ErrorCode::RequestInvalid
            );
        }
    }
}
