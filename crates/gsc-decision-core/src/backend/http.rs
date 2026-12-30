//! 外部 SystemOne 协议后端（REQ-CASCADE-HTTP-3）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/http.py`（v1.16.4）。
//! 兼容任何提供 `POST /v1/systemone` 的服务（Clef、SGLang、vLLM 等）。
//!
//! 超时与重试：`timeout` 是**整次 `decide` 调用的预算**，不是单次操作的预算——
//! 所有尝试共享它，避免挂死的外部服务把请求拖过给定时间。只重试有意义的情况：
//! 网络错误、超时、429 与 5xx（[`RETRY_STATUS`]）；4xx 是协议错误，重试无益。
//! 请求体（state/images）不进入日志或错误消息。

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::backend::protocol::{answer_to_result, spec_to_request};
use crate::backend::{
    Backend, BackendResult, Capabilities, MediaInput, MediaItem, IMAGE, TEXT, VIDEO,
};
use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;

/// 默认总超时（秒）。
pub const DEFAULT_TIMEOUT: f64 = 60.0;
/// 默认额外重试次数（参考实现 `DEFAULT_RETRIES`；`retries=1` 表示最多 2 次尝试）。
pub const DEFAULT_RETRIES: usize = 1;
/// 两次尝试之间的退避（秒）；不超过剩余预算。
pub const RETRY_BACKOFF: f64 = 0.2;
/// 值得重试的 HTTP 状态：过载与瞬时拒绝。
pub const RETRY_STATUS: [u16; 5] = [429, 500, 502, 503, 504];
/// 就绪探测超时（秒）：探针不应阻塞负载均衡。
pub const READY_PROBE_TIMEOUT: f64 = 1.0;
/// 总预算内的连接建立超时（秒）。
pub const CONNECT_TIMEOUT: f64 = 10.0;

fn backend_error(
    model: &str,
    message: impl Into<String>,
    status_code: Option<u16>,
) -> GscDecisionError {
    let mut error = GscDecisionError::new(ErrorCode::BackendUnavailable, message.into());
    let extra = error.extra.get_or_insert_with(Map::new);
    extra.insert("backend".to_string(), Value::String(model.to_string()));
    extra.insert(
        "status_code".to_string(),
        status_code
            .map(|code| Value::Number(serde_json::Number::from(u64::from(code))))
            .unwrap_or(Value::Null),
    );
    error
}

fn config_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

/// `reqwest::Error` 归入 Python 异常类名风格的错误类别（仅类名，不含请求体）。
fn transport_class(error: &reqwest::Error) -> &'static str {
    if error.is_timeout() {
        "TimeoutException"
    } else if error.is_connect() {
        "ConnectError"
    } else if error.is_body() || error.is_decode() {
        "StreamError"
    } else {
        "RequestError"
    }
}

/// Python `f"{value:g}"` 的最小等价：整数不带 `.0`，其余用最短十进制。
fn format_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value == f64::INFINITY {
        return "inf".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "-inf".to_string();
    }
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{value:.0}")
    } else {
        format!("{value}")
    }
}

fn python_list(items: &[String]) -> String {
    let body = items
        .iter()
        .map(|item| format!("'{item}'"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{body}]")
}

fn media_to_json(items: &[MediaItem]) -> Vec<Value> {
    items
        .iter()
        .map(|item| match item {
            MediaItem::Text(text) => Value::String(text.clone()),
            // 参考实现的 HTTP 后端原样透传列表；Python 的 bytes 进入 JSON 会
            // 失败，Rust 侧用标准 base64 文本保持协议 JSON 可序列化。
            MediaItem::Bytes(bytes) => {
                Value::String(base64::engine::general_purpose::STANDARD.encode(bytes))
            }
        })
        .collect()
}

/// 解析 `DECISION_BACKEND_MODALITIES`：逗号分隔、去空白、小写。
///
/// 空串回到 `("text",)`；未知模态报错（保持参考实现的顺序，不去重）。
pub fn parse_modalities(value: &str) -> Result<Vec<String>, GscDecisionError> {
    let parts: Vec<String> = value
        .split(',')
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect();
    let allowed = [TEXT, IMAGE, VIDEO];
    let mut unknown: Vec<String> = parts
        .iter()
        .filter(|part| !allowed.contains(&part.as_str()))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        unknown.dedup();
        return Err(config_error(format!(
            "unknown modalities: {}",
            python_list(&unknown)
        )));
    }
    if parts.is_empty() {
        return Ok(vec![TEXT.to_string()]);
    }
    Ok(parts)
}

/// 外部 SystemOne 后端。
///
/// `name()` 返回模型名（参考实现 `self.name = model`）；`decide` 发送
/// `POST {base}/v1/systemone` 并校验 `answers` 与 `usage`。
pub struct HttpSystemOneBackend {
    base_url: String,
    model: String,
    modalities: BTreeSet<String>,
    timeout: Duration,
    timeout_secs: f64,
    retries: usize,
    client: reqwest::blocking::Client,
    closed: AtomicBool,
}

impl HttpSystemOneBackend {
    /// 构造后端：`timeout_secs` 必须 > 0；`retries` 为额外重试次数（≥ 0）。
    ///
    /// 连接超时为 [`CONNECT_TIMEOUT`]；总预算通过每次尝试的请求超时传入。
    pub fn new(
        base_url: &str,
        model: &str,
        modalities: &[String],
        timeout_secs: f64,
        retries: usize,
    ) -> Result<Self, GscDecisionError> {
        if !timeout_secs.is_finite() || timeout_secs <= 0.0 {
            return Err(config_error(format!(
                "timeout must be > 0, got {}",
                format_g(timeout_secs)
            )));
        }
        if base_url.trim().is_empty() {
            return Err(config_error("base_url must not be empty"));
        }
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs_f64(CONNECT_TIMEOUT))
            .timeout(Duration::from_secs_f64(timeout_secs))
            .build()
            .map_err(|error| GscDecisionError::new(ErrorCode::Internal, transport_class(&error)))?;
        let modality_set: BTreeSet<String> = modalities
            .iter()
            .map(|item| item.trim().to_ascii_lowercase())
            .filter(|item| !item.is_empty())
            .collect();
        Ok(Self {
            base_url: base_url.trim().trim_end_matches('/').to_string(),
            model: model.to_string(),
            modalities: modality_set,
            timeout: Duration::from_secs_f64(timeout_secs),
            timeout_secs,
            retries,
            client,
            closed: AtomicBool::new(false),
        })
    }

    /// 构造请求体 `{model, state, questions, images?, videos?, media_kwargs?}`。
    fn build_payload(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Value {
        let mut payload = Map::new();
        payload.insert("model".to_string(), Value::String(self.model.clone()));
        payload.insert("state".to_string(), Value::String(state.to_string()));
        let mut question_map = Map::new();
        for (name, spec) in questions {
            question_map.insert(name.clone(), spec_to_request(spec));
        }
        payload.insert("questions".to_string(), Value::Object(question_map));
        if let Some(images) = &media.images {
            payload.insert("images".to_string(), Value::Array(media_to_json(images)));
        }
        if let Some(videos) = &media.videos {
            payload.insert("videos".to_string(), Value::Array(media_to_json(videos)));
        }
        if let Some(kwargs) = &media.media_kwargs {
            payload.insert("media_kwargs".to_string(), Value::Object(kwargs.clone()));
        }
        Value::Object(payload)
    }

    /// 带总预算的 POST（参考实现 `_post`）：最多 `retries + 1` 次尝试。
    fn post_with_budget(
        &self,
        payload: &Value,
    ) -> Result<reqwest::blocking::Response, GscDecisionError> {
        let url = format!("{}/v1/systemone", self.base_url);
        let deadline = Instant::now() + self.timeout;
        let mut last: Option<GscDecisionError> = None;
        for attempt in 0..=self.retries {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining <= Duration::ZERO {
                break;
            }
            let response = self
                .client
                .post(&url)
                .json(payload)
                .timeout(remaining)
                .send();
            match response {
                Err(error) => {
                    let message = format!("{}: {}", self.model, transport_class(&error));
                    if attempt < self.retries {
                        last = Some(backend_error(&self.model, message, None));
                        backoff(deadline);
                        continue;
                    }
                    return Err(backend_error(&self.model, message, None));
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if RETRY_STATUS.contains(&status) && attempt < self.retries {
                        last = Some(backend_error(
                            &self.model,
                            format!("{}: HTTP {status}", self.model),
                            Some(status),
                        ));
                        backoff(deadline);
                        continue;
                    }
                    if status >= 400 {
                        return Err(backend_error(
                            &self.model,
                            format!("{}: HTTP {status}", self.model),
                            Some(status),
                        ));
                    }
                    return Ok(resp);
                }
            }
        }
        if let Some(error) = last {
            return Err(error);
        }
        Err(backend_error(
            &self.model,
            format!(
                "{}: timeout budget {}s exhausted",
                self.model,
                format_g(self.timeout_secs)
            ),
            None,
        ))
    }

    fn decide_inner(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        let payload = self.build_payload(state, questions, media);
        let response = self.post_with_budget(&payload)?;
        let status = Some(response.status().as_u16());
        let body: Value = response.json().map_err(|_| {
            backend_error(
                &self.model,
                format!("{}: invalid JSON in /v1/systemone response", self.model),
                status,
            )
        })?;
        let Value::Object(body) = body else {
            return Err(backend_error(
                &self.model,
                format!("{}: /v1/systemone response must be an object", self.model),
                status,
            ));
        };
        let answers = match body.get("answers") {
            Some(Value::Object(map)) => map,
            _ => {
                return Err(backend_error(
                    &self.model,
                    format!(
                        "{}: /v1/systemone response has no answers object",
                        self.model
                    ),
                    status,
                ));
            }
        };
        let mut decisions: IndexMap<String, crate::schema::DecisionResult> = IndexMap::new();
        for (name, answer) in answers {
            let result = answer_to_result(answer).map_err(|_| {
                backend_error(
                    &self.model,
                    format!("{}: invalid answer for question '{name}'", self.model),
                    status,
                )
            })?;
            decisions.insert(name.clone(), result);
        }
        let usage_map = match body.get("usage") {
            None => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return Err(backend_error(
                    &self.model,
                    format!("{}: usage must be an object", self.model),
                    status,
                ));
            }
        };
        if let Some(escalated) = usage_map.get("escalated") {
            if !escalated.is_null() {
                let valid = escalated
                    .as_number()
                    .and_then(serde_json::Number::as_u64)
                    .is_some();
                if !valid {
                    return Err(backend_error(
                        &self.model,
                        format!("{}: usage.escalated must be a non-negative int", self.model),
                        status,
                    ));
                }
            }
        }
        if let Some(trained) = usage_map.get("trained") {
            if !trained.is_null() && !trained.is_boolean() {
                return Err(backend_error(
                    &self.model,
                    format!("{}: usage.trained must be bool or null", self.model),
                    status,
                ));
            }
        }
        if let Some(reason) = usage_map.get("reason") {
            if !reason.is_null() && !reason.is_string() {
                return Err(backend_error(
                    &self.model,
                    format!("{}: usage.reason must be a string", self.model),
                    status,
                ));
            }
        }
        let mut usage: IndexMap<String, Value> = IndexMap::new();
        for (key, value) in usage_map {
            usage.insert(key, value);
        }
        Ok(BackendResult { decisions, usage })
    }
}

/// 退避 `min(RETRY_BACKOFF, deadline - now)`；预算耗尽则不睡。
fn backoff(deadline: Instant) {
    let pause = deadline
        .saturating_duration_since(Instant::now())
        .min(Duration::from_secs_f64(RETRY_BACKOFF));
    if !pause.is_zero() {
        std::thread::sleep(pause);
    }
}

impl Backend for HttpSystemOneBackend {
    fn name(&self) -> &str {
        &self.model
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            modalities: self.modalities.clone(),
            accepts_feedback: false,
        }
    }

    /// 就绪：未关闭且外部服务对 `GET {base}/health` 的响应状态 < 500。
    ///
    /// 探针超时 `min(READY_PROBE_TIMEOUT, timeout)` 且不重试。
    fn readiness(&self) -> Value {
        let mut report = Map::new();
        report.insert("backend".to_string(), Value::String(self.model.clone()));
        report.insert("remote".to_string(), Value::String(self.base_url.clone()));
        report.insert(
            "timeout".to_string(),
            Value::Number(
                serde_json::Number::from_f64(self.timeout_secs)
                    .unwrap_or(serde_json::Number::from(0_u64)),
            ),
        );
        if self.closed.load(Ordering::SeqCst) {
            report.insert("ready".to_string(), Value::Bool(false));
            report.insert(
                "reason".to_string(),
                Value::String("client closed".to_string()),
            );
            return Value::Object(report);
        }
        let probe_timeout = Duration::from_secs_f64(self.timeout_secs.min(READY_PROBE_TIMEOUT));
        let url = format!("{}/health", self.base_url);
        match self.client.get(&url).timeout(probe_timeout).send() {
            Ok(resp) => {
                let status = resp.status().as_u16();
                report.insert("ready".to_string(), Value::Bool(status < 500));
                report.insert(
                    "remote_status".to_string(),
                    Value::Number(serde_json::Number::from(u64::from(status))),
                );
            }
            Err(error) => {
                report.insert("ready".to_string(), Value::Bool(false));
                report.insert(
                    "reason".to_string(),
                    Value::String(transport_class(&error).to_string()),
                );
            }
        }
        Value::Object(report)
    }

    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        self.decide_inner(state, questions, media)
    }

    /// 外部服务按状态逐个调用（协议没有批量接口）。
    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        let mut results = Vec::with_capacity(states.len());
        for state in states {
            results.push(self.decide_inner(state, questions, media)?);
        }
        Ok(results)
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::QuestionSpec;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize as TestAtomicUsize;

    fn noul_question() -> QuestionSpec {
        QuestionSpec::Noul {
            instructions: "?".to_string(),
            criteria: None,
        }
    }

    fn questions() -> IndexMap<String, QuestionSpec> {
        let mut map = IndexMap::new();
        map.insert("q".to_string(), noul_question());
        map
    }

    fn answer_json() -> &'static str {
        r#"{"answers":{"q":{"type":"noul","probability":0.7,"confidence":0.7}},"usage":{"trained":false,"escalated":1}}"#
    }

    /// 极简 HTTP/1.1 测试服务：按请求序号返回预置响应，捕获最后请求体。
    struct TestServer {
        url: String,
        _responses: std::sync::Arc<std::sync::Mutex<Vec<(u16, String)>>>,
        calls: std::sync::Arc<TestAtomicUsize>,
        last_body: std::sync::Arc<std::sync::Mutex<String>>,
    }

    impl TestServer {
        fn start(responses: Vec<(u16, String)>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
            let addr = listener.local_addr().expect("local addr");
            let responses = std::sync::Arc::new(std::sync::Mutex::new(responses));
            let calls = std::sync::Arc::new(TestAtomicUsize::new(0));
            let last_body = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
            let responses_clone = responses.clone();
            let calls_clone = calls.clone();
            let body_clone = last_body.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    let index = calls_clone.fetch_add(1, Ordering::SeqCst);
                    let mut raw = Vec::new();
                    let mut buf = [0_u8; 4096];
                    loop {
                        let read = match stream.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(read) => read,
                        };
                        raw.extend_from_slice(&buf[..read]);
                        let text = String::from_utf8_lossy(&raw);
                        if let Some(header_end) = text.find("\r\n\r\n") {
                            let headers = &text[..header_end];
                            let length: usize = headers
                                .lines()
                                .find_map(|line| {
                                    let (name, value) = line.split_once(':')?;
                                    name.eq_ignore_ascii_case("content-length")
                                        .then(|| value.trim().parse::<usize>().ok())
                                        .flatten()
                                })
                                .unwrap_or(0);
                            if raw.len() >= header_end + 4 + length {
                                let body = &raw[header_end + 4..header_end + 4 + length];
                                *body_clone.lock().expect("body lock") =
                                    String::from_utf8_lossy(body).into_owned();
                                break;
                            }
                        }
                    }
                    let (status, body) = {
                        let guard = responses_clone.lock().expect("responses lock");
                        guard
                            .get(index)
                            .cloned()
                            .or_else(|| guard.last().cloned())
                            .unwrap_or((500, "{}".to_string()))
                    };
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        503 => "Service Unavailable",
                        _ => "Error",
                    };
                    let response = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                }
            });
            Self {
                url: format!("http://{addr}"),
                _responses: responses,
                calls,
                last_body,
            }
        }
    }

    #[test]
    fn parse_modalities_matches_reference() {
        assert_eq!(
            parse_modalities("text, image").expect("valid"),
            vec!["text".to_string(), "image".to_string()]
        );
        assert_eq!(
            parse_modalities(" TEXT , video ,").expect("valid"),
            vec!["text".to_string(), "video".to_string()]
        );
        assert_eq!(
            parse_modalities("").expect("empty"),
            vec!["text".to_string()]
        );
        assert_eq!(
            parse_modalities(" , ").expect("blank"),
            vec!["text".to_string()]
        );
        let error = parse_modalities("text,audio").expect_err("unknown modality");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("unknown modalities: ['audio']"));
    }

    #[test]
    fn constructor_validates_timeout() {
        let error =
            match HttpSystemOneBackend::new("http://remote", "m", &[TEXT.to_string()], 0.0, 1) {
                Err(error) => error,
                Ok(_) => panic!("zero timeout"),
            };
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("timeout must be > 0, got 0"));
        let error =
            match HttpSystemOneBackend::new("http://remote", "m", &[TEXT.to_string()], -1.0, 1) {
                Err(error) => error,
                Ok(_) => panic!("negative timeout"),
            };
        assert!(error.message.contains("got -1"));
        let error =
            match HttpSystemOneBackend::new("http://remote", "m", &[TEXT.to_string()], f64::NAN, 1)
            {
                Err(error) => error,
                Ok(_) => panic!("nan timeout"),
            };
        assert!(error.message.contains("nan"));
        let backend = HttpSystemOneBackend::new("http://remote/", "m", &[TEXT.to_string()], 5.0, 0)
            .expect("valid backend");
        assert_eq!(backend.name(), "m");
        assert_eq!(backend.base_url, "http://remote");
        assert!(backend.capabilities().modalities.contains(TEXT));
        assert!(!backend.capabilities().accepts_feedback);
    }

    #[test]
    fn payload_includes_media_only_when_present() {
        let backend =
            HttpSystemOneBackend::new("http://remote", "model-a", &[TEXT.to_string()], 5.0, 0)
                .expect("backend");
        let plain = backend.build_payload("s", &questions(), &MediaInput::default());
        assert_eq!(plain["model"], "model-a");
        assert_eq!(plain["state"], "s");
        assert_eq!(plain["questions"]["q"]["type"], "noul");
        assert!(plain.get("images").is_none());
        assert!(plain.get("videos").is_none());
        assert!(plain.get("media_kwargs").is_none());

        let mut kwargs = Map::new();
        kwargs.insert("max_frames".to_string(), Value::from(8));
        let media = MediaInput {
            images: Some(vec![
                MediaItem::Text("a.png".to_string()),
                MediaItem::Bytes(b"hi".to_vec()),
            ]),
            videos: Some(vec![MediaItem::Text("v.mp4".to_string())]),
            media_kwargs: Some(kwargs),
        };
        let payload = backend.build_payload("s", &questions(), &media);
        assert_eq!(payload["images"], serde_json::json!(["a.png", "aGk="]));
        assert_eq!(payload["videos"], serde_json::json!(["v.mp4"]));
        assert_eq!(
            payload["media_kwargs"],
            serde_json::json!({"max_frames": 8})
        );
    }

    #[test]
    fn decide_posts_and_parses_answers_and_usage() {
        let server = TestServer::start(vec![(200, answer_json().to_string())]);
        let backend = HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 1)
            .expect("backend");
        let result = backend
            .decide("state text", &questions(), &MediaInput::default())
            .expect("decide");
        assert_eq!(server.calls.load(Ordering::SeqCst), 1);
        let body: Value =
            serde_json::from_str(&server.last_body.lock().expect("body")).expect("json");
        assert_eq!(body["model"], "remote");
        assert_eq!(body["state"], "state text");
        assert_eq!(body["questions"]["q"]["type"], "noul");
        assert_eq!(result.decisions["q"].confidence(), 0.7);
        assert_eq!(result.usage.get("trained"), Some(&Value::Bool(false)));
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(1)));
    }

    #[test]
    fn retries_transient_status_once() {
        let server = TestServer::start(vec![
            (503, "{}".to_string()),
            (200, answer_json().to_string()),
        ]);
        let backend = HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 1)
            .expect("backend");
        let result = backend
            .decide("state", &questions(), &MediaInput::default())
            .expect("retry succeeds");
        assert_eq!(server.calls.load(Ordering::SeqCst), 2);
        assert_eq!(result.decisions["q"].confidence(), 0.7);
    }

    #[test]
    fn does_not_retry_client_errors_and_reports_status() {
        let server = TestServer::start(vec![(400, "{\"error\":\"bad\"}".to_string())]);
        let backend = HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 2)
            .expect("backend");
        let error = backend
            .decide("secret state text", &questions(), &MediaInput::default())
            .expect_err("400 fails");
        assert_eq!(error.code, ErrorCode::BackendUnavailable);
        assert_eq!(server.calls.load(Ordering::SeqCst), 1);
        assert!(error.message.contains("remote: HTTP 400"));
        assert!(!error.message.contains("secret state text"));
        let extra = error.extra.expect("extra");
        assert_eq!(extra.get("status_code"), Some(&Value::from(400)));
        assert_eq!(extra.get("backend"), Some(&Value::from("remote")));
    }

    #[test]
    fn zero_retries_fails_fast_on_retry_status() {
        let server = TestServer::start(vec![(503, "{}".to_string())]);
        let backend = HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 0)
            .expect("backend");
        let error = backend
            .decide("state", &questions(), &MediaInput::default())
            .expect_err("503 fails");
        assert_eq!(server.calls.load(Ordering::SeqCst), 1);
        let extra = error.extra.expect("extra");
        assert_eq!(extra.get("status_code"), Some(&Value::from(503)));
    }

    #[test]
    fn decide_many_calls_once_per_state() {
        let server = TestServer::start(vec![
            (200, answer_json().to_string()),
            (200, answer_json().to_string()),
        ]);
        let backend = HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 0)
            .expect("backend");
        let results = backend
            .decide_many(
                &["a".to_string(), "b".to_string()],
                &questions(),
                &MediaInput::default(),
            )
            .expect("decide_many");
        assert_eq!(results.len(), 2);
        assert_eq!(server.calls.load(Ordering::SeqCst), 2);
        let empty = backend
            .decide_many(&[], &questions(), &MediaInput::default())
            .expect("empty batch");
        assert!(empty.is_empty());
        assert_eq!(server.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn invalid_response_shapes_are_backend_unavailable() {
        let cases = [
            ("not json", "invalid JSON"),
            ("[1,2]", "must be an object"),
            (r#"{"usage":{}}"#, "has no answers object"),
            (r#"{"answers":{},"usage":[]}"#, "usage must be an object"),
            (
                r#"{"answers":{},"usage":{"escalated":-1}}"#,
                "usage.escalated must be a non-negative int",
            ),
            (
                r#"{"answers":{},"usage":{"escalated":true}}"#,
                "usage.escalated must be a non-negative int",
            ),
            (
                r#"{"answers":{},"usage":{"trained":"yes"}}"#,
                "usage.trained must be bool or null",
            ),
            (
                r#"{"answers":{},"usage":{"reason":5}}"#,
                "usage.reason must be a string",
            ),
            (
                r#"{"answers":{"q":{"type":"noul"}}}"#,
                "invalid answer for question 'q'",
            ),
        ];
        for (body, needle) in cases {
            let server = TestServer::start(vec![(200, body.to_string())]);
            let backend =
                HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 0)
                    .expect("backend");
            let error = backend
                .decide("state", &questions(), &MediaInput::default())
                .expect_err(body);
            assert_eq!(error.code, ErrorCode::BackendUnavailable, "case {body}");
            assert!(
                error.message.contains(needle),
                "case {body}: {}",
                error.message
            );
            let extra = error.extra.expect("extra");
            assert_eq!(extra.get("status_code"), Some(&Value::from(200)));
        }
    }

    #[test]
    fn readiness_probes_health_and_reports_status() {
        let server = TestServer::start(vec![(200, "{}".to_string())]);
        let backend = HttpSystemOneBackend::new(&server.url, "remote", &[TEXT.to_string()], 5.0, 1)
            .expect("backend");
        let report = backend.readiness();
        assert_eq!(report["ready"], Value::Bool(true));
        assert_eq!(report["remote_status"], Value::from(200));
        assert_eq!(report["backend"], Value::from("remote"));
        assert_eq!(report["remote"], Value::from(server.url.as_str()));
        assert_eq!(report["timeout"], Value::from(5.0));

        let unavailable = TestServer::start(vec![(503, "{}".to_string())]);
        let backend =
            HttpSystemOneBackend::new(&unavailable.url, "remote", &[TEXT.to_string()], 5.0, 1)
                .expect("backend");
        let report = backend.readiness();
        assert_eq!(report["ready"], Value::Bool(false));
        assert_eq!(report["remote_status"], Value::from(503));
    }

    #[test]
    fn closed_backend_reports_not_ready_and_transport_error_is_not_ready() {
        let backend =
            HttpSystemOneBackend::new("http://127.0.0.1:9", "remote", &[TEXT.to_string()], 0.2, 0)
                .expect("backend");
        let report = backend.readiness();
        assert_eq!(report["ready"], Value::Bool(false));
        assert_eq!(report["reason"], Value::from("ConnectError"));
        backend.close();
        let report = backend.readiness();
        assert_eq!(report["ready"], Value::Bool(false));
        assert_eq!(report["reason"], Value::from("client closed"));
    }

    #[test]
    fn exhausted_budget_reports_timeout_without_state() {
        // 无服务监听的回环端口，预算极小：网络错误或预算耗尽都必须报
        // BACKEND_UNAVAILABLE 且不泄露 state。
        let backend =
            HttpSystemOneBackend::new("http://127.0.0.1:9", "remote", &[TEXT.to_string()], 0.01, 3)
                .expect("backend");
        let error = backend
            .decide("secret state text", &questions(), &MediaInput::default())
            .expect_err("unreachable");
        assert_eq!(error.code, ErrorCode::BackendUnavailable);
        assert!(!error.message.contains("secret state text"));
        assert!(error.message.starts_with("remote: "));
    }

    #[test]
    fn format_g_matches_python_repr() {
        assert_eq!(format_g(60.0), "60");
        assert_eq!(format_g(0.5), "0.5");
        assert_eq!(format_g(0.01), "0.01");
        assert_eq!(format_g(1.25), "1.25");
    }
}
