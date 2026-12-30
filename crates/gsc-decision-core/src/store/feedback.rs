//! 反馈日志：record 校验/转换 + JSONL 后端（M10）。
//!
//! 契约锚：REQ-STORE-FEEDBACK-1。行为真源：`src/feedback_store.py`。
//!
//! 与参考实现逐字对齐的要点：
//! - record 版本 `v = 1`（`SCHEMA_VERSION`），`kind ∈ {"risk", "benefit"}`；
//! - `append` 先校验整批（任一条非法则整批失败、不落盘），再逐条以
//!   `json.dumps(record, sort_keys=True, ensure_ascii=False)`（默认分隔符
//!   `", "` / `": "`）写一行并 `fsync`；
//! - 超过 `limit`（默认 `RECORDS_LIMIT = 10000`）时，丢弃最旧记录并经
//!   `<name>.<pid>.tmp` 写满 + `fsync` + `rename` 原子重写；
//! - `load` 跳过空行、非法 JSON、异版本或异 `kind` 行并告警（不打印行内容，
//!   防泄漏反馈体），只保留最近 `limit` 条；
//! - `stats` 直接扫描文件，按 `limit` 保留最近事件并返回
//!   `{"total": n, "kinds": {...}}`（`kinds` 键按字典序）；
//! - 文件权限 0600（反馈体是隐私数据）。
//!
//! 进程内并发由 `parking_lot::Mutex` 串行化；跨进程并发写不在本后端契约内
//! （参考实现同：一个文件一个写进程）。

use std::collections::{BTreeMap, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use parking_lot::Mutex;
use serde_json::{Map, Number, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::python_json_dumps;
use crate::schema::{ChoiceResult, DecisionResult, NoulResult, ScoreResult};

/// 记录 schema 版本（对应 Python `SCHEMA_VERSION = 1`）。
pub const RECORD_VERSION: i64 = 1;

/// Python 参考实现的常量名别名，值与 [`RECORD_VERSION`] 相同。
pub const SCHEMA_VERSION: i64 = RECORD_VERSION;

/// SQLite 后端 schema 版本（后续波次；与参考实现常量同名同值）。
pub const SQLITE_SCHEMA_VERSION: i64 = 1;

/// 事件类型：risk few-shot 样本。
pub const KIND_RISK: &str = "risk";

/// 事件类型：benefit 外部模型结果。
pub const KIND_BENEFIT: &str = "benefit";

/// 合法事件类型集合（对应 Python `KINDS`）。
pub const KINDS: [&str; 2] = [KIND_RISK, KIND_BENEFIT];

/// 日志后端名（对应 Python `BACKENDS`）。
pub const BACKENDS: [&str; 2] = ["jsonl", "sqlite"];

/// 日志默认保留事件数（按事件数而非字节数做保留期）。
pub const RECORDS_LIMIT: usize = 10_000;

/// 一条反馈记录（JSON 对象）；与参考实现的 `dict[str, Any]` 同形。
pub type FeedbackRecord = Map<String, Value>;

fn invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn io_error(action: &str, path: &Path, error: &std::io::Error) -> GscDecisionError {
    let code = match error.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
            ErrorCode::FeedbackStoreBusy
        }
        _ => ErrorCode::RequestInvalid,
    };
    GscDecisionError::new(
        code,
        format!(
            "feedback store {action} failed for {}: {error}",
            path.display()
        ),
    )
}

/// `record.get("v") == expected`；JSON 数字 `1` 与 `1.0` 均视为版本 1
/// （Python 中 `1.0 == 1`）。
fn version_matches(value: Option<&Value>, expected: i64) -> bool {
    match value {
        Some(Value::Number(number)) => {
            number.as_i64() == Some(expected) || number.as_f64() == Some(expected as f64)
        }
        _ => false,
    }
}

/// 校验记录形状并补写当前版本；返回拷贝（不修改入参）。
///
/// `expected_kind` 非空且非 `"*"` 时必须为 `KINDS` 之一且与记录的 `kind`
/// 相等；空串或 `"*"` 表示接受任一合法 `kind`（与参考实现 `check_record`
/// 的无 kind 约束行为一致）。
///
/// 错误消息只含 `kind` 字段本身，不回显记录其余内容。
pub fn check_record(
    record: &Value,
    expected_kind: &str,
) -> Result<Map<String, Value>, GscDecisionError> {
    let map = record
        .as_object()
        .ok_or_else(|| invalid("feedback record must be an object"))?;
    let kind_raw = map.get("kind");
    let kind = kind_raw.and_then(Value::as_str);
    let Some(kind) = kind.filter(|kind| KINDS.contains(kind)) else {
        return Err(invalid(format!(
            "feedback record kind must be one of [\"risk\", \"benefit\"], got {}",
            kind_repr(kind_raw)
        )));
    };
    if !expected_kind.is_empty() && expected_kind != "*" {
        if !KINDS.contains(&expected_kind) {
            return Err(invalid(format!(
                "expected feedback kind must be one of [\"risk\", \"benefit\"], got \"{expected_kind}\""
            )));
        }
        if kind != expected_kind {
            return Err(invalid(format!(
                "feedback record kind mismatch: expected \"{expected_kind}\", got \"{kind}\""
            )));
        }
    }
    let mut checked = map.clone();
    checked.insert("v".to_string(), Value::from(RECORD_VERSION));
    Ok(checked)
}

fn check_record_any(record: &Value) -> Result<Map<String, Value>, GscDecisionError> {
    check_record(record, "")
}

fn kind_repr(value: Option<&Value>) -> String {
    match value {
        None => "null".to_string(),
        Some(value) => python_json_dumps(value),
    }
}

/// 有效记录的 `kind`（`v == 1` 且 `kind ∈ KINDS`）；否则 `None`。
fn record_kind(record: &Value) -> Option<&str> {
    let map = record.as_object()?;
    if !version_matches(map.get("v"), RECORD_VERSION) {
        return None;
    }
    let kind = map.get("kind")?.as_str()?;
    if KINDS.contains(&kind) {
        Some(kind)
    } else {
        None
    }
}

fn finite_number(value: f64) -> Value {
    // DecisionResult 的值经 schema 校验必为有限浮点；NaN/inf 不可表示。
    let number = Number::from_f64(value).expect("validated decision float must be finite");
    Value::Number(number)
}

fn probabilities_to_value(probabilities: &IndexMap<String, f64>) -> Value {
    let mut map = Map::new();
    for (name, probability) in probabilities {
        map.insert(name.clone(), finite_number(*probability));
    }
    Value::Object(map)
}

/// 决策结果 -> JSON 兼容对象（形状同 `NoulResult`/`ChoiceResult`/`ScoreResult`）。
///
/// 空的 `probabilities` / `legend` 不写入（参考实现 `if probabilities:` /
/// `if legend:` 语义）。
pub fn decision_to_record(decision: &DecisionResult) -> Value {
    let mut record = Map::new();
    record.insert(
        "type".to_string(),
        Value::String(decision.kind().to_string()),
    );
    record.insert(
        "confidence".to_string(),
        finite_number(decision.confidence()),
    );
    match decision {
        DecisionResult::Noul(result) => {
            record.insert("noul".to_string(), finite_number(result.noul));
        }
        DecisionResult::Choice(result) => {
            record.insert("choice".to_string(), Value::String(result.choice.clone()));
            if !result.probabilities.is_empty() {
                record.insert(
                    "probabilities".to_string(),
                    probabilities_to_value(&result.probabilities),
                );
            }
        }
        DecisionResult::Score(result) => {
            record.insert("score".to_string(), finite_number(result.score));
            if !result.probabilities.is_empty() {
                record.insert(
                    "probabilities".to_string(),
                    probabilities_to_value(&result.probabilities),
                );
            }
            if !result.legend.is_empty() {
                record.insert(
                    "legend".to_string(),
                    Value::Array(
                        result
                            .legend
                            .iter()
                            .map(|item| Value::String(item.clone()))
                            .collect(),
                    ),
                );
            }
        }
    }
    Value::Object(record)
}

/// Python `float(value)` 对 JSON 值的等价解析：数字、数值字符串、布尔。
fn python_float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// Python `str(value)` 的近似：字符串原样，布尔 `True`/`False`，`None`，
/// 其余按 Python JSON 数字/结构表示（`legend` 项在契约中是字符串）。
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        other => python_json_dumps(other),
    }
}

/// 对应 `_probabilities(value)`：`None`/`null` -> `None`；非空对象中每个
/// 概率为非负有限浮点；空对象或非对象报错。
fn parse_probabilities(
    value: Option<&Value>,
) -> Result<Option<IndexMap<String, f64>>, GscDecisionError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        Value::Null => Ok(None),
        Value::Object(map) if !map.is_empty() => {
            let mut result = IndexMap::with_capacity(map.len());
            for (name, raw) in map {
                let probability = python_float(raw).ok_or_else(|| {
                    invalid(format!("probability must be a number for key \"{name}\""))
                })?;
                if !probability.is_finite() {
                    return Err(invalid(format!(
                        "probability must be finite, got {probability}"
                    )));
                }
                if probability < 0.0 {
                    return Err(invalid(format!(
                        "probability must be non-negative, got {probability}"
                    )));
                }
                result.insert(name.clone(), probability);
            }
            Ok(Some(result))
        }
        _ => Err(invalid("probabilities must be a non-empty object or null")),
    }
}

/// 对应 `payload.get("legend") or ()` + `legend must be a list of strings`。
fn parse_legend(value: Option<&Value>) -> Result<Vec<String>, GscDecisionError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => Ok(items.iter().map(python_str).collect()),
        Value::String(text) if text.is_empty() => Ok(Vec::new()),
        Value::Bool(false) => Ok(Vec::new()),
        Value::Number(number) if number.as_f64() == Some(0.0) => Ok(Vec::new()),
        Value::Object(map) if map.is_empty() => Ok(Vec::new()),
        _ => Err(invalid("legend must be a list of strings")),
    }
}

/// 日志中的决策对象 -> 类型化决策结果。
///
/// 与参考实现一致：只校验风险特征/指纹所依赖的部分（`type`、
/// `noul`/`score`/`confidence` 范围、非负数值概率、`choice` 非空、
/// `legend` 形状），不重算 `confidence`/`score`，也不强制概率和为 1
/// （`record_to_decision` 不调用 `validate_distribution`）。
/// 概率缺失/`null` 时得到空分布（Python 为 `None`）。
pub fn record_to_decision(payload: &Value) -> Result<DecisionResult, GscDecisionError> {
    let map = payload
        .as_object()
        .ok_or_else(|| invalid("decision must be an object"))?;
    let confidence = match map.get("confidence") {
        None => 0.0,
        Some(value) => python_float(value).ok_or_else(|| invalid("confidence must be a number"))?,
    };
    if !(0.0..=1.0).contains(&confidence) {
        return Err(invalid(format!(
            "confidence must be in [0, 1], got {confidence}"
        )));
    }
    match map.get("type").and_then(Value::as_str) {
        Some("noul") => {
            let raw = map
                .get("noul")
                .ok_or_else(|| invalid("noul decision requires a noul value"))?;
            let noul = python_float(raw).ok_or_else(|| invalid("noul must be a number"))?;
            if !(0.0..=1.0).contains(&noul) {
                return Err(invalid(format!("noul must be in [0, 1], got {noul}")));
            }
            Ok(DecisionResult::Noul(NoulResult {
                r#type: "noul".to_string(),
                noul,
                confidence,
            }))
        }
        Some("choice") => {
            let raw = map
                .get("choice")
                .ok_or_else(|| invalid("choice decision requires a choice"))?;
            let choice = raw
                .as_str()
                .filter(|text| !text.is_empty())
                .ok_or_else(|| invalid("choice must be a non-empty string"))?;
            let probabilities = parse_probabilities(map.get("probabilities"))?.unwrap_or_default();
            Ok(DecisionResult::Choice(ChoiceResult {
                r#type: "choice".to_string(),
                choice: choice.to_string(),
                probabilities,
                confidence,
            }))
        }
        Some("score") => {
            let raw = map
                .get("score")
                .ok_or_else(|| invalid("score decision requires a score"))?;
            let score = python_float(raw).ok_or_else(|| invalid("score must be a number"))?;
            if !(0.0..=1.0).contains(&score) {
                return Err(invalid(format!("score must be in [0, 1], got {score}")));
            }
            let legend = parse_legend(map.get("legend"))?;
            let probabilities = parse_probabilities(map.get("probabilities"))?.unwrap_or_default();
            Ok(DecisionResult::Score(ScoreResult {
                r#type: "score".to_string(),
                score,
                probabilities,
                confidence,
                legend,
            }))
        }
        _ => Err(invalid(format!(
            "unknown decision type: {}",
            kind_repr(map.get("type"))
        ))),
    }
}

fn max_probability_or_confidence(probabilities: &IndexMap<String, f64>, confidence: f64) -> f64 {
    if probabilities.is_empty() {
        return confidence.clamp(0.0, 1.0);
    }
    let mut iter = probabilities.values();
    let mut highest = match iter.next() {
        Some(first) => *first,
        None => return confidence.clamp(0.0, 1.0),
    };
    for value in iter {
        // Python `max` 语义：仅严格更大时替换。
        if *value > highest {
            highest = *value;
        }
    }
    highest.clamp(0.0, 1.0)
}

/// 预测类别的概率（ECE 漂移监控用），恒落在 `[0, 1]`。
///
/// `noul` 取所选侧概率（`p >= 0.5` 时 `p`，否则 `1 - p`）；
/// `choice`/`score` 取分布最大值；分布为空时退回 `confidence`。
pub fn predicted_probability(decision: &DecisionResult) -> f64 {
    match decision {
        DecisionResult::Noul(result) => {
            let value = if result.noul >= 0.5 {
                result.noul
            } else {
                1.0 - result.noul
            };
            value.clamp(0.0, 1.0)
        }
        DecisionResult::Choice(result) => {
            max_probability_or_confidence(&result.probabilities, result.confidence)
        }
        DecisionResult::Score(result) => {
            max_probability_or_confidence(&result.probabilities, result.confidence)
        }
    }
}

/// 按 `kind` 过滤记录，不因其它后端的记录而失败。
pub fn group_records(records: &[Value], kind: &str) -> Vec<Value> {
    records
        .iter()
        .filter(|record| record.get("kind").and_then(Value::as_str) == Some(kind))
        .cloned()
        .collect()
}

/// 反馈日志后端抽象（JSONL 当前波次；SQLite 后续波次）。
///
/// `load(kind)`：`kind` 为空串时返回全部有效记录，否则只返回 `kind`
/// 匹配的记录；未知 `kind` 返回空列表（与 [`group_records`] 同语义）。
pub trait FeedbackStore: Send + Sync {
    fn load(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError>;
    fn append(&self, records: &[Value]) -> Result<(), GscDecisionError>;
    fn stats(&self) -> Result<Value, GscDecisionError>;
}

/// Python `Path(path).expanduser()` 的最小等价：展开前导 `~`。
fn expand_user(path: PathBuf) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path;
    };
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
        return path;
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path
}

#[derive(Debug, Default)]
struct Inner {
    records: Vec<Value>,
    loaded: bool,
    written: usize,
}

/// JSONL 反馈日志（追加写 + 超限原子重写 + 进程内互斥）。
#[derive(Debug)]
pub struct JsonlFeedbackStore {
    path: PathBuf,
    limit: usize,
    inner: Mutex<Inner>,
}

impl JsonlFeedbackStore {
    /// 打开/初始化日志：校验 `limit >= 1`，按需创建父目录。
    ///
    /// 父目录不可创建时直接失败（启动期错误，不在首个请求静默降级）。
    pub fn new(path: impl Into<PathBuf>, limit: usize) -> Result<Self, GscDecisionError> {
        let path = expand_user(path.into());
        if limit < 1 {
            return Err(invalid(format!("limit must be >= 1, got {limit}")));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| io_error("mkdir", parent, &error))?;
            }
        }
        Ok(Self {
            path,
            limit,
            inner: Mutex::new(Inner::default()),
        })
    }

    /// 使用默认保留数 [`RECORDS_LIMIT`] 打开日志。
    pub fn with_default_limit(path: impl Into<PathBuf>) -> Result<Self, GscDecisionError> {
        Self::new(path, RECORDS_LIMIT)
    }

    /// 本实例生命周期内写入的事件数（首次 `load` 会计入既有记录，
    /// 重写后等于当前保留条数；对应 Python `records_written`）。
    pub fn records_written(&self) -> usize {
        self.inner.lock().written
    }

    /// 读取日志（首次调用加载到内存）并按 `kind` 过滤返回拷贝。
    pub fn load(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError> {
        let mut inner = self.inner.lock();
        self.ensure_loaded(&mut inner)?;
        Ok(filter_records(&inner.records, kind))
    }

    /// 追加一批事件并 `fsync`；超过 `limit` 时原子重写文件。
    ///
    /// 整批先校验：任一条非法则整批失败，不写盘、不改内存。
    pub fn append(&self, records: &[Value]) -> Result<(), GscDecisionError> {
        let mut batch: Vec<Value> = Vec::with_capacity(records.len());
        for record in records {
            batch.push(Value::Object(check_record_any(record)?));
        }
        if batch.is_empty() {
            return Ok(());
        }
        let mut inner = self.inner.lock();
        self.ensure_loaded(&mut inner)?;
        let appended = batch.len();
        let mut payload = String::new();
        for record in &batch {
            payload.push_str(&python_json_dumps(record));
            payload.push('\n');
        }
        append_synced(&self.path, &payload)
            .map_err(|error| io_error("append", &self.path, &error))?;
        inner.records.extend(batch);
        inner.written += appended;
        if inner.records.len() > self.limit {
            let overflow = inner.records.len() - self.limit;
            inner.records.drain(..overflow);
            self.rewrite(&mut inner)?;
        }
        Ok(())
    }

    /// 统计文件中的有效事件（不加载到内存，按 `limit` 保留最近事件）。
    ///
    /// 返回 `{"total": n, "kinds": {kind: count}}`；文件不存在时返回
    /// `{"total": 0, "kinds": {}}`。
    pub fn stats(&self) -> Result<Value, GscDecisionError> {
        let bytes = match std::fs::read(&self.path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(stats_value(&[]));
            }
            Err(error) => return Err(io_error("read", &self.path, &error)),
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut recent: VecDeque<String> = VecDeque::new();
        let mut skipped = 0usize;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let record: Value = match serde_json::from_str(line) {
                Ok(record) => record,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            let Some(kind) = record_kind(&record) else {
                skipped += 1;
                continue;
            };
            if recent.len() == self.limit {
                recent.pop_front();
            }
            recent.push_back(kind.to_string());
        }
        if skipped > 0 {
            eprintln!(
                "feedback: skipped {skipped} invalid lines in {}",
                self.path.display()
            );
        }
        let kinds: Vec<&str> = recent.iter().map(String::as_str).collect();
        Ok(stats_value(&kinds))
    }

    fn ensure_loaded(&self, inner: &mut Inner) -> Result<(), GscDecisionError> {
        if !inner.loaded {
            let records = self.read_records()?;
            inner.written = records.len();
            inner.records = records;
            inner.loaded = true;
        }
        Ok(())
    }

    fn read_records(&self) -> Result<Vec<Value>, GscDecisionError> {
        let bytes = match std::fs::read(&self.path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(io_error("read", &self.path, &error)),
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut records: Vec<Value> = Vec::new();
        let mut skipped = 0usize;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let record: Value = match serde_json::from_str(line) {
                Ok(record) => record,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            if record_kind(&record).is_none() {
                skipped += 1;
                continue;
            }
            records.push(record);
        }
        if skipped > 0 {
            // 不回显行内容：那是反馈体（决策与标签）。
            eprintln!(
                "feedback: skipped {skipped} invalid lines in {}",
                self.path.display()
            );
        }
        if records.len() > self.limit {
            let overflow = records.len() - self.limit;
            records.drain(..overflow);
        }
        Ok(records)
    }

    /// 经临时文件原子重写日志（write + fsync + rename，权限 0600）。
    fn rewrite(&self, inner: &mut Inner) -> Result<(), GscDecisionError> {
        let file_name = self
            .path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tmp = self
            .path
            .with_file_name(format!("{file_name}.{}.tmp", std::process::id()));
        let result = write_and_replace(&tmp, &self.path, &inner.records);
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result.map_err(|error| io_error("rewrite", &self.path, &error))?;
        inner.written = inner.records.len();
        Ok(())
    }
}

fn filter_records(records: &[Value], kind: &str) -> Vec<Value> {
    if kind.is_empty() {
        records.to_vec()
    } else {
        records
            .iter()
            .filter(|record| record.get("kind").and_then(Value::as_str) == Some(kind))
            .cloned()
            .collect()
    }
}

fn stats_value(kinds: &[&str]) -> Value {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for kind in kinds {
        *counts.entry(kind).or_insert(0) += 1;
    }
    let mut kinds_map = Map::new();
    for (kind, count) in counts {
        kinds_map.insert(kind.to_string(), Value::from(count));
    }
    let mut result = Map::new();
    result.insert("total".to_string(), Value::from(kinds.len()));
    result.insert("kinds".to_string(), Value::Object(kinds_map));
    Value::Object(result)
}

fn open_private(path: &Path, append: bool) -> std::io::Result<std::fs::File> {
    let mut options = OpenOptions::new();
    options.create(true).write(true);
    if append {
        options.append(true);
    } else {
        options.truncate(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

fn append_synced(path: &Path, payload: &str) -> std::io::Result<()> {
    let mut file = open_private(path, true)?;
    file.write_all(payload.as_bytes())?;
    file.flush()?;
    file.sync_all()
}

fn write_and_replace(tmp: &Path, target: &Path, records: &[Value]) -> std::io::Result<()> {
    let mut file = open_private(tmp, false)?;
    for record in records {
        file.write_all(python_json_dumps(record).as_bytes())?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(tmp, target)
}

impl FeedbackStore for JsonlFeedbackStore {
    fn load(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError> {
        JsonlFeedbackStore::load(self, kind)
    }

    fn append(&self, records: &[Value]) -> Result<(), GscDecisionError> {
        JsonlFeedbackStore::append(self, records)
    }

    fn stats(&self) -> Result<Value, GscDecisionError> {
        JsonlFeedbackStore::stats(self)
    }
}

/// 按后端名构造日志存储：`"jsonl"` -> [`JsonlFeedbackStore`]；
/// `"sqlite"` -> 当前构建显式返回 `FEEDBACK_UNSUPPORTED`；未知后端报错。
///
/// 后端名对应 `DECISION_FEEDBACK_BACKEND`（去空白、小写后比较）。
pub fn create_feedback_store(
    backend: &str,
    path: &Path,
) -> Result<Box<dyn FeedbackStore>, GscDecisionError> {
    let normalized = backend.trim().to_ascii_lowercase();
    if !BACKENDS.contains(&normalized.as_str()) {
        return Err(invalid(format!(
            "DECISION_FEEDBACK_BACKEND must be one of [\"jsonl\", \"sqlite\"], got {normalized:?}"
        )));
    }
    match normalized.as_str() {
        "jsonl" => Ok(Box::new(JsonlFeedbackStore::with_default_limit(path)?)),
        _ => Err(GscDecisionError::new(
            ErrorCode::FeedbackUnsupported,
            "feedback backend \"sqlite\" is not available in this build",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let id = COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "gsc-fb-test-{}-{}-{}",
                std::process::id(),
                id,
                tag
            ));
            std::fs::create_dir_all(&path).expect("create temp root");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn choice_options() -> Vec<String> {
        vec!["a".to_string(), "b".to_string()]
    }

    fn choice_distribution() -> IndexMap<String, f64> {
        let mut map = IndexMap::new();
        map.insert("a".to_string(), 0.25);
        map.insert("b".to_string(), 0.75);
        map
    }

    fn score_levels() -> Vec<String> {
        vec!["a".to_string(), "b".to_string(), "c".to_string()]
    }

    fn score_distribution() -> IndexMap<String, f64> {
        // Σ i·p_i = 0.75 ∈ [0,1]，满足 record_to_decision 的 score 范围校验。
        let mut map = IndexMap::new();
        map.insert("a".to_string(), 0.5);
        map.insert("b".to_string(), 0.25);
        map.insert("c".to_string(), 0.25);
        map
    }

    fn sample_noul() -> DecisionResult {
        DecisionResult::Noul(NoulResult::new(0.75).expect("noul"))
    }

    fn sample_choice() -> DecisionResult {
        DecisionResult::Choice(
            ChoiceResult::new("b", choice_distribution(), &choice_options()).expect("choice"),
        )
    }

    fn sample_score() -> DecisionResult {
        DecisionResult::Score(
            ScoreResult::new(&score_levels(), score_distribution()).expect("score"),
        )
    }

    fn append(store: &JsonlFeedbackStore, records: &[Value]) {
        store.append(records).expect("append");
    }

    #[test]
    fn check_record_sets_version_and_rejects_bad_input() {
        let original = serde_json::json!({"kind": "risk", "question": "q"});
        let checked = check_record(&original, "risk").expect("valid record");
        assert_eq!(checked.get("v"), Some(&Value::from(1)));
        assert_eq!(checked.get("kind"), Some(&Value::from("risk")));
        assert!(original.get("v").is_none(), "input must not be mutated");

        let bad_kind =
            check_record(&serde_json::json!({"kind": "nope"}), "risk").expect_err("unknown kind");
        assert_eq!(bad_kind.code, ErrorCode::RequestInvalid);
        let missing_kind =
            check_record(&serde_json::json!({"question": "q"}), "risk").expect_err("missing kind");
        assert_eq!(missing_kind.code, ErrorCode::RequestInvalid);
        let not_object =
            check_record(&serde_json::json!(["risk"]), "risk").expect_err("array record");
        assert_eq!(not_object.code, ErrorCode::RequestInvalid);

        let mismatch = check_record(&serde_json::json!({"kind": "benefit"}), "risk")
            .expect_err("kind mismatch");
        assert_eq!(mismatch.code, ErrorCode::RequestInvalid);
        let unknown_expected = check_record(&serde_json::json!({"kind": "risk"}), "other")
            .expect_err("unknown expected kind");
        assert_eq!(unknown_expected.code, ErrorCode::RequestInvalid);

        let any_kind = check_record(&serde_json::json!({"kind": "benefit"}), "").expect("any kind");
        assert_eq!(any_kind.get("v"), Some(&Value::from(1)));
        let wildcard =
            check_record(&serde_json::json!({"kind": "benefit"}), "*").expect("wildcard");
        assert_eq!(wildcard.get("v"), Some(&Value::from(1)));
    }

    #[test]
    fn decision_to_record_matches_reference_shape() {
        let noul = decision_to_record(&sample_noul());
        assert_eq!(
            noul,
            serde_json::json!({
                "type": "noul",
                "noul": 0.75,
                "confidence": 0.5
            })
        );

        let choice = decision_to_record(&sample_choice());
        assert_eq!(
            choice,
            serde_json::json!({
                "type": "choice",
                "choice": "b",
                "confidence": 0.75,
                "probabilities": {"a": 0.25, "b": 0.75}
            })
        );

        let score = decision_to_record(&sample_score());
        assert_eq!(
            score,
            serde_json::json!({
                "type": "score",
                "score": 0.75,
                "confidence": 0.5,
                "probabilities": {"a": 0.5, "b": 0.25, "c": 0.25},
                "legend": ["a", "b", "c"]
            })
        );

        // 空的 probabilities / legend 不写入。
        let bare = decision_to_record(&DecisionResult::Score(ScoreResult {
            r#type: "score".to_string(),
            score: 0.5,
            probabilities: IndexMap::new(),
            confidence: 0.5,
            legend: Vec::new(),
        }));
        assert_eq!(
            bare,
            serde_json::json!({"type": "score", "score": 0.5, "confidence": 0.5})
        );
    }

    #[test]
    fn record_to_decision_roundtrips_all_kinds() {
        for decision in [sample_noul(), sample_choice(), sample_score()] {
            let record = decision_to_record(&decision);
            let restored = record_to_decision(&record).expect("restore");
            assert_eq!(restored, decision);
        }
    }

    #[test]
    fn record_to_decision_rejects_invalid_payloads() {
        let cases = [
            serde_json::json!("not an object"),
            serde_json::json!({"type": "other", "confidence": 0.5}),
            serde_json::json!({"confidence": 0.5}),
            serde_json::json!({"type": "noul", "noul": 0.5, "confidence": 1.5}),
            serde_json::json!({"type": "noul", "noul": 1.5, "confidence": 0.5}),
            serde_json::json!({"type": "noul", "noul": 0.5, "confidence": null}),
            serde_json::json!({"type": "choice", "choice": "", "confidence": 0.5}),
            serde_json::json!({"type": "choice", "choice": 7, "confidence": 0.5}),
            serde_json::json!({
                "type": "choice", "choice": "a", "confidence": 0.5, "probabilities": {}
            }),
            serde_json::json!({
                "type": "choice", "choice": "a", "confidence": 0.5, "probabilities": "x"
            }),
            serde_json::json!({
                "type": "choice", "choice": "a", "confidence": 0.5,
                "probabilities": {"a": -0.1, "b": 1.1}
            }),
            serde_json::json!({"type": "score", "score": 2.0, "confidence": 0.5}),
            serde_json::json!({
                "type": "score", "score": 0.5, "confidence": 0.5, "legend": "high"
            }),
        ];
        for payload in cases {
            let error = record_to_decision(&payload).expect_err("must reject");
            assert_eq!(error.code, ErrorCode::RequestInvalid, "payload: {payload}");
        }
    }

    #[test]
    fn record_to_decision_handles_optional_fields() {
        let missing_confidence =
            record_to_decision(&serde_json::json!({"type": "noul", "noul": 0.3}))
                .expect("default confidence");
        match missing_confidence {
            DecisionResult::Noul(result) => {
                assert_eq!(result.noul, 0.3);
                assert_eq!(result.confidence, 0.0);
            }
            other => panic!("expected noul, got {other:?}"),
        }

        let absent_probabilities = record_to_decision(
            &serde_json::json!({"type": "choice", "choice": "a", "confidence": 0.5}),
        )
        .expect("absent probabilities");
        match absent_probabilities {
            DecisionResult::Choice(result) => {
                assert_eq!(result.choice, "a");
                assert!(result.probabilities.is_empty());
                assert_eq!(result.confidence, 0.5);
            }
            other => panic!("expected choice, got {other:?}"),
        }

        let null_probabilities = record_to_decision(&serde_json::json!({
            "type": "choice", "choice": "a", "confidence": 0.5, "probabilities": null
        }))
        .expect("null probabilities");
        match null_probabilities {
            DecisionResult::Choice(result) => assert!(result.probabilities.is_empty()),
            other => panic!("expected choice, got {other:?}"),
        }

        for legend in [Value::Null, serde_json::json!([]), serde_json::json!("")] {
            let payload = serde_json::json!({
                "type": "score", "score": 0.5, "confidence": 0.5, "legend": legend
            });
            match record_to_decision(&payload).expect("falsy legend") {
                DecisionResult::Score(result) => assert!(result.legend.is_empty()),
                other => panic!("expected score, got {other:?}"),
            }
        }

        let numeric_legend = record_to_decision(&serde_json::json!({
            "type": "score", "score": 0.5, "confidence": 0.5, "legend": ["low", 2, true]
        }))
        .expect("legend items");
        match numeric_legend {
            DecisionResult::Score(result) => {
                assert_eq!(result.legend, vec!["low", "2", "True"]);
            }
            other => panic!("expected score, got {other:?}"),
        }
    }

    #[test]
    fn predicted_probability_covers_all_branches() {
        let high = DecisionResult::Noul(NoulResult::new(0.9).expect("noul"));
        assert_eq!(predicted_probability(&high), 0.9);
        let low = DecisionResult::Noul(NoulResult::new(0.2).expect("noul"));
        assert!((predicted_probability(&low) - 0.8).abs() < 1e-12);
        assert_eq!(predicted_probability(&sample_choice()), 0.75);
        assert_eq!(predicted_probability(&sample_score()), 0.5);

        let empty_distribution = DecisionResult::Choice(ChoiceResult {
            r#type: "choice".to_string(),
            choice: "a".to_string(),
            probabilities: IndexMap::new(),
            confidence: 0.42,
        });
        assert_eq!(predicted_probability(&empty_distribution), 0.42);

        let clamped_high = DecisionResult::Noul(NoulResult {
            r#type: "noul".to_string(),
            noul: 1.5,
            confidence: 1.0,
        });
        assert_eq!(predicted_probability(&clamped_high), 1.0);
        let clamped_low = DecisionResult::Noul(NoulResult {
            r#type: "noul".to_string(),
            noul: -0.2,
            confidence: 1.0,
        });
        assert_eq!(predicted_probability(&clamped_low), 1.0);
        let mut negative = IndexMap::new();
        negative.insert("a".to_string(), -1.0);
        negative.insert("b".to_string(), -0.5);
        let negative_choice = DecisionResult::Choice(ChoiceResult {
            r#type: "choice".to_string(),
            choice: "b".to_string(),
            probabilities: negative,
            confidence: 0.8,
        });
        assert_eq!(predicted_probability(&negative_choice), 0.0);
    }

    #[test]
    fn group_records_filters_by_kind() {
        let records = vec![
            serde_json::json!({"v": 1, "kind": "risk", "question": "q1"}),
            serde_json::json!({"v": 1, "kind": "benefit", "question": "q2"}),
            serde_json::json!({"v": 1, "kind": "risk", "question": "q3"}),
            serde_json::json!("not an object"),
        ];
        let risks = group_records(&records, "risk");
        assert_eq!(risks.len(), 2);
        assert_eq!(risks[0]["question"], "q1");
        assert_eq!(risks[1]["question"], "q3");
        let benefits = group_records(&records, "benefit");
        assert_eq!(benefits.len(), 1);
        assert_eq!(benefits[0]["question"], "q2");
        assert!(group_records(&records, "other").is_empty());
    }

    #[test]
    fn jsonl_append_load_and_line_format() {
        let root = TempRoot::new("append");
        let path = root.join("nested/dir/feedback.jsonl");
        let store = JsonlFeedbackStore::new(&path, 100).expect("store");
        assert_eq!(store.records_written(), 0);

        let risk = serde_json::json!({
            "kind": "risk",
            "question": "q",
            "decision": {"type": "noul", "noul": 0.75, "confidence": 0.5},
            "correct": 1
        });
        let benefit = serde_json::json!({"kind": "benefit", "question": "q", "correct": 1});
        append(&store, &[risk, benefit]);
        assert_eq!(store.records_written(), 2);

        let content = std::fs::read_to_string(&path).expect("read log");
        let expected = concat!(
            "{\"correct\": 1, \"decision\": {\"confidence\": 0.5, ",
            "\"noul\": 0.75, \"type\": \"noul\"}, \"kind\": \"risk\", ",
            "\"question\": \"q\", \"v\": 1}\n",
            "{\"correct\": 1, \"kind\": \"benefit\", \"question\": \"q\", \"v\": 1}\n"
        );
        assert_eq!(content, expected);

        let risks = store.load("risk").expect("load risk");
        assert_eq!(risks.len(), 1);
        assert_eq!(risks[0]["kind"], "risk");
        assert_eq!(risks[0]["v"], 1);
        let benefits = store.load("benefit").expect("load benefit");
        assert_eq!(benefits.len(), 1);
        assert_eq!(benefits[0]["kind"], "benefit");
        assert_eq!(store.load("").expect("load all").len(), 2);
        assert!(store.load("unknown").expect("unknown kind").is_empty());

        // 新实例从磁盘恢复，首次 load 计入既有记录数。
        let reopened = JsonlFeedbackStore::with_default_limit(&path).expect("reopen");
        assert_eq!(reopened.records_written(), 0);
        assert_eq!(reopened.load("").expect("reload").len(), 2);
        assert_eq!(reopened.records_written(), 2);
    }

    #[test]
    fn jsonl_load_skips_invalid_lines() {
        let root = TempRoot::new("skips");
        let path = root.join("feedback.jsonl");
        let text = concat!(
            "\n",
            "{not json}\n",
            "{\"v\": 2, \"kind\": \"risk\", \"question\": \"wrong-version\"}\n",
            "{\"v\": 1, \"kind\": \"other\", \"question\": \"wrong-kind\"}\n",
            "{\"kind\": \"risk\", \"question\": \"missing-version\"}\n",
            "{\"v\": 1.0, \"kind\": \"risk\", \"question\": \"ok\"}\n",
        );
        std::fs::write(&path, text).expect("write fixture");
        let store = JsonlFeedbackStore::new(&path, 100).expect("store");
        let records = store.load("risk").expect("load");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["question"], "ok");
        assert_eq!(records[0]["v"], 1.0);
        assert_eq!(store.records_written(), 1);
    }

    #[test]
    fn jsonl_load_and_stats_keep_recent_limit() {
        let root = TempRoot::new("retention");
        let path = root.join("feedback.jsonl");
        let mut text = String::new();
        for index in 0..5 {
            text.push_str(&format!(
                "{{\"v\": 1, \"kind\": \"risk\", \"question\": \"q{index}\"}}\n"
            ));
        }
        std::fs::write(&path, text).expect("write fixture");

        let store = JsonlFeedbackStore::new(&path, 3).expect("store");
        let records = store.load("risk").expect("load");
        assert_eq!(records.len(), 3);
        assert_eq!(records[0]["question"], "q2");
        assert_eq!(records[2]["question"], "q4");
        assert_eq!(store.records_written(), 3);

        let stats = store.stats().expect("stats");
        assert_eq!(stats, serde_json::json!({"total": 3, "kinds": {"risk": 3}}));
    }

    #[test]
    fn jsonl_append_over_limit_rewrites_atomically() {
        let root = TempRoot::new("rewrite");
        let path = root.join("feedback.jsonl");
        let store = JsonlFeedbackStore::new(&path, 3).expect("store");
        append(
            &store,
            &[
                serde_json::json!({"kind": "risk", "question": "q1"}),
                serde_json::json!({"kind": "risk", "question": "q2"}),
            ],
        );
        assert_eq!(store.records_written(), 2);

        append(
            &store,
            &[
                serde_json::json!({"kind": "risk", "question": "q3"}),
                serde_json::json!({"kind": "risk", "question": "q4"}),
            ],
        );
        assert_eq!(store.records_written(), 3);

        let content = std::fs::read_to_string(&path).expect("read log");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(
            lines,
            vec![
                "{\"kind\": \"risk\", \"question\": \"q2\", \"v\": 1}",
                "{\"kind\": \"risk\", \"question\": \"q3\", \"v\": 1}",
                "{\"kind\": \"risk\", \"question\": \"q4\", \"v\": 1}",
            ]
        );
        let tmp = path.with_file_name(format!("feedback.jsonl.{}.tmp", std::process::id()));
        assert!(!tmp.exists(), "temp file must be renamed away");

        let loaded = store.load("risk").expect("load after rewrite");
        let questions: Vec<&str> = loaded
            .iter()
            .map(|record| record["question"].as_str().expect("question"))
            .collect();
        assert_eq!(questions, vec!["q2", "q3", "q4"]);
    }

    #[test]
    fn jsonl_stats_counts_kinds_and_missing_file() {
        let root = TempRoot::new("stats");
        let path = root.join("feedback.jsonl");
        let store = JsonlFeedbackStore::new(&path, 100).expect("store");
        assert_eq!(
            store.stats().expect("missing file stats"),
            serde_json::json!({"total": 0, "kinds": {}})
        );

        append(
            &store,
            &[
                serde_json::json!({"kind": "risk", "question": "q1"}),
                serde_json::json!({"kind": "benefit", "question": "q2"}),
                serde_json::json!({"kind": "risk", "question": "q3"}),
            ],
        );
        let mut text = std::fs::read_to_string(&path).expect("read log");
        text.push_str("broken line\n");
        std::fs::write(&path, text).expect("inject broken line");

        assert_eq!(
            store.stats().expect("stats"),
            serde_json::json!({"total": 3, "kinds": {"benefit": 1, "risk": 2}})
        );
    }

    #[test]
    fn jsonl_new_rejects_zero_limit_and_creates_parents() {
        let root = TempRoot::new("new");
        let path = root.join("deep/nested/feedback.jsonl");
        let error = JsonlFeedbackStore::new(&path, 0).expect_err("limit 0");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(!path.exists(), "failing new must not create the log");

        let store = JsonlFeedbackStore::new(&path, 1).expect("store");
        assert!(path.parent().expect("parent").is_dir());
        assert_eq!(store.records_written(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn jsonl_writes_private_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let root = TempRoot::new("perms");
        let path = root.join("feedback.jsonl");
        let store = JsonlFeedbackStore::with_default_limit(&path).expect("store");
        append(
            &store,
            &[serde_json::json!({"kind": "benefit", "correct": 1})],
        );
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn create_feedback_store_selects_backend() {
        let root = TempRoot::new("factory");
        let path = root.join("feedback.jsonl");
        let store = create_feedback_store("jsonl", &path).expect("jsonl backend");
        assert_eq!(store.load("").expect("empty load").len(), 0);

        let trimmed = create_feedback_store(" JSONL ", &path).expect("normalized backend");
        assert!(trimmed.load("").expect("load").is_empty());

        let sqlite = create_feedback_store("sqlite", &path)
            .err()
            .expect("sqlite unsupported in build");
        assert_eq!(sqlite.code, ErrorCode::FeedbackUnsupported);

        let unknown = create_feedback_store("redis", &path)
            .err()
            .expect("unknown backend");
        assert_eq!(unknown.code, ErrorCode::RequestInvalid);
        let empty = create_feedback_store("", &path)
            .err()
            .expect("empty backend");
        assert_eq!(empty.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn trait_object_append_stats_and_empty_batch_noop() {
        let root = TempRoot::new("trait");
        let path = root.join("feedback.jsonl");
        let store = create_feedback_store("jsonl", &path).expect("store");
        let record = serde_json::json!({"kind": "risk", "question": "q"});
        store.append(&[record]).expect("append");
        assert_eq!(
            store.stats().expect("stats"),
            serde_json::json!({"total": 1, "kinds": {"risk": 1}})
        );
        let after_first = std::fs::read_to_string(&path).expect("read log");

        store.append(&[]).expect("empty append");
        assert_eq!(
            std::fs::read_to_string(&path).expect("read log"),
            after_first
        );
        let loaded = FeedbackStore::load(store.as_ref(), "risk").expect("trait load");
        assert_eq!(loaded.len(), 1);

        let bad = store.append(&[
            serde_json::json!({"kind": "risk", "question": "ok"}),
            serde_json::json!({"kind": "bogus"}),
        ]);
        let error = bad.expect_err("batch rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert_eq!(
            std::fs::read_to_string(&path).expect("read log"),
            after_first,
            "rejected batch must not write anything"
        );
    }
}
