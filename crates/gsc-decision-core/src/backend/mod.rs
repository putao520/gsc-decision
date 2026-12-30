//! 后端抽象层：`Backend` trait、媒体/能力/结果类型、readiness 与批量辅助。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/base.py`（v1.16.4）。
//! 契约锚：REQ-CASCADE-BACKENDS-1、REQ-CASCADE-POLICY-2、REQ-CASCADE-USAGE-4、
//! REQ-ROUTER-MODES-1。`http`/`pricing`/`usage`/`benefit_cascade` 子模块由
//! W-backend-http 提供，此处只做模块声明。

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::error::GscDecisionError;
use crate::question::QuestionSpec;
use crate::risk::ErrorRiskModel;
use crate::schema::DecisionResult;
use crate::store::feedback::FeedbackStore;

/// 文本模态标识。
pub const TEXT: &str = "text";
/// 图像模态标识。
pub const IMAGE: &str = "image";
/// 视频模态标识。
pub const VIDEO: &str = "video";

pub mod cascade;
pub mod conformal_cascade;
pub mod local;
pub mod protocol;
pub mod risk_cascade;
pub mod router;

// W-backend-http 独占的 4 个子模块（此处只声明，文件由该执行体落盘）。
pub mod benefit_cascade;
#[cfg(feature = "http-client")]
pub mod http;
pub mod pricing;
pub mod usage;

/// 单个媒体输入项：内联文本引用（路径/URL）或字节负载。
#[derive(Clone, Debug, PartialEq)]
pub enum MediaItem {
    /// 文本引用（`data:` URI、相对路径或内联文本，由媒体层解析）。
    Text(String),
    /// 原始字节内容。
    Bytes(Vec<u8>),
}

/// 一次请求携带的媒体与媒体参数。
#[derive(Clone, Debug, Default)]
pub struct MediaInput {
    pub images: Option<Vec<MediaItem>>,
    pub videos: Option<Vec<MediaItem>>,
    pub media_kwargs: Option<Map<String, Value>>,
}

impl MediaInput {
    /// 是否实际携带媒体（非空图像/视频或非空 `media_kwargs`）。
    pub fn has_media(&self) -> bool {
        self.images.as_ref().is_some_and(|items| !items.is_empty())
            || self.videos.as_ref().is_some_and(|items| !items.is_empty())
            || self
                .media_kwargs
                .as_ref()
                .is_some_and(|kwargs| !kwargs.is_empty())
    }

    /// 本次输入实际请求的模态集合（文本恒计入）。
    pub fn requested_modalities(&self) -> BTreeSet<String> {
        requested_modalities(true, self)
    }
}

/// 后端能力：支持的输入模态与是否接收带标签反馈。
#[derive(Clone, Debug, PartialEq)]
pub struct Capabilities {
    pub modalities: BTreeSet<String>,
    pub accepts_feedback: bool,
}

impl Default for Capabilities {
    fn default() -> Self {
        let mut modalities = BTreeSet::new();
        modalities.insert(TEXT.to_string());
        Self {
            modalities,
            accepts_feedback: false,
        }
    }
}

/// 后端决策结果与 usage 元数据。
#[derive(Clone, Debug, PartialEq)]
pub struct BackendResult {
    pub decisions: IndexMap<String, DecisionResult>,
    pub usage: IndexMap<String, Value>,
}

impl BackendResult {
    /// 构造结果。
    pub fn new(
        decisions: IndexMap<String, DecisionResult>,
        usage: IndexMap<String, Value>,
    ) -> Self {
        Self { decisions, usage }
    }
}

/// 决策后端统一接口。
///
/// 所有方法必须线程安全（`Send + Sync`）；可变状态由实现内部用
/// `parking_lot::Mutex/RwLock` 保护（INV-13）。
pub trait Backend: Send + Sync {
    /// 后端名称（写入 信息快照、审计与错误消息）。
    fn name(&self) -> &str;

    /// 后端能力声明。
    fn capabilities(&self) -> Capabilities;

    /// 就绪报告（JSON 对象，至少含 `ready` 布尔字段）。
    fn readiness(&self) -> Value;

    /// 单状态决策。
    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError>;

    /// 批量决策（每个状态一个结果，顺序与输入一致）。
    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError>;

    /// 风险模型（`policy=risk` 与 few-shot 使用）。
    fn risk_model(&self) -> Option<Arc<ErrorRiskModel>> {
        None
    }

    /// 风险预算（`policy=risk` 使用）。
    fn risk_budget(&self) -> Option<f64> {
        None
    }

    /// 策略名（仅 conformal 级联返回 `Some("conformal")`）。
    fn policy(&self) -> Option<&str> {
        None
    }

    /// conformal 证书参数（`info` 字段）。
    fn conformal_info(&self) -> Option<Value> {
        None
    }

    /// benefit 参数（`info` 字段）。
    fn benefit_info(&self) -> Option<Value> {
        None
    }

    /// 最近一次调用的升级原因（risk/conformal 级联返回固定词）。
    fn escalation_reason(&self) -> Option<String> {
        None
    }

    /// 已重训 few-shot 模型的问题名（字典序）。
    fn few_shot_questions(&self) -> Vec<String> {
        Vec::new()
    }

    /// 每问题累计示例数。
    fn example_counts(&self) -> IndexMap<String, usize> {
        IndexMap::new()
    }

    /// 累计示例副本（`(决策, 是否正确)`）。
    fn feedback_examples(&self) -> IndexMap<String, Vec<(DecisionResult, bool)>> {
        IndexMap::new()
    }

    /// 从反馈日志恢复的示例数。
    fn feedback_restored(&self) -> usize {
        0
    }

    /// benefit 探索调用计数。
    fn explore_calls(&self) -> u64 {
        0
    }

    /// 接收带标签示例；达到阈值时返回新训练的 few-shot 模型。
    fn add_examples(
        &self,
        _question: &str,
        _decisions: &[DecisionResult],
        _correct: &[bool],
    ) -> Result<Option<Arc<ErrorRiskModel>>, GscDecisionError> {
        Ok(None)
    }

    /// 反馈日志后端（若启用）。
    fn feedback_store(&self) -> Option<Arc<dyn FeedbackStore>> {
        None
    }

    /// 释放外部资源。
    fn close(&self) {}

    /// 本地引擎的 `untrained_policy`（级联判断是否整单升级）。
    fn untrained_policy(&self) -> Option<&str> {
        None
    }

    /// 反馈日志路径（`info()` 展示）。
    fn feedback_path(&self) -> Option<&Path> {
        None
    }

    /// few-shot 触发阈值（`info()` 展示）。
    fn few_shot_n(&self) -> Option<usize> {
        None
    }

    /// hard gate 是否拒绝。
    fn gate_rejected(&self) -> bool {
        false
    }

    /// hard gate 放宽/收紧量。
    fn gate_delta(&self) -> f64 {
        0.0
    }

    /// conformal 证书阈值（`policy=conformal` 使用）。
    fn certificate_threshold(&self) -> Option<f64> {
        None
    }

    /// `reference_rows` 对应的参考行（特征矩阵与正确性标签），供反馈报告计数。
    fn reference_rows(&self, _question: &str) -> (Option<Vec<[f64; 6]>>, Option<Vec<f64>>) {
        (None, None)
    }
}

/// Python 真值语义（JSON 值）。
pub fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|v| v != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// 请求实际涉及的模态集合（文本由 `has_text` 控制）。
pub fn requested_modalities(has_text: bool, media: &MediaInput) -> BTreeSet<String> {
    let mut modalities = BTreeSet::new();
    if has_text {
        modalities.insert(TEXT.to_string());
    }
    if media.images.as_ref().is_some_and(|items| !items.is_empty()) {
        modalities.insert(IMAGE.to_string());
    }
    if media.videos.as_ref().is_some_and(|items| !items.is_empty()) {
        modalities.insert(VIDEO.to_string());
    }
    modalities
}

/// 请求模态中后端不支持的差集（`requested - supported`）。
pub fn missing_modalities(
    requested: &BTreeSet<String>,
    supported: &BTreeSet<String>,
) -> BTreeSet<String> {
    requested.difference(supported).cloned().collect()
}

/// 统一 readiness 报告：对象补齐 `ready`（缺省 false），非对象按真值包装。
///
/// 对应 `base.py::backend_readiness` 的报告归一化规则（探针异常在 Rust 侧由
/// 实现自行返回 `ready=false` 报告）。
pub fn backend_readiness(backend: &dyn Backend) -> Value {
    normalize_readiness(backend.readiness())
}

/// 将任意 readiness 值归一化为 `{"ready": bool, ...}`。
pub fn normalize_readiness(report: Value) -> Value {
    match report {
        Value::Object(mut map) => {
            map.entry("ready".to_string()).or_insert(Value::Bool(false));
            Value::Object(map)
        }
        other => {
            let mut map = Map::new();
            map.insert("ready".to_string(), Value::Bool(python_truthy(&other)));
            Value::Object(map)
        }
    }
}

/// 默认批量实现：逐状态调用 [`Backend::decide`]。
pub fn decide_many_states(
    backend: &dyn Backend,
    states: &[String],
    questions: &IndexMap<String, QuestionSpec>,
    media: &MediaInput,
) -> Result<Vec<BackendResult>, GscDecisionError> {
    let mut results = Vec::with_capacity(states.len());
    for state in states {
        results.push(backend.decide(state, questions, media)?);
    }
    Ok(results)
}
