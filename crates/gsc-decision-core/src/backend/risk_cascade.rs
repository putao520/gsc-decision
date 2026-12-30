//! Risk-aware 级联：按 `P(错误)` 估计（而非原始置信度）决定升级，带 hard gate
//! 回退、few-shot 重训与反馈日志恢复。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/cascade.py`（v1.16.4）
//! 的 `RiskAwareCascadeBackend`。
//! 契约锚：REQ-CASCADE-POLICY-2、REQ-RISK-FEWSHOT-4、REQ-CASCADE-USAGE-4。

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use indexmap::IndexMap;
use parking_lot::{Mutex, RwLock};
use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::risk::{
    decision_features, features_matrix, fit_logistic, gate_verdict, ErrorRiskModel, FEATURE_NAMES,
    RISK_C_DEFAULT,
};
use crate::schema::DecisionResult;
use crate::store::feedback::{
    decision_to_record, group_records, record_to_decision, FeedbackStore, JsonlFeedbackStore,
    KIND_RISK,
};

use super::cascade::{
    cascade_capabilities, cascade_close, cascade_decide, cascade_decide_many, cascade_name,
    cascade_readiness, CascadeLogic,
};
use super::{Backend, BackendResult, Capabilities, MediaInput};

/// 每问题保留的最大示例数。
pub const RISK_FEEDBACK_MAX_PER_QUESTION: usize = 1000;
/// 风险级联最多保留的问题数（内存与日志）。
pub const RISK_FEEDBACK_MAX_QUESTIONS: usize = 256;

/// few-shot 重训默认迭代上限（对应 `fit_logistic(max_iter=100)`）。
const FEW_SHOT_MAX_ITER: usize = 100;
/// few-shot 重训默认收敛容差（对应 `fit_logistic(tol=1e-8)`）。
const FEW_SHOT_TOL: f64 = 1e-8;

/// risk-aware 级联配置（除 core `risk_model`/`risk_budget` 之外的全部参数）。
#[derive(Clone, Debug, Default)]
pub struct RiskAwareConfig {
    /// 显式 hard gate（`None` 取 `risk_model.gate`）。
    pub gate: Option<Value>,
    /// hard gate 拒绝时使用的置信度阈值。
    pub fallback_threshold: f64,
    /// hard gate 判定放宽/收紧量。
    pub gate_delta: f64,
    /// few-shot 触发样本数（`None` 关闭）。
    pub few_shot_n: Option<usize>,
    /// 显式参考行（特征矩阵, 正确性标签）；`None` 时从其它问题示例推导。
    pub reference: Option<(Vec<[f64; 6]>, Vec<f64>)>,
    /// 反馈日志 JSONL 路径（`None` 只用内存）。
    pub feedback_path: Option<PathBuf>,
    /// 每问题最大示例数。
    pub max_examples_per_question: usize,
    /// 最大问题数。
    pub max_questions: usize,
}

impl RiskAwareConfig {
    /// 默认配置：`fallback_threshold = 0.6`，不启用 few-shot，内存上限为常量值。
    pub fn new(fallback_threshold: f64) -> Self {
        Self {
            gate: None,
            fallback_threshold,
            gate_delta: 0.0,
            few_shot_n: None,
            reference: None,
            feedback_path: None,
            max_examples_per_question: RISK_FEEDBACK_MAX_PER_QUESTION,
            max_questions: RISK_FEEDBACK_MAX_QUESTIONS,
        }
    }
}

/// 一条 risk few-shot 示例：`(决策, 是否正确)`。
type Example = (DecisionResult, bool);

#[derive(Default)]
struct FeedbackState {
    examples: HashMap<String, Vec<Example>>,
    few_shot_models: HashMap<String, Arc<ErrorRiskModel>>,
    since_fit: HashMap<String, usize>,
}

struct RiskLogic<'a> {
    cascade: &'a RiskAwareCascadeBackend,
}

impl CascadeLogic for RiskLogic<'_> {
    fn uncertain(&self, question: &str, decision: &DecisionResult) -> bool {
        self.cascade.escalate_for(question, decision)
    }

    fn escalation_reason(&self) -> Option<String> {
        Some(self.cascade.reason_word().to_string())
    }
}

/// risk-aware 级联后端。
///
/// 升级判定：hard gate 被拒时回退 `confidence < fallback_threshold`；否则
/// 使用该问题最新的 few-shot 模型（无则基础模型）判断 `P(error) > risk_budget`。
/// `usage.reason`：gate 被拒 → `"risk_gate"`，否则 `"risk"`。
pub struct RiskAwareCascadeBackend {
    pub primary: Arc<dyn Backend>,
    pub fallback: Arc<dyn Backend>,
    pub risk_model: Arc<ErrorRiskModel>,
    pub risk_budget: f64,
    pub gate: Option<Value>,
    pub gate_delta: f64,
    pub gate_accepted: bool,
    pub gate_worse: Vec<String>,
    pub gate_rejected: bool,
    pub fallback_threshold: f64,
    pub few_shot_n: Option<usize>,
    pub reference: Option<(Vec<[f64; 6]>, Vec<f64>)>,
    pub max_examples_per_question: usize,
    pub max_questions: usize,
    pub feedback_path: Option<PathBuf>,
    pub restored_examples: usize,
    name: String,
    reason_gate: &'static str,
    reason_plain: &'static str,
    escalation_threshold: Option<f64>,
    feedback: Option<Arc<JsonlFeedbackStore>>,
    state: RwLock<FeedbackState>,
    last_reason: Mutex<Option<String>>,
}

impl RiskAwareCascadeBackend {
    /// 构造 risk-aware 级联并校验参数范围。
    ///
    /// 校验：`risk_budget ∈ [0, 1]`、`fallback_threshold ∈ [0, 1]`、
    /// `few_shot_n` 为 `None` 或 `>= 2`、`max_examples_per_question >= 1`、
    /// `max_questions >= 1`。
    pub fn new(
        primary: Arc<dyn Backend>,
        fallback: Arc<dyn Backend>,
        risk_model: Arc<ErrorRiskModel>,
        risk_budget: f64,
        cfg: RiskAwareConfig,
    ) -> Result<Self, GscDecisionError> {
        if !(0.0..=1.0).contains(&risk_budget) {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("risk_budget must be in [0.0, 1.0], got {risk_budget}"),
            ));
        }
        if !(0.0..=1.0).contains(&cfg.fallback_threshold) {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "fallback_threshold must be in [0.0, 1.0], got {}",
                    cfg.fallback_threshold
                ),
            ));
        }
        if let Some(n) = cfg.few_shot_n {
            if n < 2 {
                return Err(GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    format!("few_shot_n must be >= 2 or None, got {n}"),
                ));
            }
        }
        if cfg.max_examples_per_question < 1 {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "max_examples_per_question must be >= 1, got {}",
                    cfg.max_examples_per_question
                ),
            ));
        }
        if cfg.max_questions < 1 {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("max_questions must be >= 1, got {}", cfg.max_questions),
            ));
        }
        let gate = cfg.gate.clone().or_else(|| risk_model.gate.clone());
        let (gate_accepted, gate_worse) = gate_verdict(gate.as_ref(), cfg.gate_delta);
        let gate_rejected = !gate_accepted;
        let name = cascade_name("risk-cascade", &*primary, &*fallback);
        let mut backend = Self {
            primary,
            fallback,
            risk_model,
            risk_budget,
            gate,
            gate_delta: cfg.gate_delta,
            gate_accepted,
            gate_worse,
            gate_rejected,
            fallback_threshold: cfg.fallback_threshold,
            few_shot_n: cfg.few_shot_n,
            reference: cfg.reference,
            max_examples_per_question: cfg.max_examples_per_question,
            max_questions: cfg.max_questions,
            feedback_path: cfg.feedback_path,
            restored_examples: 0,
            name,
            reason_gate: "risk_gate",
            reason_plain: "risk",
            escalation_threshold: None,
            feedback: None,
            state: RwLock::new(FeedbackState::default()),
            last_reason: Mutex::new(None),
        };
        backend.open_feedback()?;
        Ok(backend)
    }

    fn open_feedback(&mut self) -> Result<(), GscDecisionError> {
        let Some(path) = self.feedback_path.clone() else {
            return Ok(());
        };
        let store = Arc::new(JsonlFeedbackStore::with_default_limit(path)?);
        let records = group_records(&store.load(KIND_RISK)?, KIND_RISK);
        let mut restored: HashMap<String, Vec<Example>> = HashMap::new();
        for record in records {
            let Some(object) = record.as_object() else {
                continue;
            };
            let Some(question) = object.get("question").and_then(Value::as_str) else {
                continue;
            };
            let Some(decision_value) = object.get("decision") else {
                continue;
            };
            let Ok(decision) = record_to_decision(decision_value) else {
                continue;
            };
            let correct = object
                .get("correct")
                .map(|value| match value {
                    Value::Bool(flag) => *flag,
                    Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
                    _ => false,
                })
                .unwrap_or(false);
            restored
                .entry(question.to_string())
                .or_default()
                .push((decision, correct));
        }
        let mut state = self.state.write();
        for (question, mut bucket) in restored {
            if bucket.len() > self.max_examples_per_question {
                let overflow = bucket.len() - self.max_examples_per_question;
                bucket.drain(..overflow);
            }
            state.examples.insert(question, bucket);
        }
        let mut total = 0usize;
        for bucket in state.examples.values() {
            total += bucket.len();
        }
        self.restored_examples = total;
        if let Some(few_shot_n) = self.few_shot_n {
            let ready: Vec<(String, Vec<Example>)> = state
                .examples
                .iter()
                .filter(|(_, bucket)| bucket.len() >= few_shot_n)
                .map(|(question, bucket)| (question.clone(), bucket.clone()))
                .collect();
            for (question, bucket) in ready {
                let model = self.fit_model_locked(&state, &question, &bucket);
                state.few_shot_models.insert(question.clone(), model);
                state.since_fit.insert(question, 0);
            }
        }
        self.feedback = Some(store);
        Ok(())
    }

    /// 当前生效的升级原因词（gate 被拒 → `reason_gate`，否则 `reason_plain`）。
    pub fn reason_word(&self) -> &'static str {
        if self.gate_rejected {
            self.reason_gate
        } else {
            self.reason_plain
        }
    }

    /// 直接按给定错误概率阈值判定升级（conformal 证书阈值语义）。
    pub(crate) fn set_escalation_threshold(&mut self, threshold: Option<f64>) {
        self.escalation_threshold = threshold;
    }

    /// 覆盖升级原因词（conformal 使用 `conformal_gate` / `conformal`）。
    pub(crate) fn set_reason_words(&mut self, gate_word: &'static str, plain_word: &'static str) {
        self.reason_gate = gate_word;
        self.reason_plain = plain_word;
    }

    pub(crate) fn model_for(&self, question: &str) -> Arc<ErrorRiskModel> {
        let state = self.state.read();
        state
            .few_shot_models
            .get(question)
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::clone(&self.risk_model))
    }

    /// 单条决策的升级判定（风险模型或 gate 回退阈值）。
    pub fn escalate_for(&self, question: &str, decision: &DecisionResult) -> bool {
        if self.gate_rejected {
            return decision.confidence() < self.fallback_threshold;
        }
        let model = self.model_for(question);
        match self.escalation_threshold {
            Some(threshold) => model.predict_error(decision) > threshold,
            None => model.should_escalate(decision, self.risk_budget),
        }
    }

    /// 计算参考行（`reference` 优先，否则取其它问题的全部示例）。
    fn reference_rows_locked(
        &self,
        state: &FeedbackState,
        question: &str,
    ) -> (Option<Vec<[f64; 6]>>, Option<Vec<f64>>) {
        if let Some((features, labels)) = &self.reference {
            return (Some(features.clone()), Some(labels.clone()));
        }
        let mut others: Vec<&Example> = Vec::new();
        for (name, bucket) in &state.examples {
            if name != question {
                others.extend(bucket.iter());
            }
        }
        if others.is_empty() {
            return (None, None);
        }
        let decisions: Vec<DecisionResult> = others.iter().map(|(d, _)| d.clone()).collect();
        let features = features_matrix(&decisions);
        let labels: Vec<f64> = others
            .iter()
            .map(|(_, correct)| if *correct { 1.0 } else { 0.0 })
            .collect();
        (Some(features), Some(labels))
    }

    /// 对外暴露参考行（同一 `reference_rows` 语义，供反馈报告使用）。
    pub fn reference_rows(&self, question: &str) -> (Option<Vec<[f64; 6]>>, Option<Vec<f64>>) {
        let state = self.state.read();
        self.reference_rows_locked(&state, question)
    }

    fn fit_model_locked(
        &self,
        state: &FeedbackState,
        question: &str,
        own_bucket: &[Example],
    ) -> Arc<ErrorRiskModel> {
        let own_features: Vec<[f64; 6]> = own_bucket
            .iter()
            .map(|(decision, _)| decision_features(decision))
            .collect();
        let own_errors: Vec<f64> = own_bucket
            .iter()
            .map(|(_, correct)| if *correct { 0.0 } else { 1.0 })
            .collect();
        let (reference_features, reference_labels) = self.reference_rows_locked(state, question);
        let mut features = own_features;
        let mut labels = own_errors;
        if let (Some(ref_features), Some(ref_labels)) = (reference_features, reference_labels) {
            features.extend(ref_features);
            labels.extend(ref_labels.iter().map(|label| 1.0 - label));
        }
        // 模型特征序保持 `self.risk_model.feature_names`；`fit_logistic` 总是
        // 产出完整 6 维权重，旧格式（3 特征）模型按名字提取列并回填零权重。
        let columns: Vec<usize> = self
            .risk_model
            .feature_names
            .iter()
            .map(|name| {
                FEATURE_NAMES
                    .iter()
                    .position(|candidate| candidate == name)
                    .unwrap_or_else(|| panic!("unknown risk feature name: {name}"))
            })
            .collect();
        let projected: Vec<[f64; 6]> = features
            .iter()
            .map(|row| {
                let mut new_row = [0.0_f64; 6];
                for (slot, column) in columns.iter().enumerate() {
                    new_row[slot] = row[*column];
                }
                new_row
            })
            .collect();
        let (fitted_weights, bias) = fit_logistic(
            &projected,
            &labels,
            RISK_C_DEFAULT,
            FEW_SHOT_MAX_ITER,
            FEW_SHOT_TOL,
        );
        let weights: Vec<f64> = (0..columns.len())
            .map(|slot| fitted_weights[slot])
            .collect();
        Arc::new(ErrorRiskModel::new(
            weights,
            bias,
            self.risk_model.feature_names.clone(),
            None,
        ))
    }
}

impl Backend for RiskAwareCascadeBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        cascade_capabilities(&*self.primary, &*self.fallback, self.few_shot_n.is_some())
    }

    fn readiness(&self) -> Value {
        cascade_readiness(&*self.primary, &*self.fallback, &self.name)
    }

    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        let logic = RiskLogic { cascade: self };
        cascade_decide(
            &*self.primary,
            &*self.fallback,
            &logic,
            &self.last_reason,
            state,
            questions,
            media,
        )
    }

    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        let logic = RiskLogic { cascade: self };
        cascade_decide_many(
            &*self.primary,
            &*self.fallback,
            &logic,
            &self.last_reason,
            states,
            questions,
            media,
        )
    }

    fn risk_model(&self) -> Option<Arc<ErrorRiskModel>> {
        Some(Arc::clone(&self.risk_model))
    }

    fn risk_budget(&self) -> Option<f64> {
        Some(self.risk_budget)
    }

    fn escalation_reason(&self) -> Option<String> {
        Some(self.reason_word().to_string())
    }

    fn few_shot_questions(&self) -> Vec<String> {
        let state = self.state.read();
        let mut names: Vec<String> = state.few_shot_models.keys().cloned().collect();
        names.sort();
        names
    }

    fn example_counts(&self) -> IndexMap<String, usize> {
        let state = self.state.read();
        let mut counts = IndexMap::new();
        for (question, bucket) in &state.examples {
            counts.insert(question.clone(), bucket.len());
        }
        counts
    }

    fn feedback_examples(&self) -> IndexMap<String, Vec<(DecisionResult, bool)>> {
        let state = self.state.read();
        let mut examples = IndexMap::new();
        for (question, bucket) in &state.examples {
            examples.insert(question.clone(), bucket.clone());
        }
        examples
    }

    fn feedback_restored(&self) -> usize {
        self.restored_examples
    }

    fn add_examples(
        &self,
        question: &str,
        decisions: &[DecisionResult],
        correct: &[bool],
    ) -> Result<Option<Arc<ErrorRiskModel>>, GscDecisionError> {
        let Some(few_shot_n) = self.few_shot_n else {
            return Ok(None);
        };
        if decisions.len() != correct.len() {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "decisions and correct must have the same length",
            ));
        }
        let mut state = self.state.write();
        if !state.examples.contains_key(question) && state.examples.len() >= self.max_questions {
            return Err(GscDecisionError::new(
                ErrorCode::FeedbackLimitExceeded,
                format!(
                    "too many feedback questions: at most {}",
                    self.max_questions
                ),
            ));
        }
        // 先写日志，再入内存：落盘失败则整个请求失败，避免重启后丢示例。
        if let Some(store) = &self.feedback {
            if !decisions.is_empty() {
                let records: Vec<Value> = decisions
                    .iter()
                    .zip(correct.iter())
                    .map(|(decision, flag)| {
                        let mut record = Map::new();
                        record.insert("kind".to_string(), Value::String(KIND_RISK.to_string()));
                        record.insert("question".to_string(), Value::String(question.to_string()));
                        record.insert("decision".to_string(), decision_to_record(decision));
                        record.insert(
                            "correct".to_string(),
                            Value::from(if *flag { 1u64 } else { 0u64 }),
                        );
                        Value::Object(record)
                    })
                    .collect();
                store.append(&records)?;
            }
        }
        {
            let bucket = state.examples.entry(question.to_string()).or_default();
            for (decision, flag) in decisions.iter().zip(correct.iter()) {
                bucket.push((decision.clone(), *flag));
            }
            if bucket.len() > self.max_examples_per_question {
                let overflow = bucket.len() - self.max_examples_per_question;
                bucket.drain(..overflow);
            }
        }
        let bucket_len = state
            .examples
            .get(question)
            .map(|bucket| bucket.len())
            .unwrap_or(0);
        let pending = state.since_fit.get(question).copied().unwrap_or(0) + decisions.len();
        if bucket_len < few_shot_n {
            state.since_fit.insert(question.to_string(), pending);
            return Ok(None);
        }
        if state.few_shot_models.contains_key(question) && pending < few_shot_n {
            state.since_fit.insert(question.to_string(), pending);
            return Ok(None);
        }
        let bucket_snapshot = state.examples.get(question).cloned().unwrap_or_default();
        let model = self.fit_model_locked(&state, question, &bucket_snapshot);
        state
            .few_shot_models
            .insert(question.to_string(), Arc::clone(&model));
        state.since_fit.insert(question.to_string(), 0);
        Ok(Some(model))
    }

    fn feedback_store(&self) -> Option<Arc<dyn FeedbackStore>> {
        self.feedback
            .as_ref()
            .map(|store| Arc::clone(store) as Arc<dyn FeedbackStore>)
    }

    fn feedback_path(&self) -> Option<&std::path::Path> {
        self.feedback_path.as_deref()
    }

    fn few_shot_n(&self) -> Option<usize> {
        self.few_shot_n
    }

    fn gate_rejected(&self) -> bool {
        self.gate_rejected
    }

    fn gate_delta(&self) -> f64 {
        self.gate_delta
    }

    fn reference_rows(&self, question: &str) -> (Option<Vec<[f64; 6]>>, Option<Vec<f64>>) {
        RiskAwareCascadeBackend::reference_rows(self, question)
    }

    fn untrained_policy(&self) -> Option<&str> {
        self.primary.untrained_policy()
    }

    fn close(&self) {
        cascade_close(&*self.primary, &*self.fallback);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MediaInput;
    use crate::schema::NoulResult;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn noul(confidence: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult {
            r#type: "noul".to_string(),
            noul: confidence,
            confidence,
        })
    }

    fn questions(names: &[&str]) -> IndexMap<String, QuestionSpec> {
        let mut map = IndexMap::new();
        for name in names {
            map.insert(
                (*name).to_string(),
                QuestionSpec::Noul {
                    instructions: format!("?{name}"),
                    criteria: None,
                },
            );
        }
        map
    }

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(tag: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "gsc-risk-cascade-test-{}-{}-{}.jsonl",
                std::process::id(),
                id,
                tag
            ));
            let _ = std::fs::remove_file(&path);
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    struct StubBackend {
        name: String,
        confidence: HashMap<String, f64>,
        calls: Mutex<Vec<(String, Vec<String>)>>,
        modalities: BTreeSet<String>,
    }

    impl StubBackend {
        fn new(name: &str, confidence: &[(&str, f64)]) -> Self {
            let mut modalities = BTreeSet::new();
            modalities.insert(crate::backend::TEXT.to_string());
            Self {
                name: name.to_string(),
                confidence: confidence
                    .iter()
                    .map(|(key, value)| ((*key).to_string(), *value))
                    .collect(),
                calls: Mutex::new(Vec::new()),
                modalities,
            }
        }

        fn calls(&self) -> Vec<(String, Vec<String>)> {
            self.calls.lock().clone()
        }
    }

    impl Backend for StubBackend {
        fn name(&self) -> &str {
            &self.name
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                modalities: self.modalities.clone(),
                accepts_feedback: false,
            }
        }

        fn readiness(&self) -> Value {
            serde_json::json!({"ready": true})
        }

        fn decide(
            &self,
            state: &str,
            questions: &IndexMap<String, QuestionSpec>,
            _media: &MediaInput,
        ) -> Result<BackendResult, GscDecisionError> {
            self.calls
                .lock()
                .push((state.to_string(), questions.keys().cloned().collect()));
            let mut decisions = IndexMap::new();
            for name in questions.keys() {
                let confidence = self.confidence.get(name).copied().unwrap_or(0.9);
                decisions.insert(name.clone(), noul(confidence));
            }
            let mut usage = IndexMap::new();
            usage.insert("calls".to_string(), Value::from(1u64));
            Ok(BackendResult::new(decisions, usage))
        }

        fn decide_many(
            &self,
            states: &[String],
            questions: &IndexMap<String, QuestionSpec>,
            media: &MediaInput,
        ) -> Result<Vec<BackendResult>, GscDecisionError> {
            let mut results = Vec::with_capacity(states.len());
            for state in states {
                results.push(self.decide(state, questions, media)?);
            }
            Ok(results)
        }
    }

    fn legacy_risk_model() -> Arc<ErrorRiskModel> {
        // z = -20*confidence + 14：confident → P(error)~0，边缘 0.55 → ~0.95
        Arc::new(ErrorRiskModel::new(
            vec![-20.0, 0.0, 0.0],
            14.0,
            vec![
                "confidence".to_string(),
                "entropy".to_string(),
                "margin".to_string(),
            ],
            None,
        ))
    }

    fn risk_cascade(
        primary: Arc<StubBackend>,
        fallback: Arc<StubBackend>,
        budget: f64,
        cfg: RiskAwareConfig,
    ) -> RiskAwareCascadeBackend {
        RiskAwareCascadeBackend::new(primary, fallback, legacy_risk_model(), budget, cfg)
            .expect("risk cascade")
    }

    #[test]
    fn validates_bounds_and_config() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.9)]));
        assert!(RiskAwareCascadeBackend::new(
            primary.clone(),
            fallback.clone(),
            legacy_risk_model(),
            1.5,
            RiskAwareConfig::new(0.6)
        )
        .is_err());
        assert!(RiskAwareCascadeBackend::new(
            primary.clone(),
            fallback.clone(),
            legacy_risk_model(),
            0.05,
            RiskAwareConfig::new(1.5)
        )
        .is_err());
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.few_shot_n = Some(1);
        assert!(RiskAwareCascadeBackend::new(
            primary.clone(),
            fallback.clone(),
            legacy_risk_model(),
            0.05,
            cfg
        )
        .is_err());
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.max_questions = 0;
        assert!(RiskAwareCascadeBackend::new(
            primary.clone(),
            fallback.clone(),
            legacy_risk_model(),
            0.05,
            cfg
        )
        .is_err());
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.max_examples_per_question = 0;
        assert!(
            RiskAwareCascadeBackend::new(primary, fallback, legacy_risk_model(), 0.05, cfg)
                .is_err()
        );
    }

    #[test]
    fn escalates_by_p_error_and_sets_reason() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let cascade = risk_cascade(primary, fallback.clone(), 0.5, RiskAwareConfig::new(0.6));
        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(
            fallback.calls(),
            vec![("s".to_string(), vec!["b".to_string()])]
        );
        assert_eq!(result.decisions["b"].confidence(), 0.99);
        assert_eq!(result.usage["escalated"], Value::from(1u64));
        assert_eq!(result.usage["reason"], Value::String("risk".to_string()));
        assert_eq!(cascade.escalation_reason().as_deref(), Some("risk"));
    }

    #[test]
    fn skips_when_all_confident() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95), ("b", 0.92)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.0)]));
        let cascade = risk_cascade(primary, fallback.clone(), 0.05, RiskAwareConfig::new(0.6));
        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert!(fallback.calls().is_empty());
        assert_eq!(result.usage["escalated"], Value::from(0u64));
        assert!(result.usage.get("reason").is_none());
    }

    #[test]
    fn rejected_gate_falls_back_to_confidence_threshold() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let model = Arc::new(ErrorRiskModel::new(
            vec![-20.0, 0.0, 0.0],
            14.0,
            vec![
                "confidence".to_string(),
                "entropy".to_string(),
                "margin".to_string(),
            ],
            Some(serde_json::json!({"accepted": false, "worse": ["selective risk"]})),
        ));
        let cascade =
            RiskAwareCascadeBackend::new(primary, fallback, model, 0.5, RiskAwareConfig::new(0.6))
                .expect("cascade");
        assert!(cascade.gate_rejected());
        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(
            result.usage["reason"],
            Value::String("risk_gate".to_string())
        );
        assert_eq!(result.usage["escalated"], Value::from(1u64));
        assert_eq!(cascade.escalation_reason().as_deref(), Some("risk_gate"));
    }

    #[test]
    fn gate_delta_can_relax_rejection() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.9)]));
        let gate = serde_json::json!({"excess": {"risk": 0.01}});
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.gate = Some(gate.clone());
        cfg.gate_delta = 0.0;
        let rejected = RiskAwareCascadeBackend::new(
            primary.clone(),
            fallback.clone(),
            legacy_risk_model(),
            0.05,
            cfg,
        )
        .expect("cascade");
        assert!(rejected.gate_rejected());

        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.gate = Some(gate);
        cfg.gate_delta = 0.02;
        let relaxed =
            RiskAwareCascadeBackend::new(primary, fallback, legacy_risk_model(), 0.05, cfg)
                .expect("cascade");
        assert!(!relaxed.gate_rejected());
        assert_eq!(relaxed.escalation_reason().as_deref(), Some("risk"));
    }

    #[test]
    fn few_shot_threshold_table_and_refit_cadence() {
        let primary = Arc::new(StubBackend::new("local", &[("q", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("q", 0.9)]));
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.few_shot_n = Some(4);
        let cascade = risk_cascade(primary, fallback, 0.05, cfg);
        assert!(cascade.capabilities().accepts_feedback);

        // 3 个示例：未达阈值 → None
        let decisions = vec![noul(0.9)];
        assert!(cascade
            .add_examples("q", &decisions, &[true])
            .expect("add")
            .is_none());
        assert!(cascade
            .add_examples("q", &decisions, &[false])
            .expect("add")
            .is_none());
        assert!(cascade
            .add_examples("q", &decisions, &[true])
            .expect("add")
            .is_none());
        assert_eq!(cascade.example_counts()["q"], 3);
        assert!(cascade.few_shot_questions().is_empty());

        // 第 4 个示例：触发重训
        let model = cascade
            .add_examples("q", &decisions, &[false])
            .expect("add")
            .expect("model");
        assert_eq!(cascade.few_shot_questions(), vec!["q".to_string()]);
        assert_eq!(model.feature_names, legacy_risk_model().feature_names);
        assert!(model.gate.is_none());

        // pending < few_shot_n：不再重训（3 次均 None）
        for _ in 0..3 {
            assert!(cascade
                .add_examples("q", &decisions, &[true])
                .expect("add")
                .is_none());
        }
        // pending 累计达到 few_shot_n（第 4 个新示例）：再次重训
        assert!(cascade
            .add_examples("q", &decisions, &[false])
            .expect("add")
            .is_some());
    }

    #[test]
    fn add_examples_requires_few_shot_and_limits_questions_and_truncates() {
        let primary = Arc::new(StubBackend::new("local", &[("q", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("q", 0.9)]));
        let cascade = risk_cascade(
            primary.clone(),
            fallback.clone(),
            0.05,
            RiskAwareConfig::new(0.6),
        );
        assert!(!cascade.capabilities().accepts_feedback);
        assert!(cascade
            .add_examples("q", &[noul(0.9)], &[true])
            .expect("noop")
            .is_none());
        assert!(cascade.example_counts().is_empty());

        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.few_shot_n = Some(2);
        cfg.max_questions = 1;
        cfg.max_examples_per_question = 3;
        let cascade = risk_cascade(primary, fallback, 0.05, cfg);
        cascade
            .add_examples("q1", &[noul(0.9)], &[true])
            .expect("first question");
        let error = cascade
            .add_examples("q2", &[noul(0.9)], &[true])
            .expect_err("limit");
        assert_eq!(error.code, ErrorCode::FeedbackLimitExceeded);

        // 每问题保留最新 3 条
        for _ in 0..4 {
            cascade
                .add_examples("q1", &[noul(0.8)], &[false])
                .expect("append");
        }
        assert_eq!(cascade.example_counts()["q1"], 3);
        let examples = cascade.feedback_examples();
        assert_eq!(examples["q1"].len(), 3);
    }

    #[test]
    fn feedback_journal_persists_and_restores() {
        let temp = TempFile::new("persist");
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.few_shot_n = Some(2);
        cfg.feedback_path = Some(temp.path.clone());
        let cascade = risk_cascade(
            Arc::new(StubBackend::new("local", &[("q", 0.9)])),
            Arc::new(StubBackend::new("remote", &[("q", 0.9)])),
            0.05,
            cfg.clone(),
        );
        cascade
            .add_examples("q", &[noul(0.9), noul(0.4)], &[true, false])
            .expect("append");
        assert!(cascade.feedback_store().is_some());
        assert_eq!(cascade.feedback_restored(), 0);
        drop(cascade);

        let restored = risk_cascade(
            Arc::new(StubBackend::new("local", &[("q", 0.9)])),
            Arc::new(StubBackend::new("remote", &[("q", 0.9)])),
            0.05,
            cfg,
        );
        assert_eq!(restored.feedback_restored(), 2);
        assert_eq!(restored.feedback_path(), Some(temp.path.as_path()));
        assert_eq!(restored.example_counts()["q"], 2);
        assert_eq!(restored.few_shot_questions(), vec!["q".to_string()]);
    }

    #[test]
    fn reference_rows_use_explicit_reference_then_other_questions() {
        let primary = Arc::new(StubBackend::new("local", &[("q", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("q", 0.9)]));
        let reference = (vec![decision_features(&noul(0.9))], vec![1.0]);
        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.reference = Some(reference.clone());
        cfg.few_shot_n = Some(2);
        let cascade = risk_cascade(primary.clone(), fallback.clone(), 0.05, cfg);
        let (features, labels) = cascade.reference_rows("q");
        assert_eq!(features.as_ref().map(|rows| rows.len()), Some(1));
        assert_eq!(labels, Some(vec![1.0]));

        let mut cfg = RiskAwareConfig::new(0.6);
        cfg.few_shot_n = Some(2);
        let cascade = risk_cascade(primary, fallback, 0.05, cfg);
        let (features, labels) = cascade.reference_rows("q");
        assert!(features.is_none() && labels.is_none());
        cascade
            .add_examples("other", &[noul(0.8), noul(0.3)], &[true, false])
            .expect("other examples");
        let (features, labels) = cascade.reference_rows("q");
        assert_eq!(features.as_ref().map(|rows| rows.len()), Some(2));
        assert_eq!(labels, Some(vec![1.0, 0.0]));
    }
}
