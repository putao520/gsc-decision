//! 级联后端：先本地（primary），仅在低置信度/缺模态/未训练时升级到
//! fallback（外部模型）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/cascade.py`（v1.16.4）。
//! 契约锚：REQ-CASCADE-POLICY-2、REQ-CASCADE-USAGE-4、REQ-CASCADE-BACKENDS-1。

use std::collections::BTreeSet;
use std::sync::Arc;

use indexmap::IndexMap;
use parking_lot::Mutex;
use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::schema::DecisionResult;

use super::{
    backend_readiness, missing_modalities, python_truthy, requested_modalities, Backend,
    BackendResult, Capabilities, MediaInput,
};

/// 基础置信度级联的默认升级阈值。
pub const DEFAULT_THRESHOLD: f64 = 0.6;

/// 级联内部升级判定逻辑（基础阈值 / risk / conformal 各自实现）。
pub(crate) trait CascadeLogic {
    /// 该问题的决策是否需要升级。
    fn uncertain(&self, question: &str, decision: &DecisionResult) -> bool;
    /// 写入 `usage.reason` 的原因（`None` 表示不写）。
    fn escalation_reason(&self) -> Option<String>;
    /// 升级调用 fallback 后、合并结果前的钩子。
    fn on_escalated(&self, _decisions: &IndexMap<String, DecisionResult>) {}
}

struct ThresholdLogic {
    threshold: f64,
}

impl CascadeLogic for ThresholdLogic {
    fn uncertain(&self, _question: &str, decision: &DecisionResult) -> bool {
        decision.confidence() < self.threshold
    }

    fn escalation_reason(&self) -> Option<String> {
        None
    }
}

/// 合并 primary 与 fallback 的 usage（`fallback` 子字典 + `escalated` + 可选 `reason`）。
pub(crate) fn merge_usage(
    primary_usage: &IndexMap<String, Value>,
    fallback_usage: &IndexMap<String, Value>,
    escalated: usize,
    reason: Option<&str>,
) -> IndexMap<String, Value> {
    let mut usage = primary_usage.clone();
    let mut fallback_map = Map::new();
    for (key, value) in fallback_usage {
        fallback_map.insert(key.clone(), value.clone());
    }
    usage.insert("fallback".to_string(), Value::Object(fallback_map));
    usage.insert("escalated".to_string(), Value::from(escalated as u64));
    if let Some(reason) = reason {
        usage.insert("reason".to_string(), Value::String(reason.to_string()));
    }
    usage
}

/// 级联名称：`{prefix}[{primary.name}->{fallback.name}]`。
pub(crate) fn cascade_name(prefix: &str, primary: &dyn Backend, fallback: &dyn Backend) -> String {
    format!("{prefix}[{}->{}]", primary.name(), fallback.name())
}

/// 级联能力：模态为 primary ∪ fallback。
pub(crate) fn cascade_capabilities(
    primary: &dyn Backend,
    fallback: &dyn Backend,
    accepts_feedback: bool,
) -> Capabilities {
    let mut modalities: BTreeSet<String> = primary.capabilities().modalities;
    modalities.extend(fallback.capabilities().modalities);
    Capabilities {
        modalities,
        accepts_feedback,
    }
}

/// 级联就绪报告：primary 就绪即 ready；fallback 不就绪则 `degraded: true`。
pub(crate) fn cascade_readiness(
    primary: &dyn Backend,
    fallback: &dyn Backend,
    name: &str,
) -> Value {
    let primary_report = backend_readiness(primary);
    let fallback_report = backend_readiness(fallback);
    let primary_ready = primary_report.get("ready").is_some_and(python_truthy);
    let fallback_ready = fallback_report.get("ready").is_some_and(python_truthy);
    let mut report = Map::new();
    report.insert("ready".to_string(), Value::Bool(primary_ready));
    report.insert("backend".to_string(), Value::String(name.to_string()));
    report.insert("primary".to_string(), primary_report);
    report.insert("fallback".to_string(), fallback_report);
    if !fallback_ready {
        report.insert("degraded".to_string(), Value::Bool(true));
    }
    Value::Object(report)
}

/// primary 未训练且 `untrained_policy == "fallback"` 时整单升级。
pub fn cascade_untrained_falls_back(primary: &dyn Backend) -> bool {
    primary.untrained_policy() == Some("fallback")
}

/// 关闭 primary 与 fallback。
pub(crate) fn cascade_close(primary: &dyn Backend, fallback: &dyn Backend) {
    primary.close();
    fallback.close();
}

fn record_reason(last_reason: &Mutex<Option<String>>, reason: Option<&str>) {
    *last_reason.lock() = reason.map(str::to_string);
}

pub(crate) fn cascade_decide(
    primary: &dyn Backend,
    fallback: &dyn Backend,
    logic: &dyn CascadeLogic,
    last_reason: &Mutex<Option<String>>,
    state: &str,
    questions: &IndexMap<String, QuestionSpec>,
    media: &MediaInput,
) -> Result<BackendResult, GscDecisionError> {
    let requested = requested_modalities(true, media);
    let missing = missing_modalities(&requested, &primary.capabilities().modalities);
    if !missing.is_empty() {
        let result = fallback.decide(state, questions, media)?;
        logic.on_escalated(&result.decisions);
        record_reason(last_reason, Some("modality"));
        let usage = merge_usage(
            &IndexMap::new(),
            &result.usage,
            questions.len(),
            Some("modality"),
        );
        return Ok(BackendResult::new(result.decisions, usage));
    }

    let primary_result = match primary.decide(state, questions, media) {
        Ok(result) => result,
        Err(error) if error.code == ErrorCode::UntrainedHeads => {
            if !cascade_untrained_falls_back(primary) {
                return Err(error);
            }
            let result = fallback.decide(state, questions, media)?;
            logic.on_escalated(&result.decisions);
            record_reason(last_reason, Some("untrained"));
            let usage = merge_usage(
                &IndexMap::new(),
                &result.usage,
                questions.len(),
                Some("untrained"),
            );
            return Ok(BackendResult::new(result.decisions, usage));
        }
        Err(error) => return Err(error),
    };

    let uncertain: Vec<String> = primary_result
        .decisions
        .iter()
        .filter(|(name, decision)| logic.uncertain(name, decision))
        .map(|(name, _)| name.clone())
        .collect();
    if uncertain.is_empty() {
        let mut usage = primary_result.usage.clone();
        usage.insert("escalated".to_string(), Value::from(0u64));
        record_reason(last_reason, None);
        return Ok(BackendResult::new(primary_result.decisions, usage));
    }

    let mut subset = IndexMap::with_capacity(uncertain.len());
    for name in &uncertain {
        let spec = questions.get(name).ok_or_else(|| {
            GscDecisionError::new(
                ErrorCode::Internal,
                "primary backend returned a decision for an unknown question",
            )
        })?;
        subset.insert(name.clone(), spec.clone());
    }
    let fallback_result = fallback.decide(state, &subset, media)?;
    logic.on_escalated(&fallback_result.decisions);
    let mut merged = primary_result.decisions.clone();
    for (name, decision) in fallback_result.decisions {
        merged.insert(name, decision);
    }
    let reason = logic.escalation_reason();
    record_reason(last_reason, reason.as_deref());
    let usage = merge_usage(
        &primary_result.usage,
        &fallback_result.usage,
        uncertain.len(),
        reason.as_deref(),
    );
    Ok(BackendResult::new(merged, usage))
}

pub(crate) fn cascade_decide_many(
    primary: &dyn Backend,
    fallback: &dyn Backend,
    logic: &dyn CascadeLogic,
    last_reason: &Mutex<Option<String>>,
    states: &[String],
    questions: &IndexMap<String, QuestionSpec>,
    media: &MediaInput,
) -> Result<Vec<BackendResult>, GscDecisionError> {
    if states.is_empty() {
        return Ok(Vec::new());
    }
    let requested = requested_modalities(true, media);
    let missing = missing_modalities(&requested, &primary.capabilities().modalities);
    if !missing.is_empty() {
        let fallback_results = fallback.decide_many(states, questions, media)?;
        record_reason(last_reason, Some("modality"));
        let mut results = Vec::with_capacity(fallback_results.len());
        for result in fallback_results {
            logic.on_escalated(&result.decisions);
            let usage = merge_usage(
                &IndexMap::new(),
                &result.usage,
                questions.len(),
                Some("modality"),
            );
            results.push(BackendResult::new(result.decisions, usage));
        }
        return Ok(results);
    }

    let primary_results = match primary.decide_many(states, questions, media) {
        Ok(results) => results,
        Err(error) if error.code == ErrorCode::UntrainedHeads => {
            if !cascade_untrained_falls_back(primary) {
                return Err(error);
            }
            let fallback_results = fallback.decide_many(states, questions, media)?;
            record_reason(last_reason, Some("untrained"));
            let mut results = Vec::with_capacity(fallback_results.len());
            for result in fallback_results {
                logic.on_escalated(&result.decisions);
                let usage = merge_usage(
                    &IndexMap::new(),
                    &result.usage,
                    questions.len(),
                    Some("untrained"),
                );
                results.push(BackendResult::new(result.decisions, usage));
            }
            return Ok(results);
        }
        Err(error) => return Err(error),
    };
    if primary_results.len() != states.len() {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "primary backend decide_many returned {} results for {} states",
                primary_results.len(),
                states.len()
            ),
        ));
    }

    let mut results = Vec::with_capacity(states.len());
    for (state, primary_result) in states.iter().zip(primary_results) {
        let uncertain: Vec<String> = primary_result
            .decisions
            .iter()
            .filter(|(name, decision)| logic.uncertain(name, decision))
            .map(|(name, _)| name.clone())
            .collect();
        if uncertain.is_empty() {
            let mut usage = primary_result.usage.clone();
            usage.insert("escalated".to_string(), Value::from(0u64));
            results.push(BackendResult::new(primary_result.decisions, usage));
            continue;
        }
        let mut subset = IndexMap::with_capacity(uncertain.len());
        for name in &uncertain {
            let spec = questions.get(name).ok_or_else(|| {
                GscDecisionError::new(
                    ErrorCode::Internal,
                    "primary backend returned a decision for an unknown question",
                )
            })?;
            subset.insert(name.clone(), spec.clone());
        }
        let fallback_result = fallback.decide(state, &subset, media)?;
        logic.on_escalated(&fallback_result.decisions);
        let mut merged = primary_result.decisions.clone();
        for (name, decision) in fallback_result.decisions {
            merged.insert(name, decision);
        }
        let reason = logic.escalation_reason();
        record_reason(last_reason, reason.as_deref());
        let usage = merge_usage(
            &primary_result.usage,
            &fallback_result.usage,
            uncertain.len(),
            reason.as_deref(),
        );
        results.push(BackendResult::new(merged, usage));
    }
    Ok(results)
}

/// 置信度阈值级联后端。
///
/// 前缀：`cascade[{primary}->{fallback}]`；`Capabilities.modalities` 为两边并集，
/// 不接收反馈。`readiness` 在 fallback 不就绪时标记 `degraded: true`。
pub struct CascadeBackend {
    pub primary: Arc<dyn Backend>,
    pub fallback: Arc<dyn Backend>,
    pub threshold: f64,
    pub last_reason: Mutex<Option<String>>,
    name: String,
}

impl CascadeBackend {
    /// 构造级联；`threshold` 必须落在 `[0.0, 1.0]`。
    pub fn new(
        primary: Arc<dyn Backend>,
        fallback: Arc<dyn Backend>,
        threshold: f64,
    ) -> Result<Self, GscDecisionError> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("threshold must be in [0.0, 1.0], got {threshold}"),
            ));
        }
        let name = cascade_name("cascade", &*primary, &*fallback);
        Ok(Self {
            primary,
            fallback,
            threshold,
            last_reason: Mutex::new(None),
            name,
        })
    }

    /// primary 未训练且策略为 `fallback` 时是否整单升级。
    pub fn untrained_falls_back(&self) -> bool {
        cascade_untrained_falls_back(&*self.primary)
    }
}

impl Backend for CascadeBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        cascade_capabilities(&*self.primary, &*self.fallback, false)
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
        let logic = ThresholdLogic {
            threshold: self.threshold,
        };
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
        let logic = ThresholdLogic {
            threshold: self.threshold,
        };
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

    fn escalation_reason(&self) -> Option<String> {
        self.last_reason.lock().clone()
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
    use crate::backend::{IMAGE, TEXT};
    use crate::schema::NoulResult;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};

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

    #[derive(Debug)]
    struct StubBackend {
        name: String,
        confidence: HashMap<String, f64>,
        modalities: BTreeSet<String>,
        calls: Mutex<Vec<(String, Vec<String>)>>,
        usage: IndexMap<String, Value>,
        untrained_error: AtomicBool,
        untrained_policy: Option<String>,
        ready: bool,
    }

    impl StubBackend {
        fn new(name: &str, confidence: &[(&str, f64)]) -> Self {
            let mut modalities = BTreeSet::new();
            modalities.insert(TEXT.to_string());
            let mut usage = IndexMap::new();
            usage.insert("calls".to_string(), Value::from(1u64));
            Self {
                name: name.to_string(),
                confidence: confidence
                    .iter()
                    .map(|(key, value)| ((*key).to_string(), *value))
                    .collect(),
                modalities,
                calls: Mutex::new(Vec::new()),
                usage,
                untrained_error: AtomicBool::new(false),
                untrained_policy: None,
                ready: true,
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
            serde_json::json!({"ready": self.ready})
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
            if self.untrained_error.load(Ordering::SeqCst) {
                return Err(GscDecisionError::untrained_heads("sig", None));
            }
            let mut decisions = IndexMap::new();
            for name in questions.keys() {
                let confidence = self.confidence.get(name).copied().unwrap_or(0.9);
                decisions.insert(name.clone(), noul(confidence));
            }
            Ok(BackendResult::new(decisions, self.usage.clone()))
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

        fn untrained_policy(&self) -> Option<&str> {
            self.untrained_policy.as_deref()
        }
    }

    fn cascade(
        primary: Arc<StubBackend>,
        fallback: Arc<StubBackend>,
        threshold: f64,
    ) -> CascadeBackend {
        CascadeBackend::new(primary, fallback, threshold).expect("cascade")
    }

    #[test]
    fn cascade_validates_threshold_and_exposes_union_capabilities() {
        assert!(CascadeBackend::new(
            Arc::new(StubBackend::new("local", &[])),
            Arc::new(StubBackend::new("remote", &[])),
            1.5
        )
        .is_err());

        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.9)]));
        let backend = cascade(primary, fallback, 0.6);
        assert_eq!(backend.name(), "cascade[local->remote]");
        let caps = backend.capabilities();
        assert!(caps.modalities.contains(TEXT));
        assert!(!caps.modalities.contains(IMAGE));
        assert!(!caps.accepts_feedback);
    }

    #[test]
    fn cascade_skips_escalation_when_confident() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95), ("b", 0.92)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.0)]));
        let backend = cascade(primary, fallback.clone(), 0.6);
        let result = backend
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(result.usage["escalated"], Value::from(0u64));
        assert_eq!(result.usage["calls"], Value::from(1u64));
        assert!(result.usage.get("reason").is_none());
        assert!(fallback.calls().is_empty());
        assert_eq!(backend.escalation_reason(), None);
    }

    #[test]
    fn cascade_escalates_only_uncertain_subset() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let backend = cascade(primary, fallback.clone(), 0.6);
        let result = backend
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(
            fallback.calls(),
            vec![("s".to_string(), vec!["b".to_string()])]
        );
        assert_eq!(result.decisions["a"].confidence(), 0.9);
        assert_eq!(result.decisions["b"].confidence(), 0.99);
        assert_eq!(result.usage["escalated"], Value::from(1u64));
        assert_eq!(result.usage["calls"], Value::from(1u64));
        assert_eq!(result.usage["fallback"]["calls"], Value::from(1u64));
        assert!(result.usage.get("reason").is_none());
    }

    #[test]
    fn cascade_missing_modality_and_untrained_fall_back_whole_request() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.5)]));
        let backend = cascade(primary, fallback.clone(), 0.6);
        let media = MediaInput {
            images: Some(vec![crate::backend::MediaItem::Text("img".to_string())]),
            ..MediaInput::default()
        };
        let result = backend
            .decide("s", &questions(&["a"]), &media)
            .expect("modality fallback");
        assert_eq!(result.usage["escalated"], Value::from(1u64));
        assert_eq!(
            result.usage["reason"],
            Value::String("modality".to_string())
        );
        assert_eq!(backend.escalation_reason().as_deref(), Some("modality"));

        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
        primary.untrained_error.store(true, Ordering::SeqCst);
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.5)]));
        let backend = cascade(primary, fallback.clone(), 0.6);
        let error = backend
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect_err("untrained without fallback policy propagates");
        assert_eq!(error.code, ErrorCode::UntrainedHeads);

        let mut stub = StubBackend::new("local", &[("a", 0.95)]);
        stub.untrained_error.store(true, Ordering::SeqCst);
        stub.untrained_policy = Some("fallback".to_string());
        let primary = Arc::new(stub);
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.5)]));
        let backend = cascade(primary, fallback.clone(), 0.6);
        assert!(backend.untrained_falls_back());
        let result = backend
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("untrained fallback");
        assert_eq!(result.usage["escalated"], Value::from(1u64));
        assert_eq!(
            result.usage["reason"],
            Value::String("untrained".to_string())
        );
    }

    #[test]
    fn cascade_decide_many_escalates_each_state_and_reports_readiness() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let backend = cascade(primary, fallback.clone(), 0.6);
        let results = backend
            .decide_many(
                &["s1".to_string(), "s2".to_string()],
                &questions(&["a", "b"]),
                &MediaInput::default(),
            )
            .expect("decide_many");
        assert_eq!(results.len(), 2);
        for result in &results {
            assert_eq!(result.usage["escalated"], Value::from(1u64));
            assert_eq!(result.decisions["b"].confidence(), 0.99);
        }
        assert_eq!(fallback.calls().len(), 2);

        let mut primary = StubBackend::new("local", &[("a", 0.9)]);
        primary.ready = true;
        let mut fallback = StubBackend::new("remote", &[("a", 0.9)]);
        fallback.ready = false;
        let backend = cascade(Arc::new(primary), Arc::new(fallback), 0.6);
        let readiness = backend.readiness();
        assert_eq!(readiness["ready"], Value::Bool(true));
        assert_eq!(readiness["degraded"], Value::Bool(true));
        assert_eq!(
            readiness["backend"],
            Value::String("cascade[local->remote]".to_string())
        );
    }
}
