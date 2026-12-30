//! Conformal 级联：阈值来自 `conformal.json` 证书（带覆盖率保证），并遵守
//! hard gate 结论。不接收反馈（证书是校准集的属性，不是示例流）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/conformal.py`（v1.16.4）。
//! 契约锚：REQ-CONF-CASCADE-2、REQ-CASCADE-USAGE-4、REQ-CASCADE-POLICY-2。

use std::path::PathBuf;
use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::conformal::validate_certificate;
use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::risk::ErrorRiskModel;
use crate::schema::DecisionResult;

use super::risk_cascade::{RiskAwareCascadeBackend, RiskAwareConfig};
use super::{cascade::DEFAULT_THRESHOLD, Backend, BackendResult, Capabilities, MediaInput};

/// 证书字段读取辅助。
fn certificate_number(certificate: &Value, field: &str) -> Result<f64, GscDecisionError> {
    certificate
        .get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("conformal certificate '{field}' must be a number"),
            )
        })
}

/// conformal 级联后端。
///
/// 非 gate 情况下升级判定使用证书阈值（而非 `risk_budget`）：
/// `predict_error(decision) > certificate_threshold`。`policy()` 返回
/// `Some("conformal")`，`usage.reason` 为 `"conformal"`（gate 被拒时为
/// `"conformal_gate"`，此时回退置信度阈值 `fallback_threshold`）。
pub struct ConformalCascadeBackend {
    pub certificate: Value,
    pub certificate_threshold: f64,
    inner: RiskAwareCascadeBackend,
    name: String,
}

impl ConformalCascadeBackend {
    /// 构造 conformal 级联：先校验证书，再以
    /// `risk_budget = max(threshold, 0.0)`、`gate = certificate.gate 或 {accepted:true,worse:[]}`、
    /// `gate_delta = 0.0`、`few_shot_n = None` 初始化 risk 级联。
    pub fn new(
        primary: Arc<dyn Backend>,
        fallback: Arc<dyn Backend>,
        risk_model: Arc<ErrorRiskModel>,
        certificate: &Value,
        fallback_threshold: f64,
    ) -> Result<Self, GscDecisionError> {
        validate_certificate(certificate)
            .map_err(|error| GscDecisionError::new(ErrorCode::RequestInvalid, error.to_string()))?;
        let threshold = certificate_number(certificate, "threshold")?;
        let name = format!("conformal-cascade[{}->{}]", primary.name(), fallback.name());
        let gate = match certificate.get("gate") {
            Some(value) if crate::backend::python_truthy(value) => value.clone(),
            _ => serde_json::json!({"accepted": true, "worse": []}),
        };
        let mut cfg = RiskAwareConfig::new(fallback_threshold);
        cfg.gate = Some(gate);
        cfg.gate_delta = 0.0;
        cfg.few_shot_n = None;
        let mut inner =
            RiskAwareCascadeBackend::new(primary, fallback, risk_model, threshold.max(0.0), cfg)?;
        inner.set_escalation_threshold(Some(threshold));
        inner.set_reason_words("conformal_gate", "conformal");
        Ok(Self {
            certificate: certificate.clone(),
            certificate_threshold: threshold,
            inner,
            name,
        })
    }

    /// 底层 risk 级联引用。
    pub fn inner(&self) -> &RiskAwareCascadeBackend {
        &self.inner
    }

    /// 证书阈值（用于 `policy=conformal` 判定与信息快照）。
    pub fn threshold(&self) -> f64 {
        self.certificate_threshold
    }

    /// hard gate 是否拒绝。
    pub fn gate_rejected(&self) -> bool {
        self.inner.gate_rejected
    }

    /// hard gate 拒绝原因列表（`certificate.gate.worse` 或 `excess` 推导）。
    pub fn gate_worse(&self) -> &[String] {
        &self.inner.gate_worse
    }

    /// 按证书阈值判定升级（gate 被拒时回退置信度阈值）。
    pub fn escalate(&self, question: &str, decision: &DecisionResult) -> bool {
        if self.inner.gate_rejected {
            return decision.confidence() < self.inner.fallback_threshold;
        }
        let model = self.inner.model_for(question);
        model.predict_error(decision) > self.certificate_threshold
    }

    /// `info` 的 conformal 字段（键为 1.x 契约，只增不改）。
    ///
    /// 字段：`policy`、`conformal_alpha`、`conformal_delta`、
    /// `conformal_threshold`、`conformal_coverage`、`conformal_risk`、
    /// `conformal_upper_bound`、`conformal_calibration_n`、`conformal_gate`
    /// （`"rejected"` / `"ok"`）、`conformal_gate_worse`，证书携带
    /// `gate.test` 对象时附加 `conformal_test`。
    pub fn info_value(&self) -> Value {
        let certificate = &self.certificate;
        let mut info = Map::new();
        info.insert("policy".to_string(), Value::String("conformal".to_string()));
        info.insert(
            "conformal_alpha".to_string(),
            Value::from(certificate_number(certificate, "alpha").unwrap_or(0.0)),
        );
        info.insert(
            "conformal_delta".to_string(),
            Value::from(certificate_number(certificate, "delta").unwrap_or(0.0)),
        );
        info.insert(
            "conformal_threshold".to_string(),
            Value::from(self.certificate_threshold),
        );
        info.insert(
            "conformal_coverage".to_string(),
            Value::from(certificate_number(certificate, "coverage").unwrap_or(0.0)),
        );
        info.insert(
            "conformal_risk".to_string(),
            certificate
                .get("empirical_risk")
                .cloned()
                .unwrap_or(Value::Null),
        );
        info.insert(
            "conformal_upper_bound".to_string(),
            Value::from(certificate_number(certificate, "upper_bound").unwrap_or(0.0)),
        );
        info.insert(
            "conformal_calibration_n".to_string(),
            certificate
                .get("n")
                .and_then(Value::as_u64)
                .map(Value::from)
                .unwrap_or(Value::Null),
        );
        info.insert(
            "conformal_gate".to_string(),
            Value::String(
                if self.inner.gate_rejected {
                    "rejected"
                } else {
                    "ok"
                }
                .to_string(),
            ),
        );
        info.insert(
            "conformal_gate_worse".to_string(),
            Value::Array(
                self.inner
                    .gate_worse
                    .iter()
                    .cloned()
                    .map(Value::String)
                    .collect(),
            ),
        );
        if let Some(gate) = certificate.get("gate").and_then(Value::as_object) {
            if let Some(test) = gate.get("test").and_then(Value::as_object) {
                info.insert("conformal_test".to_string(), Value::Object(test.clone()));
            }
        }
        Value::Object(info)
    }
}

impl Backend for ConformalCascadeBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        let mut caps = self.inner.capabilities();
        // 证书是校准集属性：conformal 级联不接受反馈。
        caps.accepts_feedback = false;
        caps
    }

    fn readiness(&self) -> Value {
        self.inner.readiness()
    }

    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        self.inner.decide(state, questions, media)
    }

    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        self.inner.decide_many(states, questions, media)
    }

    fn risk_model(&self) -> Option<Arc<ErrorRiskModel>> {
        self.inner.risk_model()
    }

    fn risk_budget(&self) -> Option<f64> {
        // conformal 策略的信息快照 不应出现 risk_budget 字段（证书阈值替代）。
        None
    }

    fn policy(&self) -> Option<&str> {
        Some("conformal")
    }

    fn conformal_info(&self) -> Option<Value> {
        Some(self.info_value())
    }

    fn escalation_reason(&self) -> Option<String> {
        Some(self.inner.reason_word().to_string())
    }

    fn gate_rejected(&self) -> bool {
        self.inner.gate_rejected
    }

    fn gate_delta(&self) -> f64 {
        0.0
    }

    fn certificate_threshold(&self) -> Option<f64> {
        Some(self.certificate_threshold)
    }

    fn few_shot_n(&self) -> Option<usize> {
        None
    }

    fn add_examples(
        &self,
        _question: &str,
        _decisions: &[DecisionResult],
        _correct: &[bool],
    ) -> Result<Option<Arc<ErrorRiskModel>>, GscDecisionError> {
        Ok(None)
    }

    fn untrained_policy(&self) -> Option<&str> {
        self.inner.primary.untrained_policy()
    }

    fn close(&self) {
        self.inner.close();
    }
}

/// 使用给定证书与 `fallback_threshold = DEFAULT_THRESHOLD` 构造 conformal 级联。
pub fn new_conformal_cascade(
    primary: Arc<dyn Backend>,
    fallback: Arc<dyn Backend>,
    risk_model: Arc<ErrorRiskModel>,
    certificate: &Value,
    fallback_threshold: Option<f64>,
) -> Result<ConformalCascadeBackend, GscDecisionError> {
    ConformalCascadeBackend::new(
        primary,
        fallback,
        risk_model,
        certificate,
        fallback_threshold.unwrap_or(DEFAULT_THRESHOLD),
    )
}

/// 证书路径辅助：从 `Option<PathBuf>` 读取并无误地拒绝缺失（由配置层调用）。
pub fn require_certificate_path(path: Option<PathBuf>) -> Result<PathBuf, GscDecisionError> {
    path.ok_or_else(|| {
        GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_CASCADE_POLICY=conformal requires a certificate path",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::TEXT;
    use crate::schema::NoulResult;
    use parking_lot::Mutex;
    use std::collections::{BTreeSet, HashMap};

    const METHOD: &str = "split_conformal_fixed_sequence_clopper_pearson";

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

    struct StubBackend {
        name: String,
        confidence: HashMap<String, f64>,
        calls: Mutex<Vec<(String, Vec<String>)>>,
    }

    impl StubBackend {
        fn new(name: &str, confidence: &[(&str, f64)]) -> Self {
            Self {
                name: name.to_string(),
                confidence: confidence
                    .iter()
                    .map(|(key, value)| ((*key).to_string(), *value))
                    .collect(),
                calls: Mutex::new(Vec::new()),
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
            let mut modalities = BTreeSet::new();
            modalities.insert(TEXT.to_string());
            Capabilities {
                modalities,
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

    fn risk_model() -> Arc<ErrorRiskModel> {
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

    fn certificate(overrides: Value) -> Value {
        let mut base = serde_json::json!({
            "schema_version": "1",
            "method": METHOD,
            "score": "p_error",
            "alpha": 0.05,
            "delta": 0.05,
            "n": 200,
            "min_coverage": 0.5,
            "threshold": 0.5,
            "accepted": 150,
            "coverage": 0.75,
            "empirical_risk": 0.02,
            "upper_bound": 0.04,
            "gate": {
                "accepted": true,
                "baseline": "confidence",
                "tol": 0.01,
                "worse": [],
                "test": {"n": 100, "coverage": 0.7, "risk": 0.03, "accuracy": 0.97, "baseline_risk": 0.05}
            }
        });
        if let (Some(target), Some(source)) = (base.as_object_mut(), overrides.as_object()) {
            for (key, value) in source {
                target.insert(key.clone(), value.clone());
            }
        }
        base
    }

    #[test]
    fn conformal_info_surface_and_policy() {
        let cascade = ConformalCascadeBackend::new(
            Arc::new(StubBackend::new("local", &[("a", 0.9)])),
            Arc::new(StubBackend::new("remote", &[("a", 0.9)])),
            risk_model(),
            &certificate(serde_json::json!({})),
            0.6,
        )
        .expect("cascade");
        assert_eq!(cascade.policy(), Some("conformal"));
        assert_eq!(cascade.name(), "conformal-cascade[local->remote]");
        let info = cascade.conformal_info().expect("info");
        assert_eq!(info["policy"], "conformal");
        assert_eq!(info["conformal_alpha"], serde_json::json!(0.05));
        assert_eq!(info["conformal_delta"], serde_json::json!(0.05));
        assert_eq!(info["conformal_threshold"], serde_json::json!(0.5));
        assert_eq!(info["conformal_coverage"], serde_json::json!(0.75));
        assert_eq!(info["conformal_risk"], serde_json::json!(0.02));
        assert_eq!(info["conformal_upper_bound"], serde_json::json!(0.04));
        assert_eq!(info["conformal_calibration_n"], serde_json::json!(200));
        assert_eq!(info["conformal_gate"], "ok");
        assert_eq!(info["conformal_gate_worse"], serde_json::json!([]));
        assert_eq!(info["conformal_test"]["risk"], serde_json::json!(0.03));
    }

    #[test]
    fn rejects_invalid_certificate() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.9)]));
        let legacy = certificate(serde_json::json!({
            "method": "split_conformal_clopper_pearson"
        }));
        let error = ConformalCascadeBackend::new(
            primary.clone(),
            fallback.clone(),
            risk_model(),
            &legacy,
            0.6,
        )
        .err()
        .expect("legacy method rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(ConformalCascadeBackend::new(
            primary,
            fallback,
            risk_model(),
            &serde_json::json!({"schema_version": "2"}),
            0.6,
        )
        .is_err());
    }

    #[test]
    fn escalation_uses_certificate_threshold_and_reason() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let cascade = ConformalCascadeBackend::new(
            primary,
            fallback.clone(),
            risk_model(),
            &certificate(serde_json::json!({})),
            0.6,
        )
        .expect("cascade");
        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(result.usage["reason"], serde_json::json!("conformal"));
        assert_eq!(result.usage["escalated"], serde_json::json!(1u64));
        assert_eq!(result.decisions["b"].confidence(), 0.99);
        assert_eq!(
            fallback.calls(),
            vec![("s".to_string(), vec!["b".to_string()])]
        );
        assert_eq!(cascade.escalation_reason().as_deref(), Some("conformal"));
    }

    #[test]
    fn rejected_gate_uses_confidence_threshold_and_conformal_gate_reason() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let cert = certificate(serde_json::json!({
            "gate": {"accepted": false, "worse": ["selective risk выше alpha"], "test": {}}
        }));
        let cascade = ConformalCascadeBackend::new(primary, fallback, risk_model(), &cert, 0.6)
            .expect("cascade");
        assert!(cascade.gate_rejected());
        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(result.usage["reason"], serde_json::json!("conformal_gate"));
        let info = cascade.conformal_info().expect("info");
        assert_eq!(info["conformal_gate"], "rejected");
        assert_eq!(
            info["conformal_gate_worse"],
            serde_json::json!(["selective risk выше alpha"])
        );
        assert_eq!(
            cascade.escalation_reason().as_deref(),
            Some("conformal_gate")
        );
    }

    #[test]
    fn conformal_does_not_accept_feedback_or_expose_risk_budget_info() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.9)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.9)]));
        let cascade = ConformalCascadeBackend::new(
            primary,
            fallback,
            risk_model(),
            &certificate(serde_json::json!({})),
            0.6,
        )
        .expect("cascade");
        assert!(!cascade.capabilities().accepts_feedback);
        assert!(cascade
            .add_examples("q", &[noul(0.9)], &[true])
            .expect("noop")
            .is_none());
        assert!(cascade.few_shot_questions().is_empty());
        assert!(cascade.few_shot_n().is_none());
        assert_eq!(cascade.certificate_threshold(), Some(0.5));
        assert!(cascade.risk_model().is_some());
    }

    #[test]
    fn decide_many_marks_reason_only_when_escalated() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95), ("b", 0.55)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let cascade = ConformalCascadeBackend::new(
            primary,
            fallback,
            risk_model(),
            &certificate(serde_json::json!({})),
            0.6,
        )
        .expect("cascade");
        let qs = questions(&["a", "b"]);
        let results = cascade
            .decide_many(
                &["s1".to_string(), "s2".to_string()],
                &qs,
                &MediaInput::default(),
            )
            .expect("decide_many");
        assert_eq!(results.len(), 2);
        for result in &results {
            assert_eq!(result.usage["escalated"], serde_json::json!(1u64));
            assert_eq!(result.usage["reason"], serde_json::json!("conformal"));
        }
        let all_confident = questions(&["a"]);
        let confident = cascade
            .decide("s", &all_confident, &MediaInput::default())
            .expect("decide");
        assert_eq!(confident.usage["escalated"], serde_json::json!(0u64));
        assert!(confident.usage.get("reason").is_none());
    }
}
