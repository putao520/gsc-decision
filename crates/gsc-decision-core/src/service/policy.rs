//! 请求级策略：拒答模式、服务端上限与预算超限标记。
//!
//! 行为真源：`~/code/tools/decision-cascade/api/server/policy.py`（`Policy`、
//! `PolicyMode`、`validate_policy`）与 `api/server/main.py` 的 `_abstentions`、
//! `_apply_budget_abstentions`、`_validate_cost_budget`。
//!
//! 契约锚：REQ-POLICY-FIELDS-1、REQ-POLICY-ABSTAIN-2。

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::DecisionLimits;
use crate::error::{ErrorCode, GscDecisionError};
use crate::risk::ErrorRiskModel;
use crate::schema::DecisionResult;

/// 拒答原因：`abstain` 模式下 confidence 低于阈值（`main.py::_abstentions`）。
pub const REASON_CONFIDENCE: &str = "confidence";
/// 拒答原因：`risk` 模式下风险模型判定需要升级。
pub const REASON_RISK_BUDGET: &str = "risk_budget";
/// 拒答原因：`conformal` 模式下误差预测超过证书阈值。
pub const REASON_CONFORMAL: &str = "conformal";
/// 拒答原因：实际 `cost_units` / `cost_usd` 超出预算。
pub const REASON_COST_BUDGET: &str = "cost_budget";
/// 拒答原因：实际 `latency_ms` 超出预算。
pub const REASON_LATENCY: &str = "latency";

/// 请求级策略模式（参考实现 `PolicyMode = Literal["off", "abstain", "risk", "conformal"]`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyMode {
    /// 不启用任何拒答检查。
    #[default]
    Off,
    /// confidence 低于 `abstain_confidence` 的问题标记为拒答。
    Abstain,
    /// 用风险模型 `P(error) > budget` 判定拒答/升级。
    Risk,
    /// 用 conformal 证书阈值判定拒答/升级。
    Conformal,
}

impl PolicyMode {
    /// 线缆上的模式字符串（与参考实现 `Policy.mode` 一致）。
    pub const fn as_str(&self) -> &'static str {
        match self {
            PolicyMode::Off => "off",
            PolicyMode::Abstain => "abstain",
            PolicyMode::Risk => "risk",
            PolicyMode::Conformal => "conformal",
        }
    }
}

/// 请求里可选携带的策略；`env` 仍是默认值（REQ-POLICY-FIELDS-1）。
///
/// serde 使用 `deny_unknown_fields` 对齐参考实现 `ConfigDict(extra="forbid")`。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(default)]
    pub mode: PolicyMode,
    #[serde(default)]
    pub risk_budget: Option<f64>,
    #[serde(default)]
    pub max_cost_units: Option<f64>,
    #[serde(default)]
    pub max_cost_usd: Option<f64>,
    #[serde(default)]
    pub latency_ms: Option<f64>,
}

impl Policy {
    /// 只包含非空字段的 JSON 字典，对齐 `policy.model_dump(exclude_none=True)`（审计日志用）。
    pub fn to_dict(&self) -> Value {
        let mut map = Map::new();
        map.insert(
            "mode".to_string(),
            Value::String(self.mode.as_str().to_string()),
        );
        if let Some(value) = self.risk_budget {
            map.insert("risk_budget".to_string(), json_f64(value));
        }
        if let Some(value) = self.max_cost_units {
            map.insert("max_cost_units".to_string(), json_f64(value));
        }
        if let Some(value) = self.max_cost_usd {
            map.insert("max_cost_usd".to_string(), json_f64(value));
        }
        if let Some(value) = self.latency_ms {
            map.insert("latency_ms".to_string(), json_f64(value));
        }
        Value::Object(map)
    }
}

/// 策略求值后的拒答结果：
/// `abstentions` 为 `问题名 -> 原因`（保序），`abstained` 为排序后的问题名列表。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolicyOutcome {
    pub abstained: Vec<String>,
    pub abstentions: IndexMap<String, String>,
}

/// 策略求值所需的只读后端画像（由 `DecisionEngine` 从 `Backend` 钩子构造）。
#[derive(Clone, Copy, Debug)]
pub struct PolicyContext<'a> {
    /// 风险模型（`backend.risk_model()`）。
    pub risk_model: Option<&'a ErrorRiskModel>,
    /// 后端默认风险预算（`backend.risk_budget()`）。
    pub risk_budget: Option<f64>,
    /// 后端策略名（`backend.policy()`；conformal 级联为 `Some("conformal")`）。
    pub backend_policy: Option<&'a str>,
    /// conformal 证书信息（`backend.conformal_info()`；含 `gate` 与 `threshold`）。
    pub conformal_info: Option<&'a Value>,
    /// `DECISION_ABSTAIN_CONFIDENCE`（默认 0.6）。
    pub abstain_confidence: f64,
}

impl<'a> PolicyContext<'a> {
    /// 仅带拒答阈值的上下文（local 后端无风险模型时使用）。
    pub fn with_abstain_confidence(abstain_confidence: f64) -> Self {
        Self {
            risk_model: None,
            risk_budget: None,
            backend_policy: None,
            conformal_info: None,
            abstain_confidence,
        }
    }
}

/// 服务端 clamps：客户端不能绕过预算/价格/延迟上限（REQ-POLICY-FIELDS-1）。
///
/// 负值或非有限数视为非法请求（`REQUEST_INVALID`，422）；超过服务端上限返回
/// `POLICY_LIMIT_EXCEEDED`，消息模板对齐参考实现
/// `"{name} exceeds server limit {limit:g}"`。
pub fn validate_policy(policy: &Policy, limits: &DecisionLimits) -> Result<(), GscDecisionError> {
    let checks: [(&str, Option<f64>, f64); 4] = [
        ("risk_budget", policy.risk_budget, limits.max_risk_budget),
        (
            "max_cost_units",
            policy.max_cost_units,
            limits.max_cost_units,
        ),
        ("max_cost_usd", policy.max_cost_usd, limits.max_cost_usd),
        ("latency_ms", policy.latency_ms, limits.max_latency_ms),
    ];
    for (name, value, limit) in checks {
        let Some(value) = value else {
            continue;
        };
        if !value.is_finite() || value < 0.0 {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("{name} must be a finite number >= 0"),
            ));
        }
        if value > limit {
            return Err(GscDecisionError::new(
                ErrorCode::PolicyLimitExceeded,
                format!("{name} exceeds server limit {}", format_g(limit)),
            ));
        }
    }
    Ok(())
}

/// `max_cost_usd` 能否校验：外部模型没有价格表条目时报 `POLICY_UNSUPPORTED`。
///
/// `billable_model` 为外部计费模型名（本地/无外部调用时为 `None`）；
/// `priced` 表示价格表里存在该模型的价格。
pub fn validate_cost_budget(
    policy: Option<&Policy>,
    billable_model: Option<&str>,
    priced: bool,
) -> Result<(), GscDecisionError> {
    let Some(policy) = policy else {
        return Ok(());
    };
    if policy.max_cost_usd.is_none() {
        return Ok(());
    }
    let Some(model) = billable_model else {
        return Ok(());
    };
    if priced {
        return Ok(());
    }
    Err(GscDecisionError::new(
        ErrorCode::PolicyUnsupported,
        format!(
            "policy.max_cost_usd requires DECISION_PRICE_TABLE with a price \
             for the external model {model:?}"
        ),
    ))
}

/// 按请求策略求值拒答集合，并叠加预算/延迟超限标记（REQ-POLICY-ABSTAIN-2）。
///
/// 语义逐条对齐 `main.py::_abstentions` 与 `_apply_budget_abstentions`：
/// - `off` / 无策略：空结果；
/// - `abstain`：`confidence < abstain_confidence` → `"confidence"`；
/// - `risk`：需要风险模型（否则 `POLICY_UNSUPPORTED` 409）；预算取
///   `min(policy.risk_budget, backend.risk_budget)`，两者皆缺 → 409；
///   `should_escalate(decision, budget)` → `"risk_budget"`；
/// - `conformal`：要求 `backend_policy == "conformal"`、硬门未拒绝且证书有阈值，
///   否则 409；`predict_error > threshold` → `"conformal"`；
/// - 预算标记：`cost_units > max_cost_units` 或 `cost_usd` 缺失/超限 →
///   `"cost_budget"`；`latency_ms > latency_ms` → `"latency"`；已有原因的项保留原原因
///   （Python `dict.setdefault`）。
pub fn apply_policy(
    policy: Option<&Policy>,
    decisions: &IndexMap<String, DecisionResult>,
    usage: &IndexMap<String, Value>,
    ctx: &PolicyContext<'_>,
) -> Result<PolicyOutcome, GscDecisionError> {
    let mut abstentions = abstentions_for(policy, decisions, ctx)?;
    apply_budget_abstentions(
        &mut abstentions,
        usage,
        policy,
        decisions.keys().cloned().collect::<Vec<_>>().iter(),
    );
    let mut abstained: Vec<String> = abstentions.keys().cloned().collect();
    abstained.sort();
    Ok(PolicyOutcome {
        abstained,
        abstentions,
    })
}

/// 仅按 `mode` 求值（不含预算/延迟标记），对齐 `main.py::_abstentions`。
fn abstentions_for(
    policy: Option<&Policy>,
    decisions: &IndexMap<String, DecisionResult>,
    ctx: &PolicyContext<'_>,
) -> Result<IndexMap<String, String>, GscDecisionError> {
    let mut abstentions = IndexMap::new();
    let Some(policy) = policy else {
        return Ok(abstentions);
    };
    match policy.mode {
        PolicyMode::Off => return Ok(abstentions),
        PolicyMode::Abstain => {
            for (name, decision) in decisions {
                if decision.confidence() < ctx.abstain_confidence {
                    abstentions.insert(name.clone(), REASON_CONFIDENCE.to_string());
                }
            }
            return Ok(abstentions);
        }
        PolicyMode::Risk | PolicyMode::Conformal => {}
    }
    let Some(model) = ctx.risk_model else {
        return Err(GscDecisionError::new(
            ErrorCode::PolicyUnsupported,
            format!("policy '{}' requires a risk model", policy.mode.as_str()),
        ));
    };
    if policy.mode == PolicyMode::Risk {
        let candidates: Vec<f64> = [policy.risk_budget, ctx.risk_budget]
            .into_iter()
            .flatten()
            .collect();
        let Some(budget) = candidates.into_iter().reduce(f64::min) else {
            return Err(GscDecisionError::new(
                ErrorCode::PolicyUnsupported,
                "risk mode requires DECISION_CASCADE_RISK_BUDGET",
            ));
        };
        for (name, decision) in decisions {
            if model.should_escalate(decision, budget) {
                abstentions.insert(name.clone(), REASON_RISK_BUDGET.to_string());
            }
        }
        return Ok(abstentions);
    }
    if ctx.backend_policy != Some("conformal") {
        return Err(GscDecisionError::new(
            ErrorCode::PolicyUnsupported,
            "conformal mode requires DECISION_CASCADE_POLICY=conformal",
        ));
    }
    if conformal_gate_rejected(ctx.conformal_info) {
        return Err(GscDecisionError::new(
            ErrorCode::PolicyUnsupported,
            "conformal certificate was rejected by the hard gate",
        ));
    }
    let Some(threshold) = conformal_threshold(ctx.conformal_info) else {
        return Err(GscDecisionError::new(
            ErrorCode::PolicyUnsupported,
            "conformal certificate has no threshold",
        ));
    };
    for (name, decision) in decisions {
        if model.predict_error(decision) > threshold {
            abstentions.insert(name.clone(), REASON_CONFORMAL.to_string());
        }
    }
    Ok(abstentions)
}

/// 把实际成本/延迟超限的问题标记为拒答（Python `_apply_budget_abstentions`）。
///
/// 已存在原因的项保持原原因（`setdefault` 语义）。
pub fn apply_budget_abstentions<'a>(
    abstentions: &mut IndexMap<String, String>,
    usage: &IndexMap<String, Value>,
    policy: Option<&Policy>,
    decision_names: impl Iterator<Item = &'a String>,
) {
    let Some(policy) = policy else {
        return;
    };
    let names: Vec<&String> = decision_names.collect();
    if let Some(max_cost_units) = policy.max_cost_units {
        let cost_units = usage
            .get("cost_units")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if cost_units > max_cost_units {
            for name in &names {
                abstentions
                    .entry((*name).clone())
                    .or_insert_with(|| REASON_COST_BUDGET.to_string());
            }
        }
    }
    if let Some(max_cost_usd) = policy.max_cost_usd {
        let exceeded = match usage.get("cost_usd") {
            None | Some(Value::Null) => true,
            Some(value) => value
                .as_f64()
                .map(|cost| cost > max_cost_usd)
                .unwrap_or(true),
        };
        if exceeded {
            for name in &names {
                abstentions
                    .entry((*name).clone())
                    .or_insert_with(|| REASON_COST_BUDGET.to_string());
            }
        }
    }
    if let Some(max_latency_ms) = policy.latency_ms {
        let latency_ms = usage
            .get("latency_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if latency_ms > max_latency_ms {
            for name in &names {
                abstentions
                    .entry((*name).clone())
                    .or_insert_with(|| REASON_LATENCY.to_string());
            }
        }
    }
}

/// conformal 证书是否被硬门拒绝（`conformal_info.gate == "rejected"`）。
fn conformal_gate_rejected(info: Option<&Value>) -> bool {
    info.and_then(|value| value.get("gate"))
        .and_then(Value::as_str)
        == Some("rejected")
}

/// conformal 证书阈值（`conformal_info.threshold` 为有限数时）。
fn conformal_threshold(info: Option<&Value>) -> Option<f64> {
    info.and_then(|value| value.get("threshold"))
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
}

/// Python `f"{value:g}"` 对常见服务端上限（整数/简单小数）的等价输出。
fn format_g(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

fn json_f64(value: f64) -> Value {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::risk::ErrorRiskModel;
    use crate::schema::{ChoiceResult, NoulResult};
    use serde_json::json;

    fn limits() -> DecisionLimits {
        DecisionLimits::default()
    }

    fn noul(value: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult::new(value).expect("valid noul"))
    }

    fn choice(probs: &[(&str, f64)]) -> DecisionResult {
        let mut map = IndexMap::new();
        for (name, value) in probs {
            map.insert((*name).to_string(), *value);
        }
        let options: Vec<String> = map.keys().cloned().collect();
        DecisionResult::Choice(ChoiceResult::new("a", map, &options).expect("valid choice"))
    }

    fn decisions(pairs: &[(&str, DecisionResult)]) -> IndexMap<String, DecisionResult> {
        pairs
            .iter()
            .map(|(name, result)| ((*name).to_string(), result.clone()))
            .collect()
    }

    fn usage(pairs: &[(&str, Value)]) -> IndexMap<String, Value> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_string(), value.clone()))
            .collect()
    }

    fn risk_model() -> ErrorRiskModel {
        // P(error) ≈ sigmoid(2 * confidence)：0.9 → 0.858；0.99 → 0.881。
        ErrorRiskModel::new(vec![2.0], 0.0, vec!["confidence".into()], None)
    }

    fn ctx<'a>(
        model: Option<&'a ErrorRiskModel>,
        budget: Option<f64>,
        policy: Option<&'a str>,
        info: Option<&'a Value>,
    ) -> PolicyContext<'a> {
        PolicyContext {
            risk_model: model,
            risk_budget: budget,
            backend_policy: policy,
            conformal_info: info,
            abstain_confidence: 0.6,
        }
    }

    #[test]
    fn validate_policy_accepts_defaults_and_none_fields() {
        let policy = Policy::default();
        assert_eq!(policy.mode, PolicyMode::Off);
        validate_policy(&policy, &limits()).expect("default policy valid");
        let partial = Policy {
            mode: PolicyMode::Abstain,
            risk_budget: None,
            max_cost_units: Some(0.5),
            max_cost_usd: Some(0.5),
            latency_ms: Some(100.0),
        };
        validate_policy(&partial, &limits()).expect("within limits");
    }

    #[test]
    fn validate_policy_rejects_negative_and_non_finite() {
        let negative = Policy {
            latency_ms: Some(-1.0),
            ..Policy::default()
        };
        let err = validate_policy(&negative, &limits()).expect_err("negative rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let nan = Policy {
            risk_budget: Some(f64::NAN),
            ..Policy::default()
        };
        assert_eq!(
            validate_policy(&nan, &limits()).expect_err("nan").code,
            ErrorCode::RequestInvalid
        );
        let inf = Policy {
            max_cost_usd: Some(f64::INFINITY),
            ..Policy::default()
        };
        assert_eq!(
            validate_policy(&inf, &limits()).expect_err("inf").code,
            ErrorCode::RequestInvalid
        );
    }

    #[test]
    fn validate_policy_rejects_over_server_limits() {
        let policy = Policy {
            risk_budget: Some(2.0),
            ..Policy::default()
        };
        let err = validate_policy(&policy, &limits()).expect_err("over limit");
        assert_eq!(err.code, ErrorCode::PolicyLimitExceeded);
        assert_eq!(err.message, "risk_budget exceeds server limit 1");
        let latency = Policy {
            latency_ms: Some(5001.0),
            ..Policy::default()
        };
        let err = validate_policy(&latency, &limits()).expect_err("over latency");
        assert_eq!(err.message, "latency_ms exceeds server limit 5000");
    }

    #[test]
    fn policy_json_denies_unknown_fields_and_round_trips() {
        let parsed: Policy = serde_json::from_value(json!({
            "mode": "risk",
            "risk_budget": 0.25,
            "max_cost_usd": 0.5
        }))
        .expect("valid policy json");
        assert_eq!(parsed.mode, PolicyMode::Risk);
        assert_eq!(parsed.risk_budget, Some(0.25));
        assert_eq!(parsed.latency_ms, None);
        let err = serde_json::from_value::<Policy>(json!({"mode": "off", "extra": 1}))
            .expect_err("extra field rejected");
        assert!(err.to_string().contains("unknown field"));
        let dumped = parsed.to_dict();
        assert_eq!(dumped.get("mode"), Some(&Value::String("risk".into())));
        assert!(dumped.get("latency_ms").is_none());
    }

    #[test]
    fn off_policy_returns_no_abstentions() {
        let dec = decisions(&[("q", noul(0.1))]);
        let outcome = apply_policy(
            Some(&Policy::default()),
            &dec,
            &usage(&[]),
            &ctx(None, None, None, None),
        )
        .expect("off ok");
        assert!(outcome.abstained.is_empty());
        assert!(outcome.abstentions.is_empty());
    }

    #[test]
    fn abstain_mode_marks_low_confidence_sorted() {
        let dec = decisions(&[("zeta", noul(0.25)), ("alpha", noul(0.95))]);
        let policy = Policy {
            mode: PolicyMode::Abstain,
            ..Policy::default()
        };
        let outcome = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(None, None, None, None),
        )
        .expect("abstain ok");
        assert_eq!(outcome.abstained, vec!["zeta".to_string()]);
        assert_eq!(
            outcome.abstentions.get("zeta").map(String::as_str),
            Some(REASON_CONFIDENCE)
        );
        assert!(!outcome.abstentions.contains_key("alpha"));
    }

    #[test]
    fn risk_mode_requires_model_and_budget() {
        let dec = decisions(&[("q", noul(0.1))]);
        let policy = Policy {
            mode: PolicyMode::Risk,
            risk_budget: Some(0.5),
            ..Policy::default()
        };
        let err = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(None, Some(0.5), None, None),
        )
        .expect_err("no risk model");
        assert_eq!(err.code, ErrorCode::PolicyUnsupported);

        let model = risk_model();
        let unbudgeted = Policy {
            mode: PolicyMode::Risk,
            risk_budget: None,
            ..Policy::default()
        };
        let err = apply_policy(
            Some(&unbudgeted),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), None, None, None),
        )
        .expect_err("no risk budget");
        assert_eq!(err.code, ErrorCode::PolicyUnsupported);
        assert!(err.message.contains("DECISION_CASCADE_RISK_BUDGET"));
    }

    #[test]
    fn risk_mode_uses_min_budget_and_marks_risk_budget() {
        let model = risk_model();
        let dec = decisions(&[("q", noul(0.1))]);
        // noul(0.1): confidence=0.9, features confidence=0.9 → logit=1.8 → p≈0.858.
        let policy = Policy {
            mode: PolicyMode::Risk,
            risk_budget: Some(0.5),
            ..Policy::default()
        };
        let outcome = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), Some(0.9), None, None),
        )
        .expect("risk ok");
        assert_eq!(
            outcome.abstentions.get("q").map(String::as_str),
            Some(REASON_RISK_BUDGET)
        );
        // policy 预算 0.5 比后端 0.9 更严格：即使后端预算下不升级也会被标记。
        assert_eq!(outcome.abstained, vec!["q".to_string()]);
    }

    #[test]
    fn conformal_mode_checks_backend_policy_gate_and_threshold() {
        let model = risk_model();
        let dec = decisions(&[("q", noul(0.1))]);
        let policy = Policy {
            mode: PolicyMode::Conformal,
            ..Policy::default()
        };
        let err = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), None, Some("risk"), None),
        )
        .expect_err("backend not conformal");
        assert_eq!(err.code, ErrorCode::PolicyUnsupported);

        let rejected = json!({"gate": "rejected", "threshold": 0.2});
        let err = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), None, Some("conformal"), Some(&rejected)),
        )
        .expect_err("gate rejected");
        assert!(err.message.contains("hard gate"));

        let no_threshold = json!({"gate": "ok"});
        let err = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), None, Some("conformal"), Some(&no_threshold)),
        )
        .expect_err("missing threshold");
        assert!(err.message.contains("no threshold"));

        let ok = json!({"gate": "ok", "threshold": 0.2});
        let outcome = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), None, Some("conformal"), Some(&ok)),
        )
        .expect("conformal abstain");
        assert_eq!(
            outcome.abstentions.get("q").map(String::as_str),
            Some(REASON_CONFORMAL)
        );
    }

    #[test]
    fn risk_mode_uses_backend_budget_when_policy_omits_it() {
        let model = risk_model();
        let dec = decisions(&[
            ("q", noul(0.1)),
            ("high", choice(&[("a", 0.99), ("b", 0.01)])),
        ]);
        let policy = Policy {
            mode: PolicyMode::Risk,
            ..Policy::default()
        };
        // backend risk_budget = 0.99：noul(0.1) 的 p≈0.858 不升级。
        let outcome = apply_policy(
            Some(&policy),
            &dec,
            &usage(&[]),
            &ctx(Some(&model), Some(0.99), None, None),
        )
        .expect("risk ok");
        assert!(outcome.abstained.is_empty());
    }

    #[test]
    fn budget_abstentions_cover_cost_latency_and_keep_prior_reason() {
        let dec = decisions(&[("q", noul(0.95)), ("r", noul(0.95))]);
        let policy = Policy {
            mode: PolicyMode::Off,
            max_cost_units: Some(0.1),
            max_cost_usd: Some(0.01),
            latency_ms: Some(10.0),
            ..Policy::default()
        };
        let usage_map = usage(&[
            ("cost_units", json!(0.2)),
            ("cost_usd", Value::Null),
            ("latency_ms", json!(25.0)),
        ]);
        let outcome = apply_policy(
            Some(&policy),
            &dec,
            &usage_map,
            &ctx(None, None, None, None),
        )
        .expect("budget ok");
        assert_eq!(outcome.abstained, vec!["q".to_string(), "r".to_string()]);
        assert!(outcome
            .abstentions
            .values()
            .all(|reason| reason == REASON_COST_BUDGET));

        // 之前已有 confidence 原因时保留原原因，latency 不再覆盖。
        let mut existing = IndexMap::new();
        existing.insert("q".to_string(), REASON_CONFIDENCE.to_string());
        let latency_only = Policy {
            mode: PolicyMode::Off,
            max_cost_units: None,
            max_cost_usd: None,
            latency_ms: Some(1.0),
            ..Policy::default()
        };
        let latency_usage = usage(&[("latency_ms", json!(5.0))]);
        let names = ["q".to_string(), "r".to_string()];
        apply_budget_abstentions(
            &mut existing,
            &latency_usage,
            Some(&latency_only),
            names.iter(),
        );
        assert_eq!(
            existing.get("q").map(String::as_str),
            Some(REASON_CONFIDENCE)
        );
        assert_eq!(existing.get("r").map(String::as_str), Some(REASON_LATENCY));
    }

    #[test]
    fn validate_cost_budget_requires_price_for_external_model() {
        let policy = Policy {
            mode: PolicyMode::Off,
            max_cost_usd: Some(0.5),
            ..Policy::default()
        };
        validate_cost_budget(None, Some("remote"), false).expect("no policy");
        validate_cost_budget(Some(&policy), None, false).expect("local model");
        validate_cost_budget(Some(&policy), Some("remote"), true).expect("priced");
        let err =
            validate_cost_budget(Some(&policy), Some("remote"), false).expect_err("missing price");
        assert_eq!(err.code, ErrorCode::PolicyUnsupported);
        assert!(err.message.contains("DECISION_PRICE_TABLE"));
    }
}
