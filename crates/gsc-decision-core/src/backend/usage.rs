//! `usage` 的清洗、路由分类、成本计算与批合并（REQ-CASCADE-USAGE-4）。
//!
//! 行为真源：`~/code/tools/decision-cascade/api/server/usage.py` 与
//! `api/server/main.py` 的 `_decorate_usage` / `_cost_usd` / `_provider_calls` /
//! `_batch_trained` / `merge` 段（v1.16.4）。
//!
//! 外部 SystemOne 的 `usage` 是不可信输入：`cost_usd` / `route` / `latency_ms`
//! 等服务器字段必须由本层重算，不能回显；`abstained` / `abstentions` 也由
//! 同步层计算。清洗递归到 `usage.fallback`。

use serde_json::{Map, Number, Value};

use crate::backend::pricing::PriceTable;
use crate::error::{ErrorCode, GscDecisionError};

/// 服务器计算的 usage 字段（参考实现 `SERVER_USAGE_FIELDS`）。
pub const SERVER_USAGE_FIELDS: [&str; 5] = [
    "abstained",
    "abstentions",
    "cost_usd",
    "latency_ms",
    "route",
];

/// 产生该 usage 的后端类别：决定路由默认值与外部调用次数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageBackendKind {
    /// 本地头（`LocalHeadsBackend`）或其它非级联/非 HTTP 后端。
    Local,
    /// 直接外部 SystemOne 后端（`HttpSystemOneBackend`）。
    Http,
    /// 阈值/risk/conformal/benefit 级联（`CascadeBackend` 家族）。
    Cascade,
}

fn round_to(value: f64, digits: usize) -> f64 {
    // CPython `round(x, n)` 按 binary64 精确十进制值做 ties-to-even；Rust
    // `format!("{:.n}")` 使用同一舍入规则（见 benefit.rs 的 `round_six` 说明）。
    // 非有限值 CPython `round` 原样返回，这里保持一致。
    if !value.is_finite() {
        return value;
    }
    format!("{:.*}", digits, value)
        .parse::<f64>()
        .expect("fixed-precision decimal literal of a finite f64 always parses")
}

fn finite_number(value: f64) -> Result<Value, GscDecisionError> {
    Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| GscDecisionError::new(ErrorCode::Internal, "non-finite usage value"))
}

/// 递归移除服务器字段：顶层与 `fallback` 字典内部（REQ-CASCADE-USAGE-4-AC01）。
pub fn strip_server_usage(usage: Option<&Map<String, Value>>) -> Option<Map<String, Value>> {
    let usage = usage?;
    let mut result = Map::new();
    for (key, value) in usage {
        if SERVER_USAGE_FIELDS.contains(&key.as_str()) {
            continue;
        }
        let kept = if key == "fallback" {
            match value.as_object() {
                Some(fallback) => match strip_server_usage(Some(fallback)) {
                    Some(stripped) => Value::Object(stripped),
                    None => value.clone(),
                },
                None => value.clone(),
            }
        } else {
            value.clone()
        };
        result.insert(key.clone(), kept);
    }
    Some(result)
}

fn non_negative_int(value: Option<&Value>) -> Option<u64> {
    match value {
        Some(Value::Number(number)) => number.as_u64(),
        _ => None,
    }
}

fn escalated_from_usage(usage: &Map<String, Value>) -> u64 {
    non_negative_int(usage.get("escalated")).unwrap_or(0)
}

/// 路由分类（REQ-CASCADE-USAGE-4-AC02）。
///
/// 级联按 `escalated` 与决策数比较（0 → local，≥ decisions → fallback，否则
/// mixed）；HTTP 后端恒为 fallback；其余为 local。local 且后端标记
/// `route == "option_scoring"` 时优先取 option_scoring，否则 `transferred > 0`
/// 取 transferred。
pub fn classify_route(
    backend_kind: UsageBackendKind,
    escalated: u64,
    decisions: usize,
    backend_route: Option<&str>,
    transferred: i64,
) -> &'static str {
    let route = match backend_kind {
        UsageBackendKind::Cascade => {
            if escalated == 0 {
                "local"
            } else if escalated >= decisions as u64 {
                "fallback"
            } else {
                "mixed"
            }
        }
        UsageBackendKind::Http => "fallback",
        UsageBackendKind::Local => "local",
    };
    if route == "local" && backend_route == Some("option_scoring") {
        "option_scoring"
    } else if route == "local" && transferred > 0 {
        "transferred"
    } else {
        route
    }
}

/// 外部调用次数（参考实现 `_provider_calls`）：
/// HTTP 后端每次结果 1 次调用；级联在 `escalated > 0` 时 1 次；其余 0 次。
pub fn provider_calls(backend_kind: UsageBackendKind, usage: &Map<String, Value>) -> u64 {
    match backend_kind {
        UsageBackendKind::Http => 1,
        UsageBackendKind::Cascade => {
            if escalated_from_usage(usage) > 0 {
                1
            } else {
                0
            }
        }
        UsageBackendKind::Local => 0,
    }
}

/// `cost_units`（REQ-CASCADE-USAGE-4-AC03）：
/// `price_per_call_usd` 存在且 `calls > 0` → `round(price * calls, 8)`；
/// 否则 `round(escalation_cost * escalated, 6)`。
pub fn compute_cost(
    price_per_call_usd: Option<f64>,
    calls: u64,
    escalation_cost: f64,
    escalated: u64,
) -> f64 {
    match price_per_call_usd {
        Some(price) if calls > 0 => round_to(price * calls as f64, 8),
        _ => round_to(escalation_cost * escalated as f64, 6),
    }
}

/// `cost_usd`（参考实现 `_cost_usd`）：未知返回 `None`（响应缺省该键）。
///
/// `calls <= 0` 时 local/transferred/option_scoring 路由为零成本，其余未知；
/// 有调用时按价格表单价 × 调用数（round 8 位），无表/无价格/无模型为 `None`。
pub fn compute_cost_usd(
    price_table: Option<&PriceTable>,
    model: Option<&str>,
    route: &str,
    calls: u64,
) -> Option<f64> {
    if calls == 0 {
        return if matches!(route, "local" | "transferred" | "option_scoring") {
            Some(0.0)
        } else {
            None
        };
    }
    let table = price_table?;
    let model = model?;
    let price = table.price(model)?;
    Some(round_to(price * calls as f64, 8))
}

/// 批处理 `trained` 三态合并（参考实现 `_batch_trained`）：
/// 任一处为 `false` → `false`；非空且全部为 `true` → `true`；否则 `null`。
pub fn batch_trained(usages: &[&Map<String, Value>]) -> Value {
    let values: Vec<Option<bool>> = usages
        .iter()
        .map(|usage| usage.get("trained").and_then(Value::as_bool))
        .collect();
    if values.contains(&Some(false)) {
        return Value::Bool(false);
    }
    if !values.is_empty() && values.iter().all(|value| *value == Some(true)) {
        return Value::Bool(true);
    }
    Value::Null
}

/// 批处理合并 usage（REQ-CASCADE-USAGE-4-AC05）。
///
/// `trained` 三态合并；`escalated` 对合法非负整数求和；`fallback` 取首个
/// 字典（无则 `null`）；`transferred` 求和（0 省略）；`route` 取首个
/// `"option_scoring"`（无则 `null`，随后由 [`decorate_usage`] 清洗重算）。
pub fn merge_batch_usage(usages: &[&Map<String, Value>]) -> Map<String, Value> {
    let mut merged = Map::new();
    merged.insert("trained".to_string(), batch_trained(usages));
    let escalated: u64 = usages
        .iter()
        .filter_map(|usage| non_negative_int(usage.get("escalated")))
        .sum();
    merged.insert(
        "escalated".to_string(),
        Value::Number(Number::from(escalated)),
    );
    let fallback = usages
        .iter()
        .find_map(|usage| usage.get("fallback").filter(|value| value.is_object()))
        .cloned()
        .unwrap_or(Value::Null);
    merged.insert("fallback".to_string(), fallback);
    let transferred: u64 = usages
        .iter()
        .filter_map(|usage| non_negative_int(usage.get("transferred")))
        .sum();
    if transferred > 0 {
        merged.insert(
            "transferred".to_string(),
            Value::Number(Number::from(transferred)),
        );
    }
    let option_scoring = usages
        .iter()
        .any(|usage| usage.get("route").and_then(Value::as_str) == Some("option_scoring"));
    merged.insert(
        "route".to_string(),
        if option_scoring {
            Value::String("option_scoring".to_string())
        } else {
            Value::Null
        },
    );
    merged
}

/// `decorate_usage` 的输入：后端类别、决策数与计时、价格来源。
#[derive(Clone, Debug)]
pub struct UsageDecoration<'a> {
    /// 产生该 usage 的后端类别。
    pub backend_kind: UsageBackendKind,
    /// 本次结果的决策数（用于级联 local/mixed/fallback 判定）。
    pub decisions: usize,
    /// 本次调用耗时（毫秒，整批计时）。
    pub elapsed_ms: f64,
    /// 已知外部调用数（批处理求和时传入）；`None` 按后端类别推断。
    pub provider_calls: Option<u64>,
    /// benefit 级联的按调用单价（`price_per_call_usd`）。
    pub price_per_call_usd: Option<f64>,
    /// 级联的 `escalation_cost`（未定价时 cost_units 的单价）。
    pub escalation_cost: f64,
    /// 价格表（决定是否输出 `cost_usd`）。
    pub price_table: Option<&'a PriceTable>,
    /// 计费的外部模型名（HTTP 后端为自身 name，级联为 fallback 链）。
    pub billable_model: Option<&'a str>,
}

/// 装饰后端 usage：清洗服务器字段后重算 route/cost_units/cost_usd/latency_ms
/// （REQ-CASCADE-USAGE-4-AC01/AC02/AC03）。
///
/// 非有限数值属于内部错误（配置应已在启动期 fail-closed）。
pub fn decorate_usage(
    raw: Option<&Map<String, Value>>,
    decoration: &UsageDecoration<'_>,
) -> Result<Map<String, Value>, GscDecisionError> {
    let empty = Map::new();
    let raw_map = raw.unwrap_or(&empty);
    // 后端的 option_scoring 标记在清洗前读取：`route` 是服务器字段。
    let backend_route = raw_map.get("route").and_then(Value::as_str);
    let mut result = strip_server_usage(Some(raw_map)).unwrap_or_default();
    let escalated = escalated_from_usage(&result);
    let transferred = result
        .get("transferred")
        .and_then(Value::as_i64)
        .filter(|value| *value > 0)
        .unwrap_or(0);
    let route = classify_route(
        decoration.backend_kind,
        escalated,
        decoration.decisions,
        backend_route,
        transferred,
    );
    let calls = decoration
        .provider_calls
        .unwrap_or_else(|| provider_calls(decoration.backend_kind, &result));
    result.insert("route".to_string(), Value::String(route.to_string()));
    result.insert(
        "cost_units".to_string(),
        finite_number(compute_cost(
            decoration.price_per_call_usd,
            calls,
            decoration.escalation_cost,
            escalated,
        ))?,
    );
    if let Some(cost_usd) = compute_cost_usd(
        decoration.price_table,
        decoration.billable_model,
        route,
        calls,
    ) {
        result.insert("cost_usd".to_string(), finite_number(cost_usd)?);
    }
    result.insert(
        "latency_ms".to_string(),
        finite_number(round_to(decoration.elapsed_ms, 3))?,
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;
    use serde_json::json;

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().expect("object").clone()
    }

    fn table(price: &str, amount: f64) -> PriceTable {
        let mut models = IndexMap::new();
        models.insert(price.to_string(), amount);
        PriceTable {
            models,
            default_per_call_usd: None,
        }
    }

    fn decoration<'a>(
        kind: UsageBackendKind,
        decisions: usize,
        elapsed_ms: f64,
    ) -> UsageDecoration<'a> {
        UsageDecoration {
            backend_kind: kind,
            decisions,
            elapsed_ms,
            provider_calls: None,
            price_per_call_usd: None,
            escalation_cost: 0.0,
            price_table: None,
            billable_model: None,
        }
    }

    #[test]
    fn strips_server_fields_top_level_and_fallback_recursively() {
        let raw = map(json!({
            "trained": false,
            "route": "local",
            "cost_usd": 9.9,
            "latency_ms": 1.0,
            "abstained": 2,
            "abstentions": {"q": "confidence"},
            "other": 7,
            "fallback": {
                "route": "local",
                "cost_usd": 5.0,
                "abstained": 1,
                "escalated": 3,
                "fallback": {"latency_ms": 2.0, "keep": true}
            }
        }));
        let stripped = strip_server_usage(Some(&raw)).expect("some");
        assert_eq!(
            stripped,
            map(json!({
                "trained": false,
                "other": 7,
                "fallback": {
                    "escalated": 3,
                    "fallback": {"keep": true}
                }
            }))
        );
        assert_eq!(strip_server_usage(None), None);
        assert_eq!(strip_server_usage(Some(&Map::new())), Some(Map::new()));
    }

    #[test]
    fn classifies_cascade_routes() {
        assert_eq!(
            classify_route(UsageBackendKind::Cascade, 0, 2, None, 0),
            "local"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Cascade, 2, 2, None, 0),
            "fallback"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Cascade, 3, 2, None, 0),
            "fallback"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Cascade, 1, 2, None, 0),
            "mixed"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Http, 0, 1, None, 0),
            "fallback"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Local, 0, 3, None, 0),
            "local"
        );
    }

    #[test]
    fn option_scoring_takes_precedence_over_transferred() {
        assert_eq!(
            classify_route(UsageBackendKind::Local, 0, 1, Some("option_scoring"), 2),
            "option_scoring"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Local, 0, 1, Some("option_scoring"), 0),
            "option_scoring"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Local, 0, 1, None, 2),
            "transferred"
        );
        assert_eq!(
            classify_route(UsageBackendKind::Local, 0, 1, Some("local"), 0),
            "local"
        );
        // 级联 mixed 不会覆盖为 option_scoring/transferred。
        assert_eq!(
            classify_route(UsageBackendKind::Cascade, 1, 2, Some("option_scoring"), 1),
            "mixed"
        );
    }

    #[test]
    fn provider_calls_follow_backend_kind() {
        let empty = Map::new();
        assert_eq!(provider_calls(UsageBackendKind::Http, &empty), 1);
        assert_eq!(provider_calls(UsageBackendKind::Local, &empty), 0);
        assert_eq!(provider_calls(UsageBackendKind::Cascade, &empty), 0);
        let escalated = map(json!({"escalated": 2}));
        assert_eq!(provider_calls(UsageBackendKind::Cascade, &escalated), 1);
    }

    #[test]
    fn cost_units_prefers_price_per_call_when_priced() {
        assert_eq!(compute_cost(Some(0.0002), 2, 0.05, 3), 0.0004);
        assert_eq!(compute_cost(Some(0.0002), 0, 0.05, 3), 0.15);
        assert_eq!(compute_cost(None, 1, 0.05, 1), 0.05);
        assert_eq!(compute_cost(None, 1, 0.0, 5), 0.0);
        // round 8 位
        assert_eq!(compute_cost(Some(0.123456789), 1, 0.0, 0), 0.12345679);
        // round 6 位
        assert_eq!(compute_cost(None, 0, 0.0000005, 1), 0.0);
        assert_eq!(compute_cost(None, 0, 0.0000015, 1), 0.000002);
    }

    #[test]
    fn cost_usd_rules() {
        let priced = table("clef-flash", 0.0002);
        // 无外部调用：本地路由零成本；远端路由未知。
        assert_eq!(compute_cost_usd(None, None, "local", 0), Some(0.0));
        assert_eq!(compute_cost_usd(None, None, "transferred", 0), Some(0.0));
        assert_eq!(compute_cost_usd(None, None, "option_scoring", 0), Some(0.0));
        assert_eq!(compute_cost_usd(None, None, "fallback", 0), None);
        assert_eq!(compute_cost_usd(None, None, "mixed", 0), None);
        // 有调用：需价格表与模型价格。
        assert_eq!(
            compute_cost_usd(None, Some("clef-flash"), "fallback", 1),
            None
        );
        assert_eq!(
            compute_cost_usd(Some(&priced), Some("other"), "fallback", 1),
            None
        );
        assert_eq!(
            compute_cost_usd(Some(&priced), Some("clef-flash"), "fallback", 1),
            Some(0.0002)
        );
        assert_eq!(
            compute_cost_usd(Some(&priced), Some("clef-flash"), "mixed", 3),
            Some(0.0006)
        );
    }

    #[test]
    fn decorate_local_usage_strips_and_sets_defaults() {
        let raw = map(json!({
            "questions": 1,
            "trained": false,
            "abstained": 5,
            "route": "local",
            "cost_usd": 4.0
        }));
        let dec = decoration(UsageBackendKind::Local, 1, 12.34567);
        let usage = decorate_usage(Some(&raw), &dec).expect("decorate");
        assert_eq!(usage.get("route"), Some(&json!("local")));
        assert_eq!(usage.get("cost_units"), Some(&json!(0.0)));
        assert_eq!(usage.get("cost_usd"), Some(&json!(0.0)));
        assert_eq!(usage.get("latency_ms"), Some(&json!(12.346)));
        assert_eq!(usage.get("trained"), Some(&json!(false)));
        assert_eq!(usage.get("questions"), Some(&json!(1)));
        assert!(!usage.contains_key("abstained"));
        assert!(!usage.contains_key("abstentions"));
    }

    #[test]
    fn decorate_cascade_fallback_and_mixed_routes_with_costs() {
        let raw = map(json!({
            "trained": false,
            "escalated": 2,
            "fallback": {"cost_usd": 7.0, "route": "fallback", "trained": false}
        }));
        let priced = table("clef-flash", 0.0002);
        let mut dec = decoration(UsageBackendKind::Cascade, 2, 5.0);
        dec.escalation_cost = 0.05;
        dec.price_table = Some(&priced);
        dec.billable_model = Some("clef-flash");
        let usage = decorate_usage(Some(&raw), &dec).expect("decorate");
        assert_eq!(usage.get("route"), Some(&json!("fallback")));
        assert_eq!(usage.get("cost_units"), Some(&json!(0.1)));
        assert_eq!(usage.get("cost_usd"), Some(&json!(0.0002)));
        let fallback = usage["fallback"].as_object().expect("fallback object");
        assert_eq!(fallback.get("trained"), Some(&json!(false)));
        assert!(!fallback.contains_key("cost_usd"));
        assert!(!fallback.contains_key("route"));

        let mixed_raw = map(json!({"escalated": 1}));
        let mut mixed = decoration(UsageBackendKind::Cascade, 2, 0.0);
        mixed.price_table = Some(&priced);
        mixed.billable_model = Some("clef-flash");
        let usage = decorate_usage(Some(&mixed_raw), &mixed).expect("mixed");
        assert_eq!(usage.get("route"), Some(&json!("mixed")));
        assert_eq!(usage.get("cost_usd"), Some(&json!(0.0002)));
    }

    #[test]
    fn decorate_priced_benefit_counts_cost_units_by_calls() {
        let raw = map(json!({"trained": false, "escalated": 2}));
        let priced = table("clef-flash", 0.0002);
        let mut dec = decoration(UsageBackendKind::Cascade, 2, 1.0);
        dec.price_per_call_usd = Some(0.0002);
        dec.escalation_cost = 0.05;
        dec.price_table = Some(&priced);
        dec.billable_model = Some("clef-flash");
        let usage = decorate_usage(Some(&raw), &dec).expect("decorate");
        assert_eq!(usage.get("cost_units"), Some(&json!(0.0002)));
        assert_eq!(usage.get("cost_usd"), Some(&json!(0.0002)));
    }

    #[test]
    fn decorate_http_route_and_provider_call() {
        let raw = map(json!({"trained": false}));
        let priced = table("clef-flash", 0.0002);
        let mut dec = decoration(UsageBackendKind::Http, 3, 2.5);
        dec.billable_model = Some("clef-flash");
        let usage = decorate_usage(Some(&raw), &dec).expect("no price table");
        assert_eq!(usage.get("route"), Some(&json!("fallback")));
        assert_eq!(usage.get("cost_units"), Some(&json!(0.0)));
        assert!(!usage.contains_key("cost_usd"));

        dec.price_table = Some(&priced);
        let usage = decorate_usage(Some(&raw), &dec).expect("priced");
        assert_eq!(usage.get("cost_usd"), Some(&json!(0.0002)));
        assert_eq!(usage.get("cost_units"), Some(&json!(0.0)));
    }

    #[test]
    fn latency_rounds_to_three_digits_with_python_ties() {
        let dec = decoration(UsageBackendKind::Local, 0, 1.2345);
        let usage = decorate_usage(None, &dec).expect("empty raw");
        assert_eq!(usage.get("latency_ms"), Some(&json!(1.234)));
        let dec = decoration(UsageBackendKind::Local, 0, 1.2355);
        let usage = decorate_usage(None, &dec).expect("empty raw");
        assert_eq!(usage.get("latency_ms"), Some(&json!(1.236)));
    }

    #[test]
    fn merge_batch_usage_combines_trained_escalated_fallback_transferred_route() {
        let a = map(json!({
            "trained": true,
            "escalated": 1,
            "transferred": 2,
            "route": "local",
            "fallback": {"trained": true, "escalated": 1},
            "questions": 2
        }));
        let b = map(json!({
            "trained": null,
            "escalated": 2,
            "route": "option_scoring",
            "fallback": {"trained": false},
            "questions": 2
        }));
        let merged = merge_batch_usage(&[&a, &b]);
        assert_eq!(merged.get("trained"), Some(&Value::Null));
        assert_eq!(merged.get("escalated"), Some(&json!(3)));
        assert_eq!(
            merged.get("fallback"),
            Some(&json!({"trained": true, "escalated": 1}))
        );
        assert_eq!(merged.get("transferred"), Some(&json!(2)));
        assert_eq!(merged.get("route"), Some(&json!("option_scoring")));
        assert!(!merged.contains_key("questions"));

        let all_true = merge_batch_usage(&[
            &map(json!({"trained": true})),
            &map(json!({"trained": true})),
        ]);
        assert_eq!(all_true.get("trained"), Some(&json!(true)));
        let any_false = merge_batch_usage(&[
            &map(json!({"trained": true})),
            &map(json!({"trained": false, "transferred": 0})),
        ]);
        assert_eq!(any_false.get("trained"), Some(&json!(false)));
        assert!(!any_false.contains_key("transferred"));
        assert_eq!(any_false.get("fallback"), Some(&Value::Null));
        assert_eq!(any_false.get("route"), Some(&Value::Null));
        let none_trained = merge_batch_usage(&[&map(json!({"escalated": 0}))]);
        assert_eq!(none_trained.get("trained"), Some(&Value::Null));
    }

    #[test]
    fn batch_cost_sums_external_calls_and_uses_whole_batch_latency() {
        let a = map(json!({"trained": false, "escalated": 1, "fallback": {"cost_usd": 8.0}}));
        let b = map(json!({"trained": false, "escalated": 1}));
        let merged = merge_batch_usage(&[&a, &b]);
        let priced = table("clef-flash", 0.0002);
        let mut dec = decoration(UsageBackendKind::Cascade, 4, 20.0);
        dec.price_table = Some(&priced);
        dec.billable_model = Some("clef-flash");
        dec.provider_calls = Some(2);
        let usage = decorate_usage(Some(&merged), &dec).expect("decorate");
        assert_eq!(usage.get("route"), Some(&json!("mixed")));
        assert_eq!(usage.get("cost_usd"), Some(&json!(0.0004)));
        assert_eq!(usage.get("latency_ms"), Some(&json!(20.0)));
        assert_eq!(usage.get("escalated"), Some(&json!(2)));
        let fallback = usage["fallback"].as_object().expect("fallback object");
        assert!(!fallback.contains_key("cost_usd"));
    }
}
