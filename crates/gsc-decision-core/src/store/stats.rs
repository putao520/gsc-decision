//! 统计快照（`stats_snapshot`）聚合计数、校准误差（ECE）与漂移报告（M10）。
//!
//! 契约锚：REQ-STORE-STATS-4。行为真源：`api/server/stats.py` 与
//! `api/server/main.py::_calibration_payload`。
//!
//! 与参考实现逐字对齐的要点：
//! - `Stats` 计数：`decisions`/`abstained`/`escalated`/`routes`（Counter 语义）/
//!   `feedback_events`/`feedback_questions`；`snapshot` 输出
//!   `abstain_rate`/`escalation_rate`（分母 0 → `0.0`）与
//!   `feedback.coverage = min(1, events / decisions)`（分母 0 → `0.0`）；
//! - `expected_calibration_error`：10 bins，`index = min(9, max(0, int(p*10)))`，
//!   `ECE = Σ (n_i / N) * |acc_i - conf_i|`，空输入返回 `0.0`；
//! - `drift_report`：只对 `known` 问题输出 `{examples, accuracy(round6),
//!   ece(round6), drift}`，`drift` 仅在 `examples >= min_examples` 时为
//!   `ece > ece_threshold` 的布尔值，否则 `null`；其余问题汇总进
//!   `unpacked{questions, examples}`；无数据返回 `None`；
//! - `calibration_payload`：对 catalog 中每个问题输出
//!   `{examples, ece, gate, retrained}`（按名排序），catalog 外问题按数量汇总进
//!   `unpacked{questions, examples, retrained}`，并带 `retraining_threshold` 与
//!   `drift`；无 entries 且无 extra 返回 `None`；
//! - `pack_ece(metadata, name)` 取 `metrics.val|test|train.questions[name].ece`
//!   的有限数；`pack_gate(metadata)` 在 `accepted` 缺失时返回 `"unknown"`。

use std::collections::{BTreeMap, BTreeSet};

use indexmap::IndexMap;
use parking_lot::Mutex;
use serde_json::{Map, Number, Value};

use crate::question::python_json_dumps;
use crate::schema::DecisionResult;
use crate::store::feedback::predicted_probability;

/// ECE 分箱数（对应 `DRIFT_BINS`）。
pub const DRIFT_BINS: usize = 10;

/// 漂移 ECE 阈值默认值（对应 `DEFAULT_DRIFT_ECE`）。
pub const DEFAULT_DRIFT_ECE: f64 = 0.15;

/// 漂移最小样本数默认值（对应 `DEFAULT_DRIFT_MIN_EXAMPLES`）。
pub const DEFAULT_DRIFT_MIN_EXAMPLES: usize = 20;

/// Python 真值语义（`None`/空串/0/`False`/空容器为假）。
pub fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|v| v != 0.0).unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn json_number(value: f64) -> Value {
    match Number::from_f64(value) {
        Some(number) => Value::Number(number),
        None => Value::Null,
    }
}

fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        other => python_json_dumps(other),
    }
}

fn python_int(value: &Value) -> i64 {
    match value {
        Value::Bool(flag) => i64::from(*flag),
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                int
            } else if let Some(float) = number.as_f64() {
                if float.is_finite() {
                    float.trunc() as i64
                } else {
                    0
                }
            } else {
                0
            }
        }
        Value::String(text) => text.trim().parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

/// Python `int(value or 0)`：`None`/假值 → 0，其余转整数（非法字符串 → 0）。
fn python_int_falsy_zero(value: Option<&Value>) -> i64 {
    match value {
        Some(value) if python_truthy(value) => python_int(value),
        _ => 0,
    }
}

/// Python `str(route or "local")`。
fn route_name(value: Option<&Value>) -> String {
    match value {
        Some(value) if python_truthy(value) => python_str(value),
        _ => "local".to_string(),
    }
}

/// Python `round(value, 6)`（十进制 6 位，半数取偶）。
fn round6(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    match format!("{value:.6}").parse::<f64>() {
        Ok(rounded) => rounded,
        Err(_) => value,
    }
}

/// 预测类别的概率与正确性对上的期望校准误差（10 bins）。
///
/// `index = min(9, max(0, int(p * 10)))`（`int()` 截断）；空输入返回 `0.0`。
/// 非有限概率视为 bin 0（参考实现 `predicted_probability` 恒返回有限值）。
pub fn expected_calibration_error(pairs: &[(f64, bool)]) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; DRIFT_BINS];
    let mut correct = [0usize; DRIFT_BINS];
    let mut confidence = [0.0f64; DRIFT_BINS];
    for (probability, ok) in pairs {
        let scaled = probability * DRIFT_BINS as f64;
        let truncated = if scaled.is_finite() {
            scaled.trunc()
        } else {
            0.0
        };
        let index = truncated.clamp(0.0, (DRIFT_BINS - 1) as f64) as usize;
        counts[index] += 1;
        if *ok {
            correct[index] += 1;
        }
        confidence[index] += *probability;
    }
    let total = pairs.len() as f64;
    let mut error = 0.0;
    for index in 0..DRIFT_BINS {
        if counts[index] == 0 {
            continue;
        }
        let average = confidence[index] / counts[index] as f64;
        let accuracy = correct[index] as f64 / counts[index] as f64;
        error += counts[index] as f64 / total * (accuracy - average).abs();
    }
    error
}

/// 漂移报告：按问题聚合 accuracy/ECE 并标记是否超过阈值（对应 `drift_report`）。
///
/// `known` 为 pack 中的问题名集合；不在其中的问题只汇总计数（不泄露名称）。
/// 无任何可用样本时返回 `None`。
pub fn drift_report(
    examples: &IndexMap<String, Vec<(DecisionResult, bool)>>,
    known: &BTreeSet<String>,
    ece_threshold: f64,
    min_examples: usize,
) -> Option<Value> {
    let mut buckets: BTreeMap<String, Vec<(f64, bool)>> = BTreeMap::new();
    for (name, items) in examples {
        for (decision, ok) in items {
            let probability = predicted_probability(decision);
            if !probability.is_finite() {
                continue;
            }
            buckets
                .entry(name.clone())
                .or_default()
                .push((probability, *ok));
        }
    }
    if buckets.is_empty() {
        return None;
    }
    let mut questions = Map::new();
    let mut unpacked_questions = 0u64;
    let mut unpacked_examples = 0u64;
    for (name, rows) in &buckets {
        if !known.contains(name) {
            unpacked_questions += 1;
            unpacked_examples += rows.len() as u64;
            continue;
        }
        let count = rows.len();
        let right = rows.iter().filter(|(_, ok)| *ok).count();
        let accuracy = right as f64 / count as f64;
        let ece = expected_calibration_error(rows);
        let drift = if count >= min_examples {
            Value::Bool(ece > ece_threshold)
        } else {
            Value::Null
        };
        let mut entry = Map::new();
        entry.insert("examples".to_string(), Value::from(count as u64));
        entry.insert("accuracy".to_string(), json_number(round6(accuracy)));
        entry.insert("ece".to_string(), json_number(round6(ece)));
        entry.insert("drift".to_string(), drift);
        questions.insert(name.clone(), Value::Object(entry));
    }
    let mut unpacked = Map::new();
    unpacked.insert("questions".to_string(), Value::from(unpacked_questions));
    unpacked.insert("examples".to_string(), Value::from(unpacked_examples));
    let mut report = Map::new();
    report.insert("ece_threshold".to_string(), json_number(ece_threshold));
    report.insert("min_examples".to_string(), Value::from(min_examples as u64));
    report.insert("questions".to_string(), Value::Object(questions));
    report.insert("unpacked".to_string(), Value::Object(unpacked));
    Some(Value::Object(report))
}

/// 从 pack `metadata` 取问题 ECE：`metrics.val|test|train.questions[name].ece`
/// 中首个有限数（布尔与字符串跳过，对应 `_pack_ece`）。
pub fn pack_ece(metadata: &Value, question: &str) -> Option<f64> {
    let metrics = metadata.get("metrics")?.as_object()?;
    for split in ["val", "test", "train"] {
        let Some(report) = metrics.get(split).and_then(Value::as_object) else {
            continue;
        };
        let Some(questions) = report.get("questions").and_then(Value::as_object) else {
            continue;
        };
        let Some(entry) = questions.get(question).and_then(Value::as_object) else {
            continue;
        };
        let Some(value) = entry.get("ece") else {
            continue;
        };
        if let Value::Number(number) = value {
            if let Some(ece) = number.as_f64() {
                if ece.is_finite() {
                    return Some(ece);
                }
            }
        }
    }
    None
}

/// 从 pack `metadata` 取 gate 结论：`accepted` 缺失或非对象 → `"unknown"`，
/// 真值 → `"ok"`，假值 → `"rejected"`（对应 `_pack_gate`）。
pub fn pack_gate(metadata: &Value) -> &'static str {
    let Some(gate) = metadata.get("gate").and_then(Value::as_object) else {
        return "unknown";
    };
    let Some(accepted) = gate.get("accepted") else {
        return "unknown";
    };
    if python_truthy(accepted) {
        "ok"
    } else {
        "rejected"
    }
}

/// 校准状态载荷（对应 `_calibration_payload`）。
///
/// - `catalog`：服务 catalog 条目（每项含 `name`/`ece`/`gate` 等键）；
/// - `counts`：后端或 primary 的 `example_counts()`（问题名 → 例数）；
/// - `few_shot_questions`：启用 few-shot 的问题集合（未启用 few-shot 的
///   后端传 `None`，此时 `retrained` 为 `null`）；
/// - `few_shot_n`：重新训练阈值（`retraining_threshold`，`None` 表示关闭）；
/// - `drift`：由 [`drift_report`] 预计算的结果（无采集器/无样本时 `None`）。
///
/// 无 catalog 条目且无 catalog 外计数时返回 `None`。
pub fn calibration_payload(
    catalog: &[Value],
    counts: &IndexMap<String, usize>,
    few_shot_questions: Option<&[String]>,
    few_shot_n: Option<usize>,
    drift: Option<Value>,
) -> Option<Value> {
    let trained: Option<BTreeSet<&str>> =
        few_shot_questions.map(|items| items.iter().map(String::as_str).collect());
    let mut entries: BTreeMap<String, Value> = BTreeMap::new();
    let mut known: BTreeSet<String> = BTreeSet::new();
    for item in catalog {
        let name = match item.get("name") {
            Some(value) => python_str(value),
            None => "None".to_string(),
        };
        known.insert(name.clone());
        let examples = counts.get(&name).copied().unwrap_or(0);
        let ece = item.get("ece").cloned().unwrap_or(Value::Null);
        let gate = item.get("gate").cloned().unwrap_or(Value::Null);
        let retrained = match &trained {
            Some(set) => Value::Bool(set.contains(name.as_str())),
            None => Value::Null,
        };
        let mut entry = Map::new();
        entry.insert("examples".to_string(), Value::from(examples as u64));
        entry.insert("ece".to_string(), ece);
        entry.insert("gate".to_string(), gate);
        entry.insert("retrained".to_string(), retrained);
        entries.insert(name, Value::Object(entry));
    }
    let extra: Vec<&String> = counts
        .keys()
        .filter(|name| !known.contains(name.as_str()))
        .collect();
    if entries.is_empty() && extra.is_empty() {
        return None;
    }
    let unpacked_examples: usize = extra
        .iter()
        .map(|name| counts.get(*name).copied().unwrap_or(0))
        .sum();
    let unpacked_retrained = match &trained {
        Some(set) => Value::from(
            extra
                .iter()
                .filter(|name| set.contains(name.as_str()))
                .count() as u64,
        ),
        None => Value::Null,
    };
    let mut questions = Map::new();
    for (name, entry) in entries {
        questions.insert(name, entry);
    }
    let mut unpacked = Map::new();
    unpacked.insert("questions".to_string(), Value::from(extra.len() as u64));
    unpacked.insert(
        "examples".to_string(),
        Value::from(unpacked_examples as u64),
    );
    unpacked.insert("retrained".to_string(), unpacked_retrained);
    let mut payload = Map::new();
    payload.insert("questions".to_string(), Value::Object(questions));
    payload.insert(
        "retraining_threshold".to_string(),
        few_shot_n
            .map(|n| Value::from(n as u64))
            .unwrap_or(Value::Null),
    );
    payload.insert("drift".to_string(), drift.unwrap_or(Value::Null));
    payload.insert("unpacked".to_string(), Value::Object(unpacked));
    Some(Value::Object(payload))
}

#[derive(Debug, Default)]
struct StatsInner {
    decisions: u64,
    abstained: u64,
    escalated: i64,
    routes: IndexMap<String, u64>,
    feedback_events: i64,
    feedback_questions: u64,
}

/// 线程安全的进程内统计计数器；重启即清零（对应参考实现 `Stats`）。
#[derive(Debug, Default)]
pub struct Stats {
    inner: Mutex<StatsInner>,
}

impl Stats {
    /// 新建全零计数器。
    pub fn new() -> Self {
        Self::default()
    }

    /// 记录一次（或一批）决策：累计决策数、弃答数、升级数并按 `usage.route`
    /// （缺省 `"local"`）计数。
    ///
    /// `usage` 取后端口 usage 字典（`route`/`escalated` 键）；`abstentions`
    /// 为弃答映射（只取条目数）。
    pub fn observe(
        &self,
        decisions: &IndexMap<String, DecisionResult>,
        usage: Option<&IndexMap<String, Value>>,
        abstentions: Option<&IndexMap<String, String>>,
    ) {
        let route = route_name(usage.and_then(|map| map.get("route")));
        let escalated = python_int_falsy_zero(usage.and_then(|map| map.get("escalated")));
        let abstained = abstentions.map(|map| map.len() as u64).unwrap_or(0);
        self.record_counts(decisions.len() as u64, abstained, escalated, &route);
    }

    /// 与 [`Stats::observe`] 同语义的 JSON 形态入口：`usage` 为对象、`abstentions`
    /// 为对象或数组（只取长度）；`decisions` 直接给决策条数。
    pub fn observe_json(
        &self,
        decisions: usize,
        usage: Option<&Value>,
        abstentions: Option<&Value>,
    ) {
        let usage_object = usage.and_then(Value::as_object);
        let route = route_name(usage_object.and_then(|map| map.get("route")));
        let escalated = python_int_falsy_zero(usage_object.and_then(|map| map.get("escalated")));
        let abstained = match abstentions {
            Some(Value::Object(map)) => map.len() as u64,
            Some(Value::Array(items)) => items.len() as u64,
            _ => 0,
        };
        self.record_counts(decisions as u64, abstained, escalated, &route);
    }

    /// 记录一次反馈：`accepted` 求和进 `feedback_events`，报告数进
    /// `feedback_questions`（对应 `observe_feedback(reports)`，每条报告取
    /// `accepted` 字段，缺失/假值按 0）。
    pub fn observe_feedback(&self, reports: &[Value]) {
        let accepted: i64 = reports
            .iter()
            .map(|report| python_int_falsy_zero(report.get("accepted")))
            .sum();
        self.observe_feedback_counts(reports.len(), accepted);
    }

    /// 直接给问题数与接受数（对应 `observe_feedback` 的计数核心）。
    pub fn observe_feedback_counts(&self, questions: usize, accepted: i64) {
        let mut inner = self.inner.lock();
        inner.feedback_events += accepted;
        inner.feedback_questions += questions as u64;
    }

    /// 生成统计快照（字段顺序与参考实现一致；`None` 输出为 `null`，
    /// 调用方按需省略 `null` 字段）。
    pub fn snapshot(
        &self,
        cache: Option<&Value>,
        packs: Option<&Value>,
        calibration: Option<&Value>,
    ) -> Value {
        let inner = self.inner.lock();
        let decisions = inner.decisions;
        let events = inner.feedback_events;
        let abstain_rate = if decisions > 0 {
            inner.abstained as f64 / decisions as f64
        } else {
            0.0
        };
        let escalation_rate = if decisions > 0 {
            inner.escalated as f64 / decisions as f64
        } else {
            0.0
        };
        let coverage = if decisions > 0 {
            (events as f64 / decisions as f64).min(1.0)
        } else {
            0.0
        };
        let mut routes = Map::new();
        for (route, count) in &inner.routes {
            routes.insert(route.clone(), Value::from(*count));
        }
        let mut feedback = Map::new();
        feedback.insert("events".to_string(), Value::from(events));
        feedback.insert(
            "questions".to_string(),
            Value::from(inner.feedback_questions),
        );
        feedback.insert("coverage".to_string(), json_number(coverage));
        let mut out = Map::new();
        out.insert("decisions".to_string(), Value::from(decisions));
        out.insert("abstained".to_string(), Value::from(inner.abstained));
        out.insert("abstain_rate".to_string(), json_number(abstain_rate));
        out.insert("escalated".to_string(), Value::from(inner.escalated));
        out.insert("escalation_rate".to_string(), json_number(escalation_rate));
        out.insert("routes".to_string(), Value::Object(routes));
        out.insert("feedback".to_string(), Value::Object(feedback));
        out.insert("cache".to_string(), cache.cloned().unwrap_or(Value::Null));
        out.insert("packs".to_string(), packs.cloned().unwrap_or(Value::Null));
        out.insert(
            "calibration".to_string(),
            calibration.cloned().unwrap_or(Value::Null),
        );
        Value::Object(out)
    }

    /// 清零全部计数（对应参考实现 `Stats.reset`）。
    pub fn reset(&self) {
        let mut inner = self.inner.lock();
        inner.decisions = 0;
        inner.abstained = 0;
        inner.escalated = 0;
        inner.routes.clear();
        inner.feedback_events = 0;
        inner.feedback_questions = 0;
    }

    fn record_counts(&self, decisions: u64, abstained: u64, escalated: i64, route: &str) {
        let mut inner = self.inner.lock();
        inner.decisions += decisions;
        inner.abstained += abstained;
        inner.escalated += escalated;
        *inner.routes.entry(route.to_string()).or_insert(0) += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ChoiceResult, NoulResult};
    use serde_json::json;

    fn noul(p: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult::new(p).expect("valid noul"))
    }

    fn choice(probabilities: &[(&str, f64)]) -> DecisionResult {
        let mut dist = IndexMap::new();
        for (name, probability) in probabilities {
            dist.insert((*name).to_string(), *probability);
        }
        let options: Vec<String> = dist.keys().cloned().collect();
        let mut winner = options.first().cloned().unwrap_or_default();
        let mut highest = f64::NEG_INFINITY;
        for option in &options {
            let value = dist.get(option).copied().unwrap_or(0.0);
            if value > highest {
                highest = value;
                winner = option.clone();
            }
        }
        DecisionResult::Choice(ChoiceResult::new(winner, dist, &options).expect("valid choice"))
    }

    fn decisions_of(count: usize) -> IndexMap<String, DecisionResult> {
        let mut map = IndexMap::new();
        for index in 0..count {
            map.insert(format!("q{index}"), noul(0.8));
        }
        map
    }

    fn usage_with(route: Option<&str>, escalated: Option<Value>) -> IndexMap<String, Value> {
        let mut usage = IndexMap::new();
        if let Some(route) = route {
            usage.insert("route".to_string(), Value::String(route.to_string()));
        }
        if let Some(escalated) = escalated {
            usage.insert("escalated".to_string(), escalated);
        }
        usage
    }

    #[test]
    fn ece_empty_is_zero() {
        assert_eq!(expected_calibration_error(&[]), 0.0);
    }

    #[test]
    fn ece_perfect_and_worst_cases() {
        let perfect: Vec<(f64, bool)> = (0..10).map(|_| (1.0, true)).collect();
        assert_eq!(expected_calibration_error(&perfect), 0.0);
        assert_eq!(expected_calibration_error(&[(0.0, false)]), 0.0);
        assert_eq!(expected_calibration_error(&[(0.0, true)]), 1.0);
        assert_eq!(expected_calibration_error(&[(1.0, false)]), 1.0);
        assert!((expected_calibration_error(&[(0.5, true)]) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn ece_bins_use_truncation_and_clamp() {
        // 0.1*10 = 1.0 -> bin 1；0.99*10 = 9.9 -> 截断后 bin 9；1.0 -> clamp 9。
        let pairs = [(0.1, false), (0.99, false)];
        let ece = expected_calibration_error(&pairs);
        let expected = 0.5 * 0.1 + 0.5 * 0.99;
        assert!(
            (ece - expected).abs() < 1e-12,
            "ece={ece} expected={expected}"
        );
        let clamped = expected_calibration_error(&[(1.0, true)]);
        assert_eq!(clamped, 0.0);
    }

    #[test]
    fn ece_weights_by_bin_counts() {
        let pairs = [(0.25, true), (0.25, true), (0.25, true), (0.75, false)];
        assert!((expected_calibration_error(&pairs) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn observe_accumulates_counts_and_routes() {
        let stats = Stats::new();
        let decisions = decisions_of(3);
        let usage = usage_with(Some("cascade"), Some(json!(2)));
        let mut abstentions = IndexMap::new();
        abstentions.insert("q0".to_string(), "low_confidence".to_string());
        stats.observe(&decisions, Some(&usage), Some(&abstentions));
        // 缺省路由 "local"、缺省 escalated 0、无 abstentions。
        stats.observe(&decisions_of(1), None, None);
        let snapshot = stats.snapshot(None, None, None);
        assert_eq!(snapshot["decisions"], 4);
        assert_eq!(snapshot["abstained"], 1);
        assert_eq!(snapshot["escalated"], 2);
        assert_eq!(snapshot["routes"], json!({"cascade": 1, "local": 1}));
        assert_eq!(snapshot["abstain_rate"], 0.25);
        assert_eq!(snapshot["escalation_rate"], 0.5);
    }

    #[test]
    fn observe_defaults_for_route_and_escalated() {
        let stats = Stats::new();
        let mut usage = IndexMap::new();
        usage.insert("route".to_string(), Value::Null);
        usage.insert("escalated".to_string(), Value::Null);
        stats.observe(&decisions_of(1), Some(&usage), None);
        let mut empty_route = IndexMap::new();
        empty_route.insert("route".to_string(), Value::String(String::new()));
        stats.observe(&decisions_of(1), Some(&empty_route), None);
        let snapshot = stats.snapshot(None, None, None);
        assert_eq!(snapshot["routes"], json!({"local": 2}));
        assert_eq!(snapshot["escalated"], 0);
    }

    #[test]
    fn observe_json_matches_reference_semantics() {
        let stats = Stats::new();
        stats.observe_json(
            2,
            Some(&json!({"route": "http", "escalated": "2"})),
            Some(&json!({"q0": "reason"})),
        );
        stats.observe_json(
            1,
            Some(&json!({"escalated": 0})),
            Some(&json!(["q0", "q1"])),
        );
        let snapshot = stats.snapshot(None, None, None);
        assert_eq!(snapshot["decisions"], 3);
        assert_eq!(snapshot["abstained"], 3);
        assert_eq!(snapshot["escalated"], 2);
        assert_eq!(snapshot["routes"], json!({"http": 1, "local": 1}));
    }

    #[test]
    fn observe_feedback_counts_accepted_and_questions() {
        let stats = Stats::new();
        stats.observe_feedback(&[
            json!({"question": "q0", "accepted": true}),
            json!({"question": "q1", "accepted": false}),
            json!({"question": "q2"}),
            json!({"question": "q3", "accepted": 2}),
        ]);
        stats.observe_feedback_counts(2, 1);
        let snapshot = stats.snapshot(None, None, None);
        assert_eq!(snapshot["feedback"]["events"], 4);
        assert_eq!(snapshot["feedback"]["questions"], 6);
        assert_eq!(snapshot["feedback"]["coverage"], 0.0);
    }

    #[test]
    fn snapshot_zero_denominator_rates() {
        let stats = Stats::new();
        let snapshot = stats.snapshot(None, None, None);
        assert_eq!(snapshot["decisions"], 0);
        assert_eq!(snapshot["abstained"], 0);
        assert_eq!(snapshot["abstain_rate"], 0.0);
        assert_eq!(snapshot["escalated"], 0);
        assert_eq!(snapshot["escalation_rate"], 0.0);
        assert_eq!(snapshot["routes"], json!({}));
        assert_eq!(
            snapshot["feedback"],
            json!({"events": 0, "questions": 0, "coverage": 0.0})
        );
        assert!(snapshot["cache"].is_null());
        assert!(snapshot["packs"].is_null());
        assert!(snapshot["calibration"].is_null());
        let keys: Vec<&str> = snapshot
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec![
                "decisions",
                "abstained",
                "abstain_rate",
                "escalated",
                "escalation_rate",
                "routes",
                "feedback",
                "cache",
                "packs",
                "calibration",
            ]
        );
    }

    #[test]
    fn snapshot_echoes_cache_packs_calibration_and_caps_coverage() {
        let stats = Stats::new();
        let usage = usage_with(Some("cascade"), Some(json!(1)));
        stats.observe(&decisions_of(4), Some(&usage), None);
        stats.observe_feedback_counts(3, 5);
        let cache = json!({"hits": 3, "misses": 1});
        let packs = json!({"loaded": 2, "trained": 1});
        let calibration = json!({"questions": {}});
        let snapshot = stats.snapshot(Some(&cache), Some(&packs), Some(&calibration));
        assert_eq!(snapshot["decisions"], 4);
        assert_eq!(snapshot["escalation_rate"], 0.25);
        assert_eq!(snapshot["feedback"]["events"], 5);
        assert_eq!(snapshot["feedback"]["questions"], 3);
        // min(1.0, 5 / 4) == 1.0
        assert_eq!(snapshot["feedback"]["coverage"], 1.0);
        assert_eq!(snapshot["cache"], cache);
        assert_eq!(snapshot["packs"], packs);
        assert_eq!(snapshot["calibration"], calibration);
    }

    #[test]
    fn reset_clears_counters() {
        let stats = Stats::new();
        stats.observe(
            &decisions_of(2),
            Some(&usage_with(Some("local"), Some(json!(1)))),
            None,
        );
        stats.observe_feedback_counts(1, 1);
        stats.reset();
        let snapshot = stats.snapshot(None, None, None);
        assert_eq!(snapshot["decisions"], 0);
        assert_eq!(snapshot["escalated"], 0);
        assert_eq!(snapshot["routes"], json!({}));
        assert_eq!(snapshot["feedback"]["events"], 0);
        assert_eq!(snapshot["feedback"]["questions"], 0);
    }

    #[test]
    fn drift_report_none_without_examples() {
        let empty: IndexMap<String, Vec<(DecisionResult, bool)>> = IndexMap::new();
        let known: BTreeSet<String> = ["q1".to_string()].into_iter().collect();
        assert!(drift_report(&empty, &known, DEFAULT_DRIFT_ECE, 20).is_none());
        let mut with_empty_rows: IndexMap<String, Vec<(DecisionResult, bool)>> = IndexMap::new();
        with_empty_rows.insert("q1".to_string(), Vec::new());
        assert!(drift_report(&with_empty_rows, &known, DEFAULT_DRIFT_ECE, 20).is_none());
    }

    #[test]
    fn drift_report_known_question_fields_and_thresholds() {
        let mut examples: IndexMap<String, Vec<(DecisionResult, bool)>> = IndexMap::new();
        examples.insert(
            "q1".to_string(),
            vec![(noul(0.9), true), (noul(0.8), false)],
        );
        let known: BTreeSet<String> = ["q1".to_string()].into_iter().collect();
        let report =
            drift_report(&examples, &known, DEFAULT_DRIFT_ECE, 20).expect("report with examples");
        assert_eq!(report["ece_threshold"], 0.15);
        assert_eq!(report["min_examples"], 20);
        let entry = &report["questions"]["q1"];
        assert_eq!(entry["examples"], 2);
        assert_eq!(entry["accuracy"], 0.5);
        assert_eq!(entry["ece"], 0.45);
        assert!(entry["drift"].is_null());
        assert_eq!(report["unpacked"], json!({"questions": 0, "examples": 0}));
        // 达到 min_examples 后按阈值给布尔值。
        let flagged = drift_report(&examples, &known, DEFAULT_DRIFT_ECE, 2).expect("report");
        assert_eq!(flagged["questions"]["q1"]["drift"], true);
        let lenient = drift_report(&examples, &known, 0.5, 2).expect("report");
        assert_eq!(lenient["questions"]["q1"]["drift"], false);
    }

    #[test]
    fn drift_report_unpacked_aggregates_unknown_questions() {
        let mut examples: IndexMap<String, Vec<(DecisionResult, bool)>> = IndexMap::new();
        examples.insert(
            "q1".to_string(),
            vec![(noul(0.9), true), (noul(0.8), false)],
        );
        examples.insert("secret-a".to_string(), vec![(noul(0.7), true)]);
        examples.insert(
            "secret-b".to_string(),
            vec![(noul(0.6), true), (noul(0.6), false)],
        );
        let known: BTreeSet<String> = ["q1".to_string()].into_iter().collect();
        let report = drift_report(&examples, &known, DEFAULT_DRIFT_ECE, 2).expect("report");
        assert!(report["questions"].get("secret-a").is_none());
        assert!(report["questions"].get("secret-b").is_none());
        assert_eq!(report["unpacked"], json!({"questions": 2, "examples": 3}));
        assert_eq!(report["questions"]["q1"]["examples"], 2);
    }

    #[test]
    fn drift_report_rounds_six_digits_and_handles_choice_probabilities() {
        let mut examples: IndexMap<String, Vec<(DecisionResult, bool)>> = IndexMap::new();
        let decision = choice(&[("a", 0.7), ("b", 0.3)]);
        examples.insert(
            "q1".to_string(),
            vec![(decision, true), (noul(0.5), false), (noul(1.0), false)],
        );
        let known: BTreeSet<String> = ["q1".to_string()].into_iter().collect();
        let report = drift_report(&examples, &known, DEFAULT_DRIFT_ECE, 3).expect("report");
        let entry = &report["questions"]["q1"];
        assert_eq!(entry["examples"], 3);
        assert_eq!(entry["accuracy"], 0.333333);
        // bin7 (0.7,true), bin5 (0.5,false), bin9 (1.0,false)
        // ece = 1/3*0.3 + 1/3*0.5 + 1/3*1.0 = 0.6
        assert_eq!(entry["ece"], 0.6);
        assert_eq!(entry["drift"], true);
    }

    #[test]
    fn calibration_payload_none_when_no_entries_and_no_extra() {
        let counts: IndexMap<String, usize> = IndexMap::new();
        assert!(calibration_payload(&[], &counts, None, None, None).is_none());
    }

    #[test]
    fn calibration_payload_fields_sorted_and_unpacked() {
        let catalog = vec![
            json!({"name": "q_b", "ece": 0.1, "gate": "ok"}),
            json!({"name": "q_a", "ece": null, "gate": "unknown"}),
        ];
        let mut counts = IndexMap::new();
        counts.insert("q_a".to_string(), 3);
        counts.insert("extra".to_string(), 2);
        let few_shot = vec!["q_a".to_string(), "extra".to_string()];
        let drift = json!({"ece_threshold": 0.15});
        let payload = calibration_payload(
            &catalog,
            &counts,
            Some(&few_shot),
            Some(10),
            Some(drift.clone()),
        )
        .expect("payload");
        let questions = payload["questions"].as_object().expect("questions");
        let names: Vec<&str> = questions.keys().map(String::as_str).collect();
        assert_eq!(names, vec!["q_a", "q_b"]);
        assert_eq!(
            questions["q_a"],
            json!({"examples": 3, "ece": null, "gate": "unknown", "retrained": true})
        );
        assert_eq!(
            questions["q_b"],
            json!({"examples": 0, "ece": 0.1, "gate": "ok", "retrained": false})
        );
        assert_eq!(payload["retraining_threshold"], 10);
        assert_eq!(payload["drift"], drift);
        assert_eq!(
            payload["unpacked"],
            json!({"questions": 1, "examples": 2, "retrained": 1})
        );
    }

    #[test]
    fn calibration_payload_without_few_shot_marks_retrained_null() {
        let catalog = vec![json!({"name": "q_a", "ece": null, "gate": "unknown"})];
        let mut counts = IndexMap::new();
        counts.insert("extra".to_string(), 1);
        let payload = calibration_payload(&catalog, &counts, None, None, None).expect("payload");
        assert!(payload["questions"]["q_a"]["retrained"].is_null());
        assert_eq!(payload["questions"]["q_a"]["gate"], "unknown");
        assert!(payload["retraining_threshold"].is_null());
        assert!(payload["drift"].is_null());
        assert!(payload["unpacked"]["retrained"].is_null());
        assert_eq!(payload["unpacked"]["questions"], 1);
        assert_eq!(payload["unpacked"]["examples"], 1);
    }

    #[test]
    fn calibration_payload_only_unpacked_counts() {
        let mut counts = IndexMap::new();
        counts.insert("mystery".to_string(), 4);
        let payload = calibration_payload(&[], &counts, None, Some(10), None).expect("payload");
        assert_eq!(payload["questions"], json!({}));
        assert_eq!(payload["retraining_threshold"], 10);
        assert_eq!(
            payload["unpacked"],
            json!({"questions": 1, "examples": 4, "retrained": null})
        );
    }

    #[test]
    fn pack_ece_prefers_val_then_test_then_train() {
        let metadata = json!({
            "metrics": {
                "val": {"questions": {"q": {"ece": 0.123}}},
                "test": {"questions": {"q": {"ece": 0.456}}},
                "train": {"questions": {"q": {"ece": 0.789}}},
            }
        });
        assert_eq!(pack_ece(&metadata, "q"), Some(0.123));
        let metadata = json!({
            "metrics": {
                "val": {"questions": {"q": {"ece": true}}},
                "test": {"questions": {"q": {"ece": 0.456}}},
                "train": {"questions": {"q": {"ece": 0.789}}},
            }
        });
        assert_eq!(pack_ece(&metadata, "q"), Some(0.456));
        let metadata = json!({
            "metrics": {
                "val": {"questions": {"other": {"ece": 0.1}}},
                "train": {"questions": {"q": {"ece": 0.789}}},
            }
        });
        assert_eq!(pack_ece(&metadata, "q"), Some(0.789));
        assert_eq!(pack_ece(&json!({}), "q"), None);
        assert_eq!(
            pack_ece(
                &json!({"metrics": {"val": {"questions": {"q": {"ece": "0.1"}}}}}),
                "q"
            ),
            None
        );
    }

    #[test]
    fn pack_gate_missing_is_unknown() {
        assert_eq!(pack_gate(&json!({})), "unknown");
        assert_eq!(pack_gate(&json!({"gate": null})), "unknown");
        assert_eq!(pack_gate(&json!({"gate": {"worse": []}})), "unknown");
        assert_eq!(pack_gate(&json!({"gate": {"accepted": true}})), "ok");
        assert_eq!(pack_gate(&json!({"gate": {"accepted": 1}})), "ok");
        assert_eq!(pack_gate(&json!({"gate": {"accepted": false}})), "rejected");
        assert_eq!(pack_gate(&json!({"gate": {"accepted": 0}})), "rejected");
    }

    #[test]
    fn python_truthy_and_helpers_match_reference() {
        assert!(!python_truthy(&Value::Null));
        assert!(!python_truthy(&json!(0)));
        assert!(!python_truthy(&json!("")));
        assert!(!python_truthy(&json!([])));
        assert!(!python_truthy(&json!({})));
        assert!(python_truthy(&json!(1)));
        assert!(python_truthy(&json!("x")));
        assert_eq!(python_int_falsy_zero(Some(&json!(null))), 0);
        assert_eq!(python_int_falsy_zero(Some(&json!(2.9))), 2);
        assert_eq!(python_int_falsy_zero(Some(&json!("3"))), 3);
        assert_eq!(python_int_falsy_zero(Some(&json!("bad"))), 0);
        assert_eq!(route_name(Some(&json!(0))), "local");
        assert_eq!(route_name(Some(&json!("cascade"))), "cascade");
        assert_eq!(round6(1.0 / 3.0), 0.333333);
        assert_eq!(round6(0.45), 0.45);
    }
}
