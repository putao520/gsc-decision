//! 决策解释：选项概率、最近标注示例与校准信息。
//!
//! 模块有意不返回 `state` 与示例文本：向外只给标签、距离与聚合值，便于在
//! 不泄露用户输入的前提下解释决策。行为真源：
//! `~/code/tools/decision-cascade/src/explain.py` 与
//! `api/server/service.py::DecisionService.explain`（v1.16.4）。
//!
//! 契约锚：REQ-EXPLAIN-PAYLOAD-1。

use std::collections::HashMap;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::schema::DecisionResult;

/// `dataset.jsonl` 最多读取的标注示例数（参考 `EXPLAIN_MAX_SOURCE`）。
pub const EXPLAIN_MAX_SOURCE: usize = 500;
/// 默认返回的最近邻数量（参考 `EXPLAIN_NEIGHBORS`）。
pub const EXPLAIN_NEIGHBORS: usize = 5;
/// 最近邻数量上限（参考 `EXPLAIN_MAX_NEIGHBORS`）。
pub const EXPLAIN_MAX_NEIGHBORS: usize = 20;

/// 标注示例来源：编码后的示例特征行与逐行标签（`dataset.jsonl`）。
///
/// 示例文本不出模块用途；调用方只保留特征与标签。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NeighborSource {
    pub features: Vec<Vec<f32>>,
    pub labels: Vec<Value>,
}

/// `DecisionService::explain` 组装好的只读输入（路由结果、特征、头温度与包元数据）。
pub struct ExplainRequest<'a> {
    /// 客户端原始问题（用于判断是否为空集）。
    pub questions: &'a IndexMap<String, QuestionSpec>,
    /// 决策结果（按客户端问题名）。
    pub decisions: &'a IndexMap<String, DecisionResult>,
    /// 经问题路由后的问题（目标名 → 规格）。
    pub routed: &'a IndexMap<String, QuestionSpec>,
    /// 路由转发表：原始名 → 目标名。
    pub transfers: &'a IndexMap<String, String>,
    /// `routed` 中每个问题的 prompt 特征行（顺序一致）。
    pub features: &'a [Vec<f32>],
    /// 头温度（目标问题名 → 温度）。
    pub temperatures: &'a IndexMap<String, f64>,
    /// 当前头的包元数据（`metadata.json`）；无包时为 `None`。
    pub metadata: Option<&'a Value>,
    /// 决策阈值（`DECISION_THRESHOLD`）；未配置为 `None`。
    pub threshold: Option<f64>,
    /// 最近邻上限（未 clamp；`explain` 内部按 `EXPLAIN_MAX_NEIGHBORS` 截断）。
    pub neighbors: usize,
    /// 按路由目标问题名索引的标注示例来源；没有 `dataset.jsonl` 的问题不出现，
    /// 此时该问题不输出 `neighbors`。
    pub neighbor_sources: &'a HashMap<String, NeighborSource>,
}

/// 各选项的概率；`noul` 返回 `yes`/`no` 两项（参考 `option_scores`）。
pub fn option_scores(result: &DecisionResult) -> Vec<Value> {
    match result {
        DecisionResult::Noul(noul) => {
            let probability = noul.noul;
            vec![
                option_entry("yes", probability),
                option_entry("no", 1.0 - probability),
            ]
        }
        DecisionResult::Choice(choice) => choice
            .probabilities
            .iter()
            .map(|(label, score)| option_entry(label, *score))
            .collect(),
        DecisionResult::Score(score) => score
            .probabilities
            .iter()
            .map(|(label, score)| option_entry(label, *score))
            .collect(),
    }
}

fn option_entry(label: &str, score: f64) -> Value {
    let mut map = Map::new();
    map.insert("label".to_string(), Value::String(label.to_string()));
    map.insert("score".to_string(), json_f64(score));
    Value::Object(map)
}

/// 最近邻的标签是否与当前决策一致（参考 `neighbor_matches`）。
pub fn neighbor_matches(result: &DecisionResult, label: &Value) -> bool {
    match result {
        DecisionResult::Noul(noul) => {
            let predicted = if noul.noul >= 0.5 { 1 } else { 0 };
            let actual = if python_truthy(label) { 1 } else { 0 };
            actual == predicted
        }
        DecisionResult::Choice(choice) => python_str(label) == choice.choice,
        DecisionResult::Score(score) => {
            if score.probabilities.is_empty() {
                return false;
            }
            let mut best = 0usize;
            let mut best_value = f64::NEG_INFINITY;
            for (index, value) in score.probabilities.values().enumerate() {
                if index == 0 || *value > best_value {
                    best_value = *value;
                    best = index;
                }
            }
            match python_int(label) {
                Some(value) => value == best as i64,
                None => false,
            }
        }
    }
}

/// 查询向量到每个示例的余弦距离（`0` 为完全一致；参考 `cosine_distances`）。
///
/// 与参考一致在 float32 下计算；查询向量为零时全部距离为 `1.0`。
/// 查询维度与示例维度不一致时报 `INTERNAL`（结构不一致，不静默）。
pub fn cosine_distances(
    query: &[f32],
    examples: &[Vec<f32>],
) -> Result<Vec<f64>, GscDecisionError> {
    if examples.is_empty() {
        return Ok(Vec::new());
    }
    for row in examples {
        if row.len() != query.len() {
            return Err(dim_mismatch(query.len(), row.len()));
        }
    }
    let query_norm = query.iter().map(|value| value * value).sum::<f32>().sqrt();
    if query_norm == 0.0 {
        return Ok(vec![1.0; examples.len()]);
    }
    let mut distances = Vec::with_capacity(examples.len());
    for row in examples {
        let row_norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
        let dot = row
            .iter()
            .zip(query.iter())
            .map(|(left, right)| left * right)
            .sum::<f32>();
        let denom = row_norm.max(1e-12) * query_norm;
        let similarity = dot / denom;
        let distance = (1.0f32 - similarity).clamp(0.0, 2.0);
        distances.push(distance as f64);
    }
    Ok(distances)
}

/// 按距离升序取最近的示例，输出 `{question, correct, distance}` 条目
/// （参考 `rank_neighbors`；Tie 保持示例原始顺序，与 Python 稳定排序一致）。
pub fn rank_neighbors(
    query: &[f32],
    examples: &[Vec<f32>],
    labels: &[Value],
    result: &DecisionResult,
    name: &str,
    limit: usize,
) -> Result<Vec<Value>, GscDecisionError> {
    if limit == 0 || labels.is_empty() {
        return Ok(Vec::new());
    }
    if labels.len() > examples.len() {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "neighbor labels ({}) exceed example rows ({})",
                labels.len(),
                examples.len()
            ),
        ));
    }
    let distances = cosine_distances(query, &examples[..labels.len()])?;
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_by(|left, right| {
        distances[*left]
            .partial_cmp(&distances[*right])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(limit);
    Ok(order
        .into_iter()
        .map(|index| {
            let mut map = Map::new();
            map.insert("question".to_string(), Value::String(name.to_string()));
            map.insert(
                "correct".to_string(),
                Value::Bool(neighbor_matches(result, &labels[index])),
            );
            map.insert(
                "distance".to_string(),
                json_f64(round_to(distances[index], 6)),
            );
            Value::Object(map)
        })
        .collect())
}

/// 组装每个问题的解释条目（参考 `DecisionService.explain`）。
///
/// 返回 `原始问题名 -> {options, neighbors?, calibration{ece, temperature, threshold}}`；
/// 路由命中的目标问题把同一解释写给所有别名。`neighbors` 仅在 `neighbors > 0`
/// 且存在示例来源时出现；`calibration` 保留显式 `null`。
pub fn explain(request: &ExplainRequest<'_>) -> Result<IndexMap<String, Value>, GscDecisionError> {
    let mut explanations: IndexMap<String, Value> = IndexMap::new();
    if request.questions.is_empty() || request.decisions.is_empty() {
        return Ok(explanations);
    }
    let limit = request.neighbors.min(EXPLAIN_MAX_NEIGHBORS);
    let mut by_target: IndexMap<String, Vec<String>> = IndexMap::new();
    for (original, target) in request.transfers {
        by_target
            .entry(target.clone())
            .or_default()
            .push(original.clone());
    }
    for (index, (name, _spec)) in request.routed.iter().enumerate() {
        let originals: Vec<String> = by_target
            .get(name)
            .cloned()
            .unwrap_or_else(|| vec![name.clone()]);
        let Some(result) = originals
            .iter()
            .find_map(|original| request.decisions.get(original))
        else {
            continue;
        };
        let mut entry = Map::new();
        entry.insert("options".to_string(), Value::Array(option_scores(result)));
        if limit > 0 {
            if let Some(source) = request.neighbor_sources.get(name) {
                let feature = request.features.get(index).ok_or_else(|| {
                    GscDecisionError::new(
                        ErrorCode::Internal,
                        format!(
                            "explain features rows ({}) do not cover routed question {:?}",
                            request.features.len(),
                            name
                        ),
                    )
                })?;
                let neighbors = rank_neighbors(
                    feature,
                    &source.features,
                    &source.labels,
                    result,
                    name,
                    limit,
                )?;
                entry.insert("neighbors".to_string(), Value::Array(neighbors));
            }
        }
        let mut calibration = Map::new();
        let ece = request
            .metadata
            .and_then(|metadata| pack_ece(metadata, name));
        calibration.insert("ece".to_string(), ece.map(json_f64).unwrap_or(Value::Null));
        calibration.insert(
            "temperature".to_string(),
            request
                .temperatures
                .get(name)
                .copied()
                .map(json_f64)
                .unwrap_or(Value::Null),
        );
        calibration.insert(
            "threshold".to_string(),
            request.threshold.map(json_f64).unwrap_or(Value::Null),
        );
        entry.insert("calibration".to_string(), Value::Object(calibration));
        let entry_value = Value::Object(entry);
        for original in originals {
            if request.decisions.contains_key(&original) {
                explanations.insert(original, entry_value.clone());
            }
        }
    }
    Ok(explanations)
}

/// 问题 ECE：依次查 `val`、`test`、`train` 分段；无有效指标返回 `None`
/// （参考 `DecisionService._pack_ece`）。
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
        if let Some(value) = entry.get("ece").and_then(Value::as_f64) {
            if value.is_finite() {
                return Some(value);
            }
        }
    }
    None
}

/// 标注示例数：取 `feedback.n`，其次 `dataset.n`（参考 `DecisionService._pack_examples`）。
pub fn pack_examples(metadata: &Value) -> Option<u64> {
    for section in ["feedback", "dataset"] {
        if let Some(value) = metadata
            .get(section)
            .and_then(Value::as_object)
            .and_then(|object| object.get("n"))
        {
            if let Some(count) = value.as_u64() {
                return Some(count);
            }
        }
    }
    None
}

/// 包硬门结论：缺 `accepted` 字段时为 `"unknown"`，不臆造 `"ok"`
/// （参考 `DecisionService._pack_gate`）。
pub fn pack_gate(metadata: &Value) -> &'static str {
    let Some(gate) = metadata.get("gate").and_then(Value::as_object) else {
        return "unknown";
    };
    match gate.get("accepted") {
        Some(Value::Bool(true)) => "ok",
        Some(Value::Bool(false)) => "rejected",
        _ => "unknown",
    }
}

fn dim_mismatch(query: usize, row: usize) -> GscDecisionError {
    GscDecisionError::new(
        ErrorCode::Internal,
        format!("neighbor feature dim {row} does not match query dim {query}"),
    )
}

fn json_f64(value: f64) -> Value {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

/// Python `round(value, 6)` 的十进制最近偶数舍入（经正确舍入的十进制格式化）。
fn round_to(value: f64, digits: usize) -> f64 {
    let rendered = format!("{value:.digits$}");
    rendered.parse::<f64>().unwrap_or(value)
}

/// Python `bool(label)` 的 JSON 值语义。
fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|v| v != 0.0).unwrap_or(true),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python `str(label)` 对标量 JSON 值的结果（容器走紧凑 JSON，近似 repr）。
fn python_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        Value::Array(_) | Value::Object(_) => serde_json::to_string(value).unwrap_or_default(),
    }
}

/// Python `int(label)` 的失败安全语义：失败返回 `None`（对应 `except (TypeError, ValueError)`）。
fn python_int(value: &Value) -> Option<i64> {
    match value {
        Value::Null => None,
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                return Some(int);
            }
            if let Some(uint) = number.as_u64() {
                return i64::try_from(uint).ok();
            }
            number.as_f64().map(|float| float.trunc() as i64)
        }
        Value::String(text) => parse_python_int(text),
        Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python `int(str)`：去空白、可选符号、十进制数字（允许数字间下划线）。
fn parse_python_int(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (sign, digits) = match trimmed.as_bytes()[0] {
        b'+' => (1i64, &trimmed[1..]),
        b'-' => (-1i64, &trimmed[1..]),
        _ => (1i64, trimmed),
    };
    if digits.is_empty() || digits.starts_with('_') || digits.ends_with('_') {
        return None;
    }
    let mut value: i64 = 0;
    let mut previous_underscore = false;
    for character in digits.chars() {
        if character == '_' {
            if previous_underscore {
                return None;
            }
            previous_underscore = true;
            continue;
        }
        previous_underscore = false;
        let digit = character.to_digit(10)?;
        value = value.checked_mul(10)?.checked_add(i64::from(digit))?;
    }
    Some(sign * value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ChoiceResult, NoulResult, ScoreResult};
    use serde_json::json;

    fn noul(value: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult::new(value).expect("valid noul"))
    }

    fn choice(probs: &[(&str, f64)], choice: &str) -> DecisionResult {
        let mut map = IndexMap::new();
        for (name, value) in probs {
            map.insert((*name).to_string(), *value);
        }
        let options: Vec<String> = map.keys().cloned().collect();
        DecisionResult::Choice(ChoiceResult::new(choice, map, &options).expect("valid choice"))
    }

    fn score(levels: &[&str], probs: &[f64]) -> DecisionResult {
        let mut map = IndexMap::new();
        for (level, value) in levels.iter().zip(probs.iter()) {
            map.insert((*level).to_string(), *value);
        }
        let level_list: Vec<String> = levels.iter().map(|s| (*s).to_string()).collect();
        DecisionResult::Score(ScoreResult::new(&level_list, map).expect("valid score"))
    }

    fn question_spec() -> QuestionSpec {
        QuestionSpec::Noul {
            instructions: "ok?".to_string(),
            criteria: None,
        }
    }

    #[test]
    fn option_scores_match_reference_shapes() {
        assert_eq!(
            option_scores(&noul(0.75)),
            vec![
                json!({"label": "yes", "score": 0.75}),
                json!({"label": "no", "score": 0.25}),
            ]
        );
        let choice_scores = option_scores(&choice(&[("a", 0.7), ("b", 0.3)], "a"));
        assert_eq!(
            choice_scores,
            vec![
                json!({"label": "a", "score": 0.7}),
                json!({"label": "b", "score": 0.3}),
            ]
        );
        let score_scores = option_scores(&score(&["low", "high"], &[0.2, 0.8]));
        assert_eq!(score_scores[1], json!({"label": "high", "score": 0.8}));
    }

    #[test]
    fn neighbor_matches_covers_all_three_kinds() {
        // noul: bool(label) 与预测类一致。
        assert!(neighbor_matches(&noul(0.8), &json!(true)));
        assert!(!neighbor_matches(&noul(0.8), &json!(0)));
        assert!(neighbor_matches(&noul(0.2), &json!(0)));
        assert!(!neighbor_matches(&noul(0.2), &json!("x")));
        // choice: str(label) == choice。
        assert!(neighbor_matches(
            &choice(&[("a", 0.6), ("b", 0.4)], "a"),
            &json!("a")
        ));
        assert!(!neighbor_matches(
            &choice(&[("a", 0.6), ("b", 0.4)], "a"),
            &json!("b")
        ));
        // score: int(label) == argmax（首个最大项）。
        let result = score(&["low", "mid", "high"], &[0.1, 0.5, 0.4]);
        assert!(neighbor_matches(&result, &json!(1)));
        assert!(neighbor_matches(&result, &json!("1")));
        assert!(neighbor_matches(&result, &json!(1.9)));
        assert!(!neighbor_matches(&result, &json!(0)));
        assert!(!neighbor_matches(&result, &json!("x")));
        assert!(!neighbor_matches(&result, &json!(null)));
    }

    #[test]
    fn cosine_distances_handles_zero_query_and_identity() {
        assert_eq!(
            cosine_distances(&[1.0, 0.0], &[]).expect("empty"),
            Vec::<f64>::new()
        );
        let zero =
            cosine_distances(&[0.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]]).expect("zero query");
        assert_eq!(zero, vec![1.0, 1.0]);
        let distances = cosine_distances(
            &[1.0, 0.0],
            &[vec![1.0, 0.0], vec![0.0, 1.0], vec![-1.0, 0.0]],
        )
        .expect("distances");
        assert!((distances[0] - 0.0).abs() < 1e-6);
        assert!((distances[1] - 1.0).abs() < 1e-6);
        assert!((distances[2] - 2.0).abs() < 1e-6);
        let err = cosine_distances(&[1.0, 0.0], &[vec![1.0, 0.0, 0.0]]).expect_err("dim mismatch");
        assert_eq!(err.code, ErrorCode::Internal);
    }

    #[test]
    fn rank_neighbors_sorts_limits_and_rounds() {
        let examples = vec![
            vec![0.0, 1.0], // distance 1.0
            vec![1.0, 0.0], // distance 0.0
            vec![1.0, 1.0], // distance ~0.292893
        ];
        let labels = vec![json!(1), json!(1), json!(0)];
        let result = noul(0.9);
        let ranked =
            rank_neighbors(&[1.0, 0.0], &examples, &labels, &result, "q", 2).expect("neighbors");
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0]["question"], json!("q"));
        assert_eq!(ranked[0]["correct"], json!(true));
        assert_eq!(ranked[0]["distance"], json!(0.0));
        assert_eq!(ranked[1]["correct"], json!(false));
        assert_eq!(ranked[1]["distance"], json!(0.292893));
        assert!(
            rank_neighbors(&[1.0, 0.0], &examples, &labels, &result, "q", 0)
                .expect("zero limit")
                .is_empty()
        );
        assert!(rank_neighbors(&[1.0, 0.0], &examples, &[], &result, "q", 3)
            .expect("no labels")
            .is_empty());
    }

    #[test]
    fn explain_builds_payload_with_metadata_transfers_and_neighbors() {
        let mut original = IndexMap::new();
        original.insert("orig".to_string(), question_spec());
        let mut routed = IndexMap::new();
        routed.insert("known".to_string(), question_spec());
        let mut transfers = IndexMap::new();
        transfers.insert("orig".to_string(), "known".to_string());
        let mut decisions = IndexMap::new();
        decisions.insert("orig".to_string(), noul(0.8));
        let features = vec![vec![1.0f32, 0.0]];
        let mut temperatures = IndexMap::new();
        temperatures.insert("known".to_string(), 1.25);
        let metadata = json!({
            "metrics": {"val": {"questions": {"known": {"ece": 0.05}}}}
        });
        let source = NeighborSource {
            features: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            labels: vec![json!(1), json!(0)],
        };
        let mut neighbor_sources = HashMap::new();
        neighbor_sources.insert("known".to_string(), source);
        let request = ExplainRequest {
            questions: &original,
            decisions: &decisions,
            routed: &routed,
            transfers: &transfers,
            features: &features,
            temperatures: &temperatures,
            metadata: Some(&metadata),
            threshold: Some(0.6),
            neighbors: 5,
            neighbor_sources: &neighbor_sources,
        };
        let payload = explain(&request).expect("explain payload");
        assert_eq!(payload.len(), 1);
        let entry = payload.get("orig").expect("transferred entry");
        assert_eq!(entry["options"][0]["label"], json!("yes"));
        assert_eq!(entry["options"][1]["label"], json!("no"));
        assert!((entry["options"][1]["score"].as_f64().unwrap() - 0.2).abs() < 1e-12);
        let neighbors = entry["neighbors"].as_array().expect("neighbors array");
        assert_eq!(neighbors.len(), 2);
        assert_eq!(neighbors[0]["correct"], json!(true));
        assert_eq!(entry["calibration"]["ece"], json!(0.05));
        assert_eq!(entry["calibration"]["temperature"], json!(1.25));
        assert_eq!(entry["calibration"]["threshold"], json!(0.6));
    }

    #[test]
    fn explain_omits_neighbors_when_limit_zero_or_no_source() {
        let mut questions = IndexMap::new();
        questions.insert("q".to_string(), question_spec());
        let mut decisions = IndexMap::new();
        decisions.insert("q".to_string(), noul(0.9));
        let transfers = IndexMap::new();
        let features = vec![vec![1.0f32]];
        let temperatures = IndexMap::new();
        let no_sources: HashMap<String, NeighborSource> = HashMap::new();
        let request = ExplainRequest {
            questions: &questions,
            decisions: &decisions,
            routed: &questions,
            transfers: &transfers,
            features: &features,
            temperatures: &temperatures,
            metadata: None,
            threshold: None,
            neighbors: 0,
            neighbor_sources: &no_sources,
        };
        let payload = explain(&request).expect("payload");
        let entry = &payload["q"];
        assert!(entry.get("neighbors").is_none());
        assert_eq!(entry["calibration"]["ece"], Value::Null);
        assert_eq!(entry["calibration"]["temperature"], Value::Null);
        assert_eq!(entry["calibration"]["threshold"], Value::Null);

        // limit 大于 0 但无来源：仍无 neighbors 字段。
        let with_limit = ExplainRequest {
            neighbors: 5,
            ..ExplainRequest {
                questions: &questions,
                decisions: &decisions,
                routed: &questions,
                transfers: &transfers,
                features: &features,
                temperatures: &temperatures,
                metadata: None,
                threshold: None,
                neighbors: 5,
                neighbor_sources: &no_sources,
            }
        };
        let payload = explain(&with_limit).expect("payload");
        assert!(payload["q"].get("neighbors").is_none());
    }

    #[test]
    fn explain_returns_empty_for_missing_inputs() {
        let questions: IndexMap<String, QuestionSpec> = IndexMap::new();
        let decisions: IndexMap<String, DecisionResult> = IndexMap::new();
        let transfers = IndexMap::new();
        let features: Vec<Vec<f32>> = Vec::new();
        let temperatures = IndexMap::new();
        let no_sources: HashMap<String, NeighborSource> = HashMap::new();
        let request = ExplainRequest {
            questions: &questions,
            decisions: &decisions,
            routed: &questions,
            transfers: &transfers,
            features: &features,
            temperatures: &temperatures,
            metadata: None,
            threshold: None,
            neighbors: 5,
            neighbor_sources: &no_sources,
        };
        assert!(explain(&request).expect("empty").is_empty());
    }

    #[test]
    fn metadata_helpers_match_reference_precedence() {
        let metadata = json!({
            "feedback": {"n": 12},
            "dataset": {"n": 30},
            "gate": {"accepted": true},
            "metrics": {
                "test": {"questions": {"q": {"ece": 0.2}}},
                "train": {"questions": {"q": {"ece": 0.3}}}
            }
        });
        assert_eq!(pack_examples(&metadata), Some(12));
        assert_eq!(pack_gate(&metadata), "ok");
        assert_eq!(pack_ece(&metadata, "q"), Some(0.2));
        let no_val = json!({"dataset": {"n": 4}, "gate": {"accepted": false}});
        assert_eq!(pack_examples(&no_val), Some(4));
        assert_eq!(pack_gate(&no_val), "rejected");
        let unknown = json!({});
        assert_eq!(pack_examples(&unknown), None);
        assert_eq!(pack_gate(&unknown), "unknown");
        assert_eq!(pack_ece(&unknown, "q"), None);
        let invalid_ece = json!({"metrics": {"val": {"questions": {"q": {"ece": "n/a"}}}}});
        assert_eq!(pack_ece(&invalid_ece, "q"), None);
    }
}
