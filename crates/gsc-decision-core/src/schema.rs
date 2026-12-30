//! 类型化决策结果、概率分布校验与 schema 版本兼容。
//!
//! 契约锚：REQ-SCHEMA-TYPES-1、REQ-SCHEMA-VERSION-2、TEST-UNIT-SCHEMA-1、
//! TEST-UNIT-VERSION-1。行为真源：`~/code/tools/decision-cascade` v1.16.4
//! 的 `src/schemas.py` 与 `src/versioning.py`。

use std::collections::BTreeSet;

use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// 决策结果 schema 版本（REQ-SCHEMA-VERSION-2-AC01）。
pub const SCHEMA_VERSION: &str = "1";

/// 头 checkpoint 的 schema 版本（REQ-SCHEMA-VERSION-2-AC02）。
pub const CHECKPOINT_VERSION: &str = "1";

/// 概率分布之和的容差（REQ-SCHEMA-TYPES-1-AC01）。
pub const PROBABILITY_SUM_TOLERANCE: f64 = 1e-6;

/// schema 校验/版本解析错误。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SchemaError {
    #[error("probability weights must not be empty")]
    EmptyProbabilities,
    #[error("probability weights must be non-negative")]
    NegativeWeight,
    #[error("probability values must be finite")]
    NonFinite,
    #[error("probability weights must have a positive sum")]
    NonPositiveSum,
    #[error("noul must be in [0.0, 1.0], got {0}")]
    NoulOutOfRange(f64),
    #[error("probabilities keys must match the option set exactly")]
    KeysMismatch,
    #[error("probabilities must be non-negative")]
    NegativeProbability,
    #[error("probabilities must sum to 1.0, got {0}")]
    ProbabilitySumOff(f64),
    #[error("choice must be one of probability keys")]
    ChoiceNotInKeys,
    #[error("version must not be empty")]
    EmptyVersion,
    #[error("malformed version '{0}'; expected '<major>[.<minor>]'")]
    MalformedVersion(String),
    #[error("unsupported checkpoint schema_version '{0}'; this build understands major {1}")]
    IncompatibleCheckpointVersion(String, u64),
}

/// 校验 noul 概率（0 ≤ p ≤ 1，NaN/无穷拒绝）。
pub fn validate_noul(noul: f64) -> Result<f64, SchemaError> {
    if !(0.0..=1.0).contains(&noul) {
        return Err(SchemaError::NoulOutOfRange(noul));
    }
    Ok(noul)
}

/// noul 置信度：`|2p - 1|`。
pub fn confidence_noul(noul: f64) -> f64 {
    (2.0 * noul - 1.0).abs()
}

/// 分布置信度：最大概率（空分布或非有限值报错）。
pub fn confidence_max(probabilities: &IndexMap<String, f64>) -> Result<f64, SchemaError> {
    if probabilities.is_empty() {
        return Err(SchemaError::EmptyProbabilities);
    }
    let mut best = f64::NEG_INFINITY;
    for value in probabilities.values().copied() {
        if !value.is_finite() {
            return Err(SchemaError::NonFinite);
        }
        if value > best {
            best = value;
        }
    }
    Ok(best)
}

/// 按总和归一化概率权重，保持插入顺序。
///
/// 空字典、非有限值、负值、总和 ≤ 0 均报错（与 `src/schemas.py` 对齐，
/// 并额外拒绝非有限值以 fail-closed）。
pub fn normalize_probabilities(
    weights: &IndexMap<String, f64>,
) -> Result<IndexMap<String, f64>, SchemaError> {
    if weights.is_empty() {
        return Err(SchemaError::EmptyProbabilities);
    }
    let mut total = 0.0_f64;
    for value in weights.values().copied() {
        if !value.is_finite() {
            return Err(SchemaError::NonFinite);
        }
        if value < 0.0 {
            return Err(SchemaError::NegativeWeight);
        }
        total += value;
    }
    if total <= 0.0 {
        return Err(SchemaError::NonPositiveSum);
    }
    let mut normalized = IndexMap::with_capacity(weights.len());
    for (key, value) in weights.iter() {
        normalized.insert(key.clone(), value / total);
    }
    Ok(normalized)
}

/// 校验概率分布：键集 == 选项/等级集合、非负、有限、和 1±1e-6。
pub fn validate_distribution(
    probabilities: &IndexMap<String, f64>,
    options: &[String],
) -> Result<(), SchemaError> {
    let option_set: BTreeSet<&str> = options.iter().map(String::as_str).collect();
    let probability_set: BTreeSet<&str> = probabilities.keys().map(String::as_str).collect();
    if option_set != probability_set {
        return Err(SchemaError::KeysMismatch);
    }
    let mut total = 0.0_f64;
    for value in probabilities.values().copied() {
        if !value.is_finite() {
            return Err(SchemaError::NonFinite);
        }
        if value < 0.0 {
            return Err(SchemaError::NegativeProbability);
        }
        total += value;
    }
    if (total - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
        return Err(SchemaError::ProbabilitySumOff(total));
    }
    Ok(())
}

#[allow(clippy::ptr_arg)]
fn serialize_noul_kind<S>(value: &String, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serialize_kind(value, "noul", serializer)
}

fn deserialize_noul_kind<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_kind(deserializer, "noul")
}

#[allow(clippy::ptr_arg)]
fn serialize_choice_kind<S>(value: &String, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serialize_kind(value, "choice", serializer)
}

fn deserialize_choice_kind<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_kind(deserializer, "choice")
}

#[allow(clippy::ptr_arg)]
fn serialize_score_kind<S>(value: &String, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serialize_kind(value, "score", serializer)
}

fn deserialize_score_kind<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_kind(deserializer, "score")
}

fn serialize_kind<S>(value: &str, expected: &'static str, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    if value != expected {
        return Err(serde::ser::Error::custom(format!(
            "result type must be '{expected}', got '{value}'"
        )));
    }
    serializer.serialize_str(expected)
}

fn deserialize_kind<'de, D>(deserializer: D, expected: &'static str) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if value != expected {
        return Err(serde::de::Error::custom(format!(
            "expected type '{expected}', got '{value}'"
        )));
    }
    Ok(value)
}

/// 二值 Noul 决策结果。
///
/// JSON 形状：`{"type":"noul","noul":f64,"confidence":f64}`。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoulResult {
    #[serde(
        rename = "type",
        serialize_with = "serialize_noul_kind",
        deserialize_with = "deserialize_noul_kind"
    )]
    pub r#type: String,
    pub noul: f64,
    pub confidence: f64,
}

impl NoulResult {
    /// 由概率构造：校验 `[0,1]`，`confidence = |2p - 1|`。
    pub fn new(noul: f64) -> Result<Self, SchemaError> {
        let validated = validate_noul(noul)?;
        Ok(Self {
            r#type: "noul".to_string(),
            noul: validated,
            confidence: confidence_noul(validated),
        })
    }
}

/// 多选一决策结果。
///
/// JSON 形状：`{"type":"choice","choice":str,"probabilities":{...},"confidence":f64}`。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChoiceResult {
    #[serde(
        rename = "type",
        serialize_with = "serialize_choice_kind",
        deserialize_with = "deserialize_choice_kind"
    )]
    pub r#type: String,
    pub choice: String,
    pub probabilities: IndexMap<String, f64>,
    pub confidence: f64,
}

impl ChoiceResult {
    /// 由显式选择与分布构造：校验键集/非负/和、choice ∈ 键集，`confidence=max`。
    ///
    /// `probabilities` 的插入顺序即序列化顺序（调用方负责按选项顺序填入）。
    pub fn new(
        choice: impl Into<String>,
        probabilities: IndexMap<String, f64>,
        options: &[String],
    ) -> Result<Self, SchemaError> {
        let choice = choice.into();
        validate_distribution(&probabilities, options)?;
        if !probabilities.contains_key(&choice) {
            return Err(SchemaError::ChoiceNotInKeys);
        }
        let confidence = confidence_max(&probabilities)?;
        Ok(Self {
            r#type: "choice".to_string(),
            choice,
            probabilities,
            confidence,
        })
    }
}

/// 等级评分结果。
///
/// JSON 形状：`{"type":"score","score":f64,"probabilities":{...},"confidence":f64,"legend":[...]}`。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoreResult {
    #[serde(
        rename = "type",
        serialize_with = "serialize_score_kind",
        deserialize_with = "deserialize_score_kind"
    )]
    pub r#type: String,
    pub score: f64,
    pub probabilities: IndexMap<String, f64>,
    pub confidence: f64,
    pub legend: Vec<String>,
}

impl ScoreResult {
    /// 由等级与分布构造：校验键集/非负/和，`score = Σ i·p_i`，`confidence=max`，
    /// `legend = levels`。
    pub fn new(
        levels: &[String],
        probabilities: IndexMap<String, f64>,
    ) -> Result<Self, SchemaError> {
        validate_distribution(&probabilities, levels)?;
        let mut score = 0.0_f64;
        for (index, level) in levels.iter().enumerate() {
            let probability = probabilities
                .get(level)
                .copied()
                .ok_or(SchemaError::KeysMismatch)?;
            score += (index as f64) * probability;
        }
        let confidence = confidence_max(&probabilities)?;
        Ok(Self {
            r#type: "score".to_string(),
            score,
            probabilities,
            confidence,
            legend: levels.to_vec(),
        })
    }
}

/// 按 `type` 判别的决策结果联合。
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionResult {
    Noul(NoulResult),
    Choice(ChoiceResult),
    Score(ScoreResult),
}

impl DecisionResult {
    /// 判别键字符串：`"noul"` / `"choice"` / `"score"`。
    pub fn kind(&self) -> &'static str {
        match self {
            DecisionResult::Noul(_) => "noul",
            DecisionResult::Choice(_) => "choice",
            DecisionResult::Score(_) => "score",
        }
    }

    /// 结果置信度。
    pub fn confidence(&self) -> f64 {
        match self {
            DecisionResult::Noul(result) => result.confidence,
            DecisionResult::Choice(result) => result.confidence,
            DecisionResult::Score(result) => result.confidence,
        }
    }
}

impl Serialize for DecisionResult {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            DecisionResult::Noul(result) => result.serialize(serializer),
            DecisionResult::Choice(result) => result.serialize(serializer),
            DecisionResult::Score(result) => result.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for DecisionResult {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| serde::de::Error::custom("decision result requires string 'type'"))?;
        match kind.as_str() {
            "noul" => NoulResult::deserialize(value)
                .map(DecisionResult::Noul)
                .map_err(serde::de::Error::custom),
            "choice" => ChoiceResult::deserialize(value)
                .map(DecisionResult::Choice)
                .map_err(serde::de::Error::custom),
            "score" => ScoreResult::deserialize(value)
                .map(DecisionResult::Score)
                .map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "unknown decision result type '{other}'"
            ))),
        }
    }
}

/// 解析 `"<major>[.<minor>]"` 版本字符串（对应 `src/versioning.py::parse_version`）。
pub fn parse_version(version: &str) -> Result<(u64, u64), SchemaError> {
    let text = version.trim();
    if text.is_empty() {
        return Err(SchemaError::EmptyVersion);
    }
    let parts: Vec<&str> = text.split('.').collect();
    if parts.len() > 2 {
        return Err(SchemaError::MalformedVersion(version.to_string()));
    }
    let mut parsed = [0_u64; 2];
    for (index, part) in parts.iter().enumerate() {
        if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(SchemaError::MalformedVersion(version.to_string()));
        }
        parsed[index] = part
            .parse::<u64>()
            .map_err(|_| SchemaError::MalformedVersion(version.to_string()))?;
    }
    Ok((parsed[0], parsed[1]))
}

/// 版本主号 `major`。
pub fn version_major(version: &str) -> Result<u64, SchemaError> {
    parse_version(version).map(|(major, _)| major)
}

/// 版本兼容判定：`actual=None` 视为 legacy 兼容；解析失败视为不兼容；
/// major 相同兼容（REQ-SCHEMA-VERSION-2-AC01）。
pub fn is_compatible(expected: &str, actual: Option<&str>) -> bool {
    let Some(actual) = actual else {
        return true;
    };
    match (parse_version(expected), parse_version(actual)) {
        (Ok((expected_major, _)), Ok((actual_major, _))) => expected_major == actual_major,
        _ => false,
    }
}

/// 当前 [`SCHEMA_VERSION`] 的兼容判定便捷封装。
pub fn is_compatible_with_schema(actual: Option<&str>) -> bool {
    is_compatible(SCHEMA_VERSION, actual)
}

/// checkpoint payload 迁移：缺 `schema_version`（或为 null）补 `"1"`；
/// 不兼容 major 报错（REQ-SCHEMA-VERSION-2-AC02）。
///
/// 返回新 map，不修改入参。
pub fn migrate_checkpoint(payload: &Map<String, Value>) -> Result<Map<String, Value>, SchemaError> {
    let mut migrated = payload.clone();
    match payload.get("schema_version") {
        None | Some(Value::Null) => {
            migrated.insert(
                "schema_version".to_string(),
                Value::String(CHECKPOINT_VERSION.to_string()),
            );
            Ok(migrated)
        }
        Some(value) => {
            let actual = match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            if !is_compatible(CHECKPOINT_VERSION, Some(&actual)) {
                let major = version_major(CHECKPOINT_VERSION)?;
                return Err(SchemaError::IncompatibleCheckpointVersion(actual, major));
            }
            Ok(migrated)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn map_of(pairs: &[(&str, f64)]) -> IndexMap<String, f64> {
        let mut map = IndexMap::new();
        for (key, value) in pairs {
            map.insert((*key).to_string(), *value);
        }
        map
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn schema_version_is_one() {
        assert_eq!(SCHEMA_VERSION, "1");
        assert_eq!(CHECKPOINT_VERSION, "1");
        assert_eq!(PROBABILITY_SUM_TOLERANCE, 1e-6);
    }

    #[test]
    fn validate_noul_bounds() {
        assert_eq!(validate_noul(0.0), Ok(0.0));
        assert_eq!(validate_noul(0.5), Ok(0.5));
        assert_eq!(validate_noul(1.0), Ok(1.0));
        assert!(matches!(
            validate_noul(-0.01),
            Err(SchemaError::NoulOutOfRange(_))
        ));
        assert!(matches!(
            validate_noul(1.01),
            Err(SchemaError::NoulOutOfRange(_))
        ));
    }

    #[test]
    fn validate_noul_rejects_nan_and_infinity() {
        assert!(matches!(
            validate_noul(f64::NAN),
            Err(SchemaError::NoulOutOfRange(_))
        ));
        assert!(matches!(
            validate_noul(f64::INFINITY),
            Err(SchemaError::NoulOutOfRange(_))
        ));
        assert!(matches!(
            validate_noul(f64::NEG_INFINITY),
            Err(SchemaError::NoulOutOfRange(_))
        ));
    }

    #[test]
    fn confidence_noul_edges() {
        assert_eq!(confidence_noul(0.5), 0.0);
        assert_eq!(confidence_noul(1.0), 1.0);
        assert_eq!(confidence_noul(0.0), 1.0);
        assert!((confidence_noul(0.75) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn confidence_max_returns_largest_and_rejects_empty() {
        let map = map_of(&[("a", 0.8), ("b", 0.2)]);
        assert_eq!(confidence_max(&map), Ok(0.8));
        assert_eq!(
            confidence_max(&IndexMap::new()),
            Err(SchemaError::EmptyProbabilities)
        );
        let nan_map = map_of(&[("a", f64::NAN), ("b", 0.2)]);
        assert_eq!(confidence_max(&nan_map), Err(SchemaError::NonFinite));
    }

    #[test]
    fn normalize_sums_to_one_and_preserves_order() {
        let raw = map_of(&[("a", 2.0), ("b", 1.0)]);
        let dist = normalize_probabilities(&raw).expect("normalize");
        let total: f64 = dist.values().sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert!(dist["a"] > dist["b"]);
        assert!(dist["a"] > 0.0 && dist["b"] > 0.0);
        assert_eq!(
            dist.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["a", "b"]
        );
        // 原始权重不被修改（返回新 map）。
        assert_eq!(raw["a"], 2.0);
    }

    #[test]
    fn normalize_rejects_empty_negative_zero_and_non_finite() {
        assert_eq!(
            normalize_probabilities(&IndexMap::new()),
            Err(SchemaError::EmptyProbabilities)
        );
        let negative = map_of(&[("a", 1.0), ("b", -0.1)]);
        assert_eq!(
            normalize_probabilities(&negative),
            Err(SchemaError::NegativeWeight)
        );
        let zero = map_of(&[("a", 0.0)]);
        assert_eq!(
            normalize_probabilities(&zero),
            Err(SchemaError::NonPositiveSum)
        );
        let non_finite = map_of(&[("a", f64::INFINITY), ("b", 1.0)]);
        assert_eq!(
            normalize_probabilities(&non_finite),
            Err(SchemaError::NonFinite)
        );
        let nan = map_of(&[("a", f64::NAN), ("b", 1.0)]);
        assert_eq!(normalize_probabilities(&nan), Err(SchemaError::NonFinite));
    }

    #[test]
    fn validate_distribution_accepts_proper_form() {
        let dist = map_of(&[("a", 0.4), ("b", 0.4), ("c", 0.2)]);
        let options = strings(&["a", "b", "c"]);
        assert_eq!(validate_distribution(&dist, &options), Ok(()));
        // 容差边界内通过：0.333333 与 0.333333 与 0.333334 之和为 1。
        let boundary = map_of(&[("a", 0.333333), ("b", 0.333333), ("c", 0.333334)]);
        assert_eq!(validate_distribution(&boundary, &options), Ok(()));
    }

    #[test]
    fn validate_distribution_rejects_sum_off() {
        let dist = map_of(&[("a", 0.99), ("b", 0.0)]);
        let options = strings(&["a", "b"]);
        assert!(matches!(
            validate_distribution(&dist, &options),
            Err(SchemaError::ProbabilitySumOff(_))
        ));
    }

    #[test]
    fn validate_distribution_rejects_missing_and_unknown_option() {
        let options = strings(&["a", "b"]);
        let missing = map_of(&[("a", 1.0)]);
        assert_eq!(
            validate_distribution(&missing, &options),
            Err(SchemaError::KeysMismatch)
        );
        let unknown = map_of(&[("a", 1.0), ("c", 0.0)]);
        assert_eq!(
            validate_distribution(&unknown, &options),
            Err(SchemaError::KeysMismatch)
        );
    }

    #[test]
    fn validate_distribution_rejects_negative_and_nan() {
        let options = strings(&["a", "b"]);
        let negative = map_of(&[("a", 1.2), ("b", -0.2)]);
        assert_eq!(
            validate_distribution(&negative, &options),
            Err(SchemaError::NegativeProbability)
        );
        let nan = map_of(&[("a", f64::NAN), ("b", 1.0)]);
        assert_eq!(
            validate_distribution(&nan, &options),
            Err(SchemaError::NonFinite)
        );
        let inf = map_of(&[("a", f64::INFINITY), ("b", 0.0)]);
        assert_eq!(
            validate_distribution(&inf, &options),
            Err(SchemaError::NonFinite)
        );
    }

    #[test]
    fn noul_result_new_and_json_shape() {
        let result = NoulResult::new(0.75).expect("noul");
        assert_eq!(result.r#type, "noul");
        assert_eq!(result.noul, 0.75);
        assert!((result.confidence - 0.5).abs() < 1e-12);
        let value = serde_json::to_string(&result).expect("serialize");
        assert_eq!(value, r#"{"type":"noul","noul":0.75,"confidence":0.5}"#);
        let parsed: NoulResult = serde_json::from_str(&value).expect("deserialize");
        assert_eq!(parsed, result);
    }

    #[test]
    fn noul_result_new_rejects_out_of_range() {
        assert!(matches!(
            NoulResult::new(-0.01),
            Err(SchemaError::NoulOutOfRange(_))
        ));
        assert!(matches!(
            NoulResult::new(1.01),
            Err(SchemaError::NoulOutOfRange(_))
        ));
        assert!(matches!(
            NoulResult::new(f64::NAN),
            Err(SchemaError::NoulOutOfRange(_))
        ));
    }

    #[test]
    fn noul_result_edges_have_full_confidence() {
        let low = NoulResult::new(0.0).expect("noul");
        assert_eq!(low.confidence, 1.0);
        let high = NoulResult::new(1.0).expect("noul");
        assert_eq!(high.confidence, 1.0);
        let middle = NoulResult::new(0.5).expect("noul");
        assert_eq!(middle.confidence, 0.0);
    }

    #[test]
    fn choice_result_new_shape_and_order() {
        let probabilities = map_of(&[("billing", 0.7), ("sales", 0.3)]);
        let options = strings(&["billing", "sales"]);
        let result = ChoiceResult::new("billing", probabilities, &options).expect("choice result");
        assert_eq!(result.r#type, "choice");
        assert_eq!(result.choice, "billing");
        assert_eq!(result.confidence, 0.7);
        assert_eq!(
            result
                .probabilities
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["billing", "sales"]
        );
        let value = serde_json::to_string(&result).expect("serialize");
        assert_eq!(
            value,
            r#"{"type":"choice","choice":"billing","probabilities":{"billing":0.7,"sales":0.3},"confidence":0.7}"#
        );
        let parsed: ChoiceResult = serde_json::from_str(&value).expect("deserialize");
        assert_eq!(parsed, result);
    }

    #[test]
    fn choice_result_new_rejects_invalid_inputs() {
        let options = strings(&["billing", "sales"]);
        let probabilities = map_of(&[("billing", 0.7), ("sales", 0.3)]);
        assert_eq!(
            ChoiceResult::new("other", probabilities.clone(), &options),
            Err(SchemaError::ChoiceNotInKeys)
        );
        let missing = map_of(&[("billing", 1.0)]);
        assert_eq!(
            ChoiceResult::new("billing", missing, &options),
            Err(SchemaError::KeysMismatch)
        );
        let off = map_of(&[("billing", 0.9), ("sales", 0.3)]);
        assert!(matches!(
            ChoiceResult::new("billing", off, &options),
            Err(SchemaError::ProbabilitySumOff(_))
        ));
        let negative = map_of(&[("billing", 1.2), ("sales", -0.2)]);
        assert_eq!(
            ChoiceResult::new("billing", negative, &options),
            Err(SchemaError::NegativeProbability)
        );
    }

    #[test]
    fn score_result_new_computes_expected_score_and_legend() {
        let levels = strings(&["low", "high"]);
        let probabilities = map_of(&[("low", 0.5), ("high", 0.5)]);
        let result = ScoreResult::new(&levels, probabilities).expect("score result");
        assert_eq!(result.r#type, "score");
        assert_eq!(result.score, 0.5);
        assert_eq!(result.confidence, 0.5);
        assert_eq!(result.legend, strings(&["low", "high"]));
        let value = serde_json::to_string(&result).expect("serialize");
        assert_eq!(
            value,
            r#"{"type":"score","score":0.5,"probabilities":{"low":0.5,"high":0.5},"confidence":0.5,"legend":["low","high"]}"#
        );
        let parsed: ScoreResult = serde_json::from_str(&value).expect("deserialize");
        assert_eq!(parsed, result);

        // 3 等级：0*0.2 + 1*0.3 + 2*0.5 = 1.3
        let levels3 = strings(&["a", "b", "c"]);
        let probabilities3 = map_of(&[("a", 0.2), ("b", 0.3), ("c", 0.5)]);
        let result3 = ScoreResult::new(&levels3, probabilities3).expect("score result");
        assert!((result3.score - 1.3).abs() < 1e-12);
        assert_eq!(result3.confidence, 0.5);
        assert_eq!(result3.legend, levels3);
    }

    #[test]
    fn score_result_new_uses_levels_order_for_score() {
        // 概率 map 的插入顺序与 levels 相反，score 仍按 levels 下标计算。
        let levels = strings(&["low", "high"]);
        let probabilities = map_of(&[("high", 0.25), ("low", 0.75)]);
        let result = ScoreResult::new(&levels, probabilities).expect("score result");
        assert!((result.score - 0.25).abs() < 1e-12);
        // 但 probabilities 自身的插入顺序保留。
        assert_eq!(
            result
                .probabilities
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["high", "low"]
        );
    }

    #[test]
    fn score_result_new_rejects_key_mismatch() {
        let levels = strings(&["low", "high"]);
        let probabilities = map_of(&[("low", 1.0)]);
        assert_eq!(
            ScoreResult::new(&levels, probabilities),
            Err(SchemaError::KeysMismatch)
        );
        let probabilities_off = map_of(&[("low", 0.5), ("high", 0.6)]);
        assert!(matches!(
            ScoreResult::new(&levels, probabilities_off),
            Err(SchemaError::ProbabilitySumOff(_))
        ));
    }

    #[test]
    fn decision_result_serialization_shapes() {
        let noul = DecisionResult::Noul(NoulResult::new(0.75).expect("noul"));
        assert_eq!(noul.kind(), "noul");
        assert!((noul.confidence() - 0.5).abs() < 1e-12);
        assert_eq!(
            serde_json::to_string(&noul).expect("serialize"),
            r#"{"type":"noul","noul":0.75,"confidence":0.5}"#
        );

        let choice = DecisionResult::Choice(
            ChoiceResult::new(
                "billing",
                map_of(&[("billing", 0.7), ("sales", 0.3)]),
                &strings(&["billing", "sales"]),
            )
            .expect("choice"),
        );
        assert_eq!(choice.kind(), "choice");
        assert_eq!(choice.confidence(), 0.7);
        assert_eq!(
            serde_json::to_string(&choice).expect("serialize"),
            r#"{"type":"choice","choice":"billing","probabilities":{"billing":0.7,"sales":0.3},"confidence":0.7}"#
        );

        let score = DecisionResult::Score(
            ScoreResult::new(
                &strings(&["low", "high"]),
                map_of(&[("low", 0.5), ("high", 0.5)]),
            )
            .expect("score"),
        );
        assert_eq!(score.kind(), "score");
        assert_eq!(score.confidence(), 0.5);
        assert_eq!(
            serde_json::to_string(&score).expect("serialize"),
            r#"{"type":"score","score":0.5,"probabilities":{"low":0.5,"high":0.5},"confidence":0.5,"legend":["low","high"]}"#
        );
    }

    #[test]
    fn decision_result_roundtrips_and_preserves_probability_order() {
        let cases = [
            DecisionResult::Noul(NoulResult::new(0.25).expect("noul")),
            DecisionResult::Choice(
                ChoiceResult::new(
                    "b",
                    map_of(&[("b", 0.6), ("a", 0.4)]),
                    &strings(&["b", "a"]),
                )
                .expect("choice"),
            ),
            DecisionResult::Score(
                ScoreResult::new(
                    &strings(&["z", "a", "m"]),
                    map_of(&[("z", 0.1), ("a", 0.2), ("m", 0.7)]),
                )
                .expect("score"),
            ),
        ];
        for case in cases {
            let encoded = serde_json::to_string(&case).expect("serialize");
            let decoded: DecisionResult = serde_json::from_str(&encoded).expect("deserialize");
            assert_eq!(decoded.kind(), case.kind());
            if let (DecisionResult::Score(left), DecisionResult::Score(right)) = (&decoded, &case) {
                assert!((left.score - right.score).abs() < 1e-12);
                assert_eq!(left.probabilities, right.probabilities);
                assert_eq!(left.legend, right.legend);
                assert!((left.confidence - right.confidence).abs() < 1e-12);
            } else {
                assert_eq!(decoded, case);
            }
            let reencoded = serde_json::to_string(&decoded).expect("re-serialize");
            assert_eq!(reencoded, encoded);
        }
        let encoded = serde_json::to_string(&DecisionResult::Choice(
            ChoiceResult::new(
                "b",
                map_of(&[("b", 0.6), ("a", 0.4)]),
                &strings(&["b", "a"]),
            )
            .expect("choice"),
        ))
        .expect("serialize");
        assert!(encoded.contains(r#""probabilities":{"b":0.6,"a":0.4}"#));
    }

    #[test]
    fn decision_result_deserialization_rejects_unknown_type() {
        let raw = r#"{"type":"other","noul":0.5,"confidence":0.0}"#;
        let error = serde_json::from_str::<DecisionResult>(raw).expect_err("must reject");
        assert!(error.to_string().contains("unknown decision result type"));
    }

    #[test]
    fn struct_deserialization_rejects_mismatched_type() {
        let raw = r#"{"type":"choice","noul":0.5,"confidence":0.0}"#;
        assert!(serde_json::from_str::<NoulResult>(raw).is_err());
        let raw = r#"{"type":"noul","choice":"a","probabilities":{},"confidence":0.0}"#;
        assert!(serde_json::from_str::<ChoiceResult>(raw).is_err());
        let raw =
            r#"{"type":"choice","score":0.5,"probabilities":{},"confidence":0.0,"legend":[]}"#;
        assert!(serde_json::from_str::<ScoreResult>(raw).is_err());
    }

    #[test]
    fn struct_serialization_rejects_corrupted_type_field() {
        let corrupted = NoulResult {
            r#type: "wrong".to_string(),
            noul: 0.5,
            confidence: 0.0,
        };
        assert!(serde_json::to_string(&corrupted).is_err());
    }

    #[test]
    fn decision_result_deserializes_from_wire_value() {
        let value = json!({
            "type": "choice",
            "choice": "sales",
            "probabilities": {"sales": 0.9, "billing": 0.1},
            "confidence": 0.9
        });
        let parsed: DecisionResult = serde_json::from_value(value).expect("parse choice");
        match parsed {
            DecisionResult::Choice(result) => {
                assert_eq!(result.choice, "sales");
                assert_eq!(
                    result
                        .probabilities
                        .keys()
                        .map(String::as_str)
                        .collect::<Vec<_>>(),
                    vec!["sales", "billing"]
                );
                assert_eq!(result.confidence, 0.9);
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn parse_version_accepts_major_and_minor() {
        assert_eq!(parse_version("1"), Ok((1, 0)));
        assert_eq!(parse_version("2.7"), Ok((2, 7)));
        assert_eq!(parse_version(" 1.4 "), Ok((1, 4)));
        assert_eq!(version_major("1.9"), Ok(1));
    }

    #[test]
    fn parse_version_rejects_malformed() {
        for bad in ["abc", "1.2.3", "1.x", "-1", "1.", ".1"] {
            assert!(
                matches!(parse_version(bad), Err(SchemaError::MalformedVersion(_))),
                "expected malformed version error for {bad:?}"
            );
        }
        assert_eq!(parse_version(""), Err(SchemaError::EmptyVersion));
    }

    #[test]
    fn is_compatible_same_major() {
        assert!(is_compatible("1", Some("1.4")));
        assert!(is_compatible("1.4", Some("1")));
        assert!(is_compatible_with_schema(Some("1.9")));
    }

    #[test]
    fn is_compatible_different_major() {
        assert!(!is_compatible("1", Some("2")));
        assert!(!is_compatible("2", Some("1.9")));
        assert!(!is_compatible_with_schema(Some("2")));
    }

    #[test]
    fn is_compatible_none_is_legacy() {
        assert!(is_compatible("1", None));
        assert!(is_compatible_with_schema(None));
    }

    #[test]
    fn is_compatible_malformed_is_false() {
        assert!(!is_compatible("1", Some("abc")));
        assert!(!is_compatible("abc", Some("1")));
        assert!(!is_compatible("1", Some("")));
    }

    #[test]
    fn migrate_checkpoint_adds_version_to_legacy() {
        let payload = json!({"dim": 4, "questions": {}, "state_dict": {}});
        let map = payload.as_object().expect("object").clone();
        let migrated = migrate_checkpoint(&map).expect("migrate");
        assert_eq!(migrated.get("schema_version"), Some(&json!("1")));
        // 原始 map 不被修改。
        assert!(!map.contains_key("schema_version"));
    }

    #[test]
    fn migrate_checkpoint_treats_null_version_as_legacy() {
        let payload = json!({"dim": 4, "schema_version": null});
        let map = payload.as_object().expect("object").clone();
        let migrated = migrate_checkpoint(&map).expect("migrate");
        assert_eq!(migrated.get("schema_version"), Some(&json!("1")));
    }

    #[test]
    fn migrate_checkpoint_accepts_same_major() {
        let payload = json!({"dim": 4, "schema_version": "1.3"});
        let map = payload.as_object().expect("object").clone();
        let migrated = migrate_checkpoint(&map).expect("migrate");
        assert_eq!(migrated.get("schema_version"), Some(&json!("1.3")));
    }

    #[test]
    fn migrate_checkpoint_rejects_future_major() {
        let payload = json!({"dim": 4, "schema_version": "2"});
        let map = payload.as_object().expect("object").clone();
        let error = migrate_checkpoint(&map).expect_err("must reject");
        assert!(matches!(
            error,
            SchemaError::IncompatibleCheckpointVersion(ref version, 1)
                if version.as_str() == "2"
        ));
        assert!(error.to_string().contains("schema_version"));
    }
}
