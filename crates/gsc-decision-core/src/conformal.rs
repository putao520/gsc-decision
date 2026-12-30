//! 保形证书（conformal certificate）选择与校验（REQ-CONF-CERT-1 / TEST-UNIT-CONFORMAL-1）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/conformal.py`（v1.16.4）。
//! `conformal.json` 的字段集合、字段顺序、舍入与数值语义逐项对齐参考实现：
//! Clopper–Pearson 精确上界 + 固定网格（101 点）fixed-sequence 阈值选择 +
//! Bonferroni 分组 `delta` 分摊。

use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Value};
use statrs::distribution::{Beta, ContinuousCDF};

/// 承诺的已接受决策中错误比例上限（REQ-CONF-CERT-1-AC01）。
pub const DEFAULT_ALPHA: f64 = 0.05;
/// 违反承诺的允许概率（置信度 `1 - delta`）。
pub const DEFAULT_DELTA: f64 = 0.1;
/// 覆盖低于此值时证书无实用价值。
pub const DEFAULT_MIN_COVERAGE: f64 = 0.3;
/// 证书 schema 版本。
pub const SCHEMA_VERSION: &str = "1";
/// 带阈值选择 multiplicity 修正的方法名。
pub const METHOD: &str = "split_conformal_fixed_sequence_clopper_pearson";
/// 旧方法名（未做 multiplicity 修正，校验时拒绝并要求重拟）。
pub const LEGACY_METHOD: &str = "split_conformal_clopper_pearson";
/// 固定阈值网格点数（不依赖样本）。
pub const SELECTION_GRID_POINTS: usize = 101;

/// 保形证书计算与校验错误。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ConformalError {
    #[error("alpha must be in (0, 1), got {0:?}")]
    AlphaOutOfRange(f64),
    #[error("delta must be in (0, 1), got {0:?}")]
    DeltaOutOfRange(f64),
    #[error("min_coverage must be in [0, 1], got {0:?}")]
    MinCoverageOutOfRange(f64),
    #[error("grid_points must be >= 2, got {0}")]
    GridPointsTooSmall(usize),
    #[error("scores len {0} != correct len {1}")]
    ScoresLengthMismatch(usize, usize),
    #[error("need at least one example")]
    EmptyExamples,
    #[error("scores are P(error) and must be in [0, 1]")]
    ScoresOutOfRange,
    #[error("correct must be 0/1")]
    InvalidCorrect,
    #[error("groups len {0} != scores len {1}")]
    GroupsLengthMismatch(usize, usize),
    #[error("need 0 <= errors <= total, got {errors}/{total}")]
    ErrorsOutOfRange { errors: usize, total: usize },
    #[error("beta distribution parameter error: {0}")]
    BetaDistribution(String),
    #[error("conformal certificate must be a JSON object")]
    CertificateNotObject,
    #[error("conformal certificate schema_version must be '1', got {0}")]
    SchemaVersionMismatch(String),
    #[error(
        "conformal certificate was produced without threshold-selection correction \
         (legacy method); refit it with python -m eval.conformal.run"
    )]
    LegacyMethod,
    #[error(
        "conformal certificate method must be 'split_conformal_fixed_sequence_clopper_pearson', \
         got {0}"
    )]
    MethodMismatch(String),
    #[error("certificate {field} must be a number, got {got}")]
    CertificateFieldNotNumber { field: &'static str, got: String },
    #[error("certificate {field} must be in (0, 1), got {value:?}")]
    CertificateUnitInterval { field: &'static str, value: f64 },
    #[error("certificate threshold must be in [-1, 1], got {0:?}")]
    ThresholdOutOfRange(f64),
    #[error("certificate coverage must be in [0, 1], got {0:?}")]
    CoverageOutOfRange(f64),
    #[error("certificate gate must be an object or null")]
    GateNotObject,
    #[error("certificate groups must be an object or null")]
    GroupsNotObject,
}

/// 可认证的最小接受数：`max(1, ceil(ln(delta) / ln(1 - alpha)))`。
///
/// 由 `1 - delta ** (1 / n) <= alpha` 解出；候选低于该数不会被测试
/// （REQ-CONF-CERT-1-AC02）。
pub fn min_certifiable_n(alpha: f64, delta: f64) -> Result<usize, ConformalError> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(ConformalError::AlphaOutOfRange(alpha));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(ConformalError::DeltaOutOfRange(delta));
    }
    let ratio = delta.ln() / (1.0 - alpha).ln();
    let ceiling = ratio.ceil();
    if ceiling < 1.0 {
        Ok(1)
    } else {
        Ok(ceiling as usize)
    }
}

/// Clopper–Pearson 精确上界：`Beta(errors + 1, total - errors)` 的 `1 - delta` 分位数。
///
/// `total == 0` 或 `errors == total` 返回 `1.0`；`errors == 0` 返回
/// `1 - delta ** (1 / total)`；其余走 statrs `Beta::inverse_cdf`（REQ-CONF-CERT-1-AC02）。
pub fn clopper_pearson_upper(
    errors: usize,
    total: usize,
    delta: f64,
) -> Result<f64, ConformalError> {
    if errors > total {
        return Err(ConformalError::ErrorsOutOfRange { errors, total });
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(ConformalError::DeltaOutOfRange(delta));
    }
    if total == 0 || errors == total {
        return Ok(1.0);
    }
    if errors == 0 {
        return Ok(1.0 - delta.powf(1.0 / total as f64));
    }
    let distribution = Beta::new(errors as f64 + 1.0, (total - errors) as f64)
        .map_err(|err| ConformalError::BetaDistribution(err.to_string()))?;
    Ok(distribution.inverse_cdf(1.0 - delta))
}

/// 某候选阈值下单个分组的统计（`conformal.json` 的 `groups[name]`）。
#[derive(Debug, Clone, PartialEq)]
struct GroupStats {
    name: String,
    n: usize,
    accepted: usize,
    coverage: f64,
    empirical_risk: Option<f64>,
    upper_bound: f64,
    delta: f64,
}

/// fixed-sequence 选中的最优候选（`threshold`/`accepted`/... 字段）。
#[derive(Debug, Clone, PartialEq)]
struct BestCandidate {
    threshold: f64,
    accepted: usize,
    coverage: f64,
    empirical_risk: f64,
    upper_bound: f64,
    groups: Vec<GroupStats>,
}

/// 选择保形阈值并生成完整证书 JSON（`conformal.json` 形状）。
///
/// 语义逐项复刻参考实现 `selective_certificate`（REQ-CONF-CERT-1-AC03）：
/// 稳定 argsort、分组 one-hot 累积、`per_delta = delta / 组数`、
/// `min_group_n = min_certifiable_n(alpha / 2, per_delta)`、固定网格
/// `linspace(0, 1, grid_points)`、`accepted = partition_point(score <= threshold)`；
/// `accepted == 0` 或 `accepted / n < min_coverage` 跳过；任一组
/// `accepted < min_group_n` 跳过（不终止）；任一 `upper_bound > alpha` 立即 break；
/// 无候选通过时返回零覆盖证书。
pub fn selective_certificate(
    scores: &[f64],
    correct: &[u8],
    groups: Option<&[String]>,
    alpha: f64,
    delta: f64,
    min_coverage: f64,
    grid_points: usize,
) -> Result<Value, ConformalError> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(ConformalError::AlphaOutOfRange(alpha));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(ConformalError::DeltaOutOfRange(delta));
    }
    if !(0.0..=1.0).contains(&min_coverage) {
        return Err(ConformalError::MinCoverageOutOfRange(min_coverage));
    }
    if grid_points < 2 {
        return Err(ConformalError::GridPointsTooSmall(grid_points));
    }
    if scores.len() != correct.len() {
        return Err(ConformalError::ScoresLengthMismatch(
            scores.len(),
            correct.len(),
        ));
    }
    let n = scores.len();
    if n == 0 {
        return Err(ConformalError::EmptyExamples);
    }
    if scores.iter().any(|score| !(0.0..=1.0).contains(score)) {
        return Err(ConformalError::ScoresOutOfRange);
    }
    if correct.iter().any(|flag| *flag > 1) {
        return Err(ConformalError::InvalidCorrect);
    }

    let (unique_groups, row_group_indices, group_sizes) = match groups {
        None => (vec!["all".to_string()], vec![0usize; n], vec![n]),
        Some(labels) => {
            if labels.len() != n {
                return Err(ConformalError::GroupsLengthMismatch(labels.len(), n));
            }
            let unique_set: BTreeSet<String> = labels.iter().cloned().collect();
            let unique_groups: Vec<String> = unique_set.into_iter().collect();
            // labels 的键集即 unique_groups，索引必然命中（与参考实现 `code[str(label)]` 同构）。
            let index: HashMap<&str, usize> = unique_groups
                .iter()
                .enumerate()
                .map(|(position, name)| (name.as_str(), position))
                .collect();
            let mut row_group_indices = Vec::with_capacity(n);
            let mut group_sizes = vec![0usize; unique_groups.len()];
            for label in labels {
                let position = index[label.as_str()];
                row_group_indices.push(position);
                group_sizes[position] += 1;
            }
            (unique_groups, row_group_indices, group_sizes)
        }
    };

    let per_delta = delta / unique_groups.len() as f64;
    let min_group_n = min_certifiable_n(alpha / 2.0, per_delta)?;

    // 稳定 argsort：相等分数保持原始行顺序（与 np.argsort(kind="stable") 一致）。
    // 分数已在 [0, 1] 内，`total_cmp` 与数值升序完全一致。
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| scores[left].total_cmp(&scores[right]));
    let sorted_scores: Vec<f64> = order.iter().map(|&row| scores[row]).collect();
    let sorted_errors: Vec<usize> = order
        .iter()
        .map(|&row| usize::from(correct[row] == 0))
        .collect();
    let sorted_group_indices: Vec<usize> =
        order.iter().map(|&row| row_group_indices[row]).collect();

    // 累积计数按 accepted 前缀递增推进（与参考实现 one-hot cumsum 等价）。
    let mut accepted_by_group = vec![0usize; unique_groups.len()];
    let mut errors_by_group = vec![0usize; unique_groups.len()];
    let mut prefix_errors = 0usize;
    let mut cursor = 0usize;
    let mut best: Option<BestCandidate> = None;

    let step = 1.0 / (grid_points - 1) as f64;
    for position in 0..grid_points {
        let threshold = if position + 1 == grid_points {
            1.0
        } else {
            position as f64 * step
        };
        let accepted = sorted_scores.partition_point(|score| *score <= threshold);
        while cursor < accepted {
            let group = sorted_group_indices[cursor];
            let errors = sorted_errors[cursor];
            accepted_by_group[group] += 1;
            errors_by_group[group] += errors;
            prefix_errors += errors;
            cursor += 1;
        }
        if accepted == 0 || (accepted as f64) / (n as f64) < min_coverage {
            continue;
        }
        if accepted_by_group.iter().any(|&count| count < min_group_n) {
            // 候选在可测试范围之外，不是序列失败：跳过而不终止。
            continue;
        }
        let stats = group_stats_at(
            &unique_groups,
            &group_sizes,
            &accepted_by_group,
            &errors_by_group,
            per_delta,
        )?;
        if !stats.iter().all(|stat| stat.upper_bound <= alpha) {
            // 首次失败立即停止，防止 multiplicity 放大错误率。
            break;
        }
        let upper_bound = stats
            .iter()
            .map(|stat| stat.upper_bound)
            .fold(f64::NEG_INFINITY, f64::max);
        best = Some(BestCandidate {
            threshold,
            accepted,
            coverage: (accepted as f64) / (n as f64),
            empirical_risk: (prefix_errors as f64) / (accepted as f64),
            upper_bound,
            groups: stats,
        });
    }

    let (threshold, accepted, coverage, empirical_risk, upper_bound, groups) = match best {
        Some(candidate) => (
            candidate.threshold,
            candidate.accepted,
            candidate.coverage,
            Some(candidate.empirical_risk),
            candidate.upper_bound,
            candidate.groups,
        ),
        None => (
            -1.0,
            0,
            0.0,
            None,
            1.0,
            zero_group_stats(&unique_groups, &group_sizes, per_delta),
        ),
    };

    let mut selection = Map::new();
    selection.insert(
        "kind".to_string(),
        Value::String("fixed_sequence".to_string()),
    );
    selection.insert("grid_points".to_string(), Value::from(grid_points));
    selection.insert("min_group_n".to_string(), Value::from(min_group_n));

    let mut groups_object = Map::new();
    for stat in &groups {
        groups_object.insert(stat.name.clone(), group_stat_to_value(stat));
    }

    let mut certificate = Map::new();
    certificate.insert(
        "schema_version".to_string(),
        Value::String(SCHEMA_VERSION.to_string()),
    );
    certificate.insert("method".to_string(), Value::String(METHOD.to_string()));
    certificate.insert("score".to_string(), Value::String("p_error".to_string()));
    certificate.insert("alpha".to_string(), Value::from(alpha));
    certificate.insert("delta".to_string(), Value::from(delta));
    certificate.insert("n".to_string(), Value::from(n));
    certificate.insert("min_coverage".to_string(), Value::from(min_coverage));
    certificate.insert("selection".to_string(), Value::Object(selection));
    certificate.insert("gate".to_string(), Value::Null);
    certificate.insert("threshold".to_string(), Value::from(threshold));
    certificate.insert("accepted".to_string(), Value::from(accepted));
    certificate.insert("coverage".to_string(), Value::from(coverage));
    certificate.insert(
        "empirical_risk".to_string(),
        match empirical_risk {
            Some(value) => Value::from(value),
            None => Value::Null,
        },
    );
    certificate.insert("upper_bound".to_string(), Value::from(upper_bound));
    certificate.insert("groups".to_string(), Value::Object(groups_object));
    Ok(Value::Object(certificate))
}

fn group_stats_at(
    unique_groups: &[String],
    group_sizes: &[usize],
    accepted_by_group: &[usize],
    errors_by_group: &[usize],
    delta: f64,
) -> Result<Vec<GroupStats>, ConformalError> {
    let mut stats = Vec::with_capacity(unique_groups.len());
    for ((name, &size), (&accepted, &n_errors)) in unique_groups
        .iter()
        .zip(group_sizes.iter())
        .zip(accepted_by_group.iter().zip(errors_by_group.iter()))
    {
        if accepted == 0 {
            stats.push(GroupStats {
                name: name.clone(),
                n: size,
                accepted: 0,
                coverage: 0.0,
                empirical_risk: None,
                upper_bound: 1.0,
                delta,
            });
            continue;
        }
        stats.push(GroupStats {
            name: name.clone(),
            n: size,
            accepted,
            coverage: (accepted as f64) / (size as f64),
            empirical_risk: Some((n_errors as f64) / (accepted as f64)),
            upper_bound: clopper_pearson_upper(n_errors, accepted, delta)?,
            delta,
        });
    }
    Ok(stats)
}

fn zero_group_stats(
    unique_groups: &[String],
    group_sizes: &[usize],
    delta: f64,
) -> Vec<GroupStats> {
    unique_groups
        .iter()
        .zip(group_sizes.iter())
        .map(|(name, &size)| GroupStats {
            name: name.clone(),
            n: size,
            accepted: 0,
            coverage: 0.0,
            empirical_risk: None,
            upper_bound: 1.0,
            delta,
        })
        .collect()
}

fn group_stat_to_value(stat: &GroupStats) -> Value {
    let mut map = Map::new();
    map.insert("n".to_string(), Value::from(stat.n));
    map.insert("accepted".to_string(), Value::from(stat.accepted));
    map.insert("coverage".to_string(), Value::from(stat.coverage));
    map.insert(
        "empirical_risk".to_string(),
        match stat.empirical_risk {
            Some(value) => Value::from(value),
            None => Value::Null,
        },
    );
    map.insert("upper_bound".to_string(), Value::from(stat.upper_bound));
    map.insert("delta".to_string(), Value::from(stat.delta));
    Value::Object(map)
}

/// 校验 `conformal.json` 证书形状（REQ-CONF-CERT-1-AC04）。
///
/// 必须为 JSON 对象；`schema_version == "1"`；旧方法 `LEGACY_METHOD` 与未知方法
/// 均拒绝；`alpha`/`delta` ∈ (0, 1)；`threshold` ∈ [-1, 1]；`coverage` ∈ [0, 1]；
/// `gate`、`groups` 为对象、null 或缺省。
pub fn validate_certificate(certificate: &Value) -> Result<(), ConformalError> {
    let map = certificate
        .as_object()
        .ok_or(ConformalError::CertificateNotObject)?;

    let schema_version = map.get("schema_version");
    let schema_matches = matches!(
        schema_version,
        Some(Value::String(version)) if version.as_str() == SCHEMA_VERSION
    );
    if !schema_matches {
        let got = schema_version
            .map(render_value_repr)
            .unwrap_or_else(|| "None".to_string());
        return Err(ConformalError::SchemaVersionMismatch(got));
    }

    let method = map.get("method");
    if method.and_then(Value::as_str) == Some(LEGACY_METHOD) {
        return Err(ConformalError::LegacyMethod);
    }
    if method.and_then(Value::as_str) != Some(METHOD) {
        let got = method
            .map(render_value_repr)
            .unwrap_or_else(|| "None".to_string());
        return Err(ConformalError::MethodMismatch(got));
    }

    for field in ["alpha", "delta"] {
        let value = certificate_number(map, field)?;
        if !(value > 0.0 && value < 1.0) {
            return Err(ConformalError::CertificateUnitInterval { field, value });
        }
    }

    let threshold = certificate_number(map, "threshold")?;
    if !(-1.0..=1.0).contains(&threshold) {
        return Err(ConformalError::ThresholdOutOfRange(threshold));
    }

    let coverage = certificate_number(map, "coverage")?;
    if !(0.0..=1.0).contains(&coverage) {
        return Err(ConformalError::CoverageOutOfRange(coverage));
    }

    match map.get("gate") {
        None => {}
        Some(value) if value.is_null() || value.is_object() => {}
        Some(_) => return Err(ConformalError::GateNotObject),
    }
    match map.get("groups") {
        None => {}
        Some(value) if value.is_null() || value.is_object() => {}
        Some(_) => return Err(ConformalError::GroupsNotObject),
    }
    Ok(())
}

fn certificate_number(
    map: &Map<String, Value>,
    field: &'static str,
) -> Result<f64, ConformalError> {
    match map.get(field) {
        Some(Value::Number(number)) => {
            number
                .as_f64()
                .ok_or_else(|| ConformalError::CertificateFieldNotNumber {
                    field,
                    got: number.to_string(),
                })
        }
        Some(other) => Err(ConformalError::CertificateFieldNotNumber {
            field,
            got: render_value_repr(other),
        }),
        None => Err(ConformalError::CertificateFieldNotNumber {
            field,
            got: "None".to_string(),
        }),
    }
}

/// Python `repr()` 等价渲染，用于错误消息中 `{got!r}` 占位。
fn render_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => {
            let escaped = text.replace('\\', "\\\\").replace('\'', "\\'");
            format!("'{escaped}'")
        }
        Value::Number(number) => number.to_string(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    fn number_field(value: &Value, field: &str) -> f64 {
        value
            .get(field)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("missing numeric field {field}"))
    }

    fn count_field(value: &Value, field: &str) -> usize {
        value
            .get(field)
            .and_then(Value::as_u64)
            .unwrap_or_else(|| panic!("missing integer field {field}")) as usize
    }

    fn string_field(value: &Value, field: &str) -> String {
        value
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("missing string field {field}"))
            .to_string()
    }

    fn dataset_90_10() -> (Vec<f64>, Vec<u8>) {
        let scores: Vec<f64> = (1..=100).map(|step| step as f64 / 100.0).collect();
        let mut correct = vec![1u8; 100];
        for slot in correct.iter_mut().skip(90) {
            *slot = 0;
        }
        (scores, correct)
    }

    fn linspace_samples(start: f64, stop: f64, count: usize) -> Vec<f64> {
        let step = (stop - start) / (count - 1) as f64;
        (0..count)
            .map(|index| {
                if index + 1 == count {
                    stop
                } else {
                    start + index as f64 * step
                }
            })
            .collect()
    }

    fn grouped_fixture() -> (Vec<f64>, Vec<u8>, Vec<String>) {
        let mut scores = Vec::with_capacity(300);
        let mut correct = Vec::with_capacity(300);
        let mut groups = Vec::with_capacity(300);
        for row in 0..300 {
            let index = row / 2;
            scores.push(if index < 60 {
                (index as f64 + 1.0) / 150.0 * 0.5
            } else {
                0.5 + ((index as f64 - 60.0) / 90.0) * 0.5
            });
            correct.push(u8::from(index < 60));
            groups.push(if row % 2 == 0 {
                "a".to_string()
            } else {
                "b".to_string()
            });
        }
        (scores, correct, groups)
    }

    #[test]
    fn constants_match_reference() {
        assert_eq!(DEFAULT_ALPHA, 0.05);
        assert_eq!(DEFAULT_DELTA, 0.1);
        assert_eq!(DEFAULT_MIN_COVERAGE, 0.3);
        assert_eq!(SCHEMA_VERSION, "1");
        assert_eq!(METHOD, "split_conformal_fixed_sequence_clopper_pearson");
        assert_eq!(LEGACY_METHOD, "split_conformal_clopper_pearson");
        assert_eq!(SELECTION_GRID_POINTS, 101);
    }

    #[test]
    fn min_certifiable_n_matches_reference_values() {
        assert_eq!(min_certifiable_n(0.05, 0.05).unwrap(), 59);
        assert_eq!(min_certifiable_n(0.05, 0.1).unwrap(), 45);
        assert_eq!(min_certifiable_n(0.1, 0.05).unwrap(), 29);
        assert_eq!(min_certifiable_n(0.99, 0.5).unwrap(), 1);
    }

    #[test]
    fn min_certifiable_n_matches_clopper_pearson() {
        let n = min_certifiable_n(0.05, 0.1).unwrap();
        assert!(clopper_pearson_upper(0, n, 0.1).unwrap() <= 0.05);
        assert!(clopper_pearson_upper(0, n - 1, 0.1).unwrap() > 0.05);
    }

    #[test]
    fn min_certifiable_n_rejects_out_of_range_inputs() {
        for bad_alpha in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
            assert!(matches!(
                min_certifiable_n(bad_alpha, 0.1),
                Err(ConformalError::AlphaOutOfRange(value)) if value.is_nan() || value == bad_alpha
            ));
        }
        for bad_delta in [0.0, 1.0, -1.0, 2.0, f64::NAN] {
            assert!(matches!(
                min_certifiable_n(0.05, bad_delta),
                Err(ConformalError::DeltaOutOfRange(value)) if value.is_nan() || value == bad_delta
            ));
        }
    }

    #[test]
    fn clopper_pearson_upper_edge_cases() {
        assert_eq!(clopper_pearson_upper(0, 0, 0.1).unwrap(), 1.0);
        assert_eq!(clopper_pearson_upper(5, 5, 0.1).unwrap(), 1.0);
        assert!(matches!(
            clopper_pearson_upper(6, 5, 0.05),
            Err(ConformalError::ErrorsOutOfRange {
                errors: 6,
                total: 5
            })
        ));
        assert!(matches!(
            clopper_pearson_upper(0, 10, 0.0),
            Err(ConformalError::DeltaOutOfRange(_))
        ));
        assert!(matches!(
            clopper_pearson_upper(0, 10, 1.0),
            Err(ConformalError::DeltaOutOfRange(_))
        ));
    }

    #[test]
    fn clopper_pearson_upper_zero_errors_formula() {
        let expected = 1.0 - 0.05_f64.powf(1.0 / 10.0);
        assert_close(clopper_pearson_upper(0, 10, 0.05).unwrap(), expected, 1e-15);
        assert_close(
            clopper_pearson_upper(0, 10, 0.05).unwrap(),
            0.2588655508930522,
            1e-12,
        );
        assert!(clopper_pearson_upper(0, 59, 0.05).unwrap() <= 0.05);
        assert!(clopper_pearson_upper(0, 10, 0.05).unwrap() > 0.05);
        assert!(
            clopper_pearson_upper(0, 1000, 0.05).unwrap()
                < clopper_pearson_upper(0, 100, 0.05).unwrap()
        );
    }

    #[test]
    fn clopper_pearson_upper_matches_beta_quantiles() {
        // 期望值由参考实现 scipy.stats.beta.ppf(1 - delta, errors + 1, total - errors) 生成。
        let cases = [
            (2usize, 10usize, 0.05f64, 0.5069013010632024),
            (2, 10, 0.1, 0.449603888673586),
            (1, 59, 0.05, 0.0778979215188183),
            (3, 100, 0.1, 0.06558575150289181),
            (10, 200, 0.01, 0.09818191660329778),
            (4, 94, 0.05, 0.09473220589715128),
            (1, 200, 0.1, 0.019308638220221965),
            (1, 94, 0.1, 0.040749138113991626),
            (10, 500, 0.05, 0.03368827233114448),
            (0, 59, 0.05, 0.049507609888227),
        ];
        for (errors, total, delta, expected) in cases {
            let actual = clopper_pearson_upper(errors, total, delta).unwrap();
            assert_close(actual, expected, 1e-9);
        }
        assert!(
            clopper_pearson_upper(1, 100, 0.05).unwrap()
                > clopper_pearson_upper(0, 100, 0.05).unwrap()
        );
    }

    #[test]
    fn certificate_fixture_90_10_values() {
        let (scores, correct) = dataset_90_10();
        let certificate = selective_certificate(&scores, &correct, None, 0.1, 0.05, 0.0, 101)
            .expect("certificate");

        assert_eq!(string_field(&certificate, "schema_version"), "1");
        assert_eq!(string_field(&certificate, "method"), METHOD);
        assert_eq!(string_field(&certificate, "score"), "p_error");
        assert_eq!(count_field(&certificate, "n"), 100);
        assert_close(number_field(&certificate, "alpha"), 0.1, 1e-15);
        assert_close(number_field(&certificate, "delta"), 0.05, 1e-15);
        assert_close(number_field(&certificate, "min_coverage"), 0.0, 1e-15);
        assert!(certificate.get("gate").expect("gate").is_null());

        let selection = certificate.get("selection").expect("selection");
        assert_eq!(string_field(selection, "kind"), "fixed_sequence");
        assert_eq!(count_field(selection, "grid_points"), 101);
        assert_eq!(count_field(selection, "min_group_n"), 59);

        assert_close(
            number_field(&certificate, "threshold"),
            0.9400000000000001,
            1e-12,
        );
        assert_eq!(count_field(&certificate, "accepted"), 94);
        assert_close(number_field(&certificate, "coverage"), 0.94, 1e-12);
        assert_close(
            number_field(&certificate, "empirical_risk"),
            0.0425531914893617,
            1e-12,
        );
        assert_close(
            number_field(&certificate, "upper_bound"),
            0.09473220589715128,
            1e-9,
        );

        let groups = certificate
            .get("groups")
            .and_then(Value::as_object)
            .expect("groups object");
        let group_names: Vec<&str> = groups.keys().map(String::as_str).collect();
        assert_eq!(group_names, vec!["all"]);
        let all = &groups["all"];
        assert_eq!(count_field(all, "n"), 100);
        assert_eq!(count_field(all, "accepted"), 94);
        assert_close(number_field(all, "coverage"), 0.94, 1e-12);
        assert_close(
            number_field(all, "empirical_risk"),
            0.0425531914893617,
            1e-12,
        );
        assert_close(number_field(all, "upper_bound"), 0.09473220589715128, 1e-9);
        assert_close(number_field(all, "delta"), 0.05, 1e-15);
    }

    #[test]
    fn certificate_field_order_matches_reference() {
        let (scores, correct) = dataset_90_10();
        let certificate = selective_certificate(&scores, &correct, None, 0.1, 0.05, 0.0, 101)
            .expect("certificate");
        let keys: Vec<&str> = certificate
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec![
                "schema_version",
                "method",
                "score",
                "alpha",
                "delta",
                "n",
                "min_coverage",
                "selection",
                "gate",
                "threshold",
                "accepted",
                "coverage",
                "empirical_risk",
                "upper_bound",
                "groups",
            ]
        );
        let selection_keys: Vec<&str> = certificate["selection"]
            .as_object()
            .expect("selection object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(selection_keys, vec!["kind", "grid_points", "min_group_n"]);
        let group_keys: Vec<&str> = certificate["groups"]["all"]
            .as_object()
            .expect("group object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            group_keys,
            vec![
                "n",
                "accepted",
                "coverage",
                "empirical_risk",
                "upper_bound",
                "delta",
            ]
        );
    }

    #[test]
    fn certificate_refuses_zero_coverage_on_min_coverage() {
        let (scores, correct) = dataset_90_10();
        let certificate = selective_certificate(&scores, &correct, None, 0.1, 0.05, 0.99, 101)
            .expect("certificate");

        assert_close(number_field(&certificate, "threshold"), -1.0, 0.0);
        assert_eq!(count_field(&certificate, "accepted"), 0);
        assert_close(number_field(&certificate, "coverage"), 0.0, 0.0);
        assert!(certificate
            .get("empirical_risk")
            .expect("empirical_risk")
            .is_null());
        assert_close(number_field(&certificate, "upper_bound"), 1.0, 0.0);
        let all = &certificate["groups"]["all"];
        assert_eq!(count_field(all, "n"), 100);
        assert_eq!(count_field(all, "accepted"), 0);
        assert_close(number_field(all, "coverage"), 0.0, 0.0);
        assert!(all.get("empirical_risk").expect("risk").is_null());
        assert_close(number_field(all, "upper_bound"), 1.0, 0.0);
        assert_close(number_field(all, "delta"), 0.05, 1e-15);
    }

    #[test]
    fn certificate_refuses_when_data_is_thin() {
        let scores = linspace_samples(0.0, 1.0, 10);
        let mut correct = vec![1u8; 5];
        correct.extend(vec![0u8; 5]);
        let certificate = selective_certificate(&scores, &correct, None, 0.01, 0.05, 0.0, 101)
            .expect("certificate");
        assert_close(number_field(&certificate, "threshold"), -1.0, 0.0);
        assert_eq!(count_field(&certificate, "accepted"), 0);
        assert_close(number_field(&certificate, "coverage"), 0.0, 0.0);
        assert!(certificate
            .get("empirical_risk")
            .expect("empirical_risk")
            .is_null());
        assert_close(number_field(&certificate, "upper_bound"), 1.0, 0.0);
    }

    #[test]
    fn fixed_sequence_stops_before_lucky_late_threshold() {
        let scores = linspace_samples(0.001, 0.999, 1000);
        let mut correct = vec![1u8; 1000];
        for slot in correct.iter_mut().take(209).skip(199) {
            *slot = 0;
        }
        let certificate = selective_certificate(&scores, &correct, None, 0.05, 0.1, 0.0, 101)
            .expect("certificate");

        assert_eq!(string_field(&certificate, "method"), METHOD);
        // 旧算法（无 multiplicity 修正）会选 ~0.6；fixed-sequence 在 0.21 首次失败即停止。
        assert_close(number_field(&certificate, "threshold"), 0.2, 1e-12);
        assert_eq!(count_field(&certificate, "accepted"), 200);
        assert_close(number_field(&certificate, "coverage"), 0.2, 1e-12);
        assert!(number_field(&certificate, "coverage") < 0.3);
        assert!(number_field(&certificate, "threshold") < 0.3);
        assert_close(number_field(&certificate, "empirical_risk"), 0.005, 1e-12);
        assert_close(
            number_field(&certificate, "upper_bound"),
            0.019308638220221965,
            1e-9,
        );
    }

    #[test]
    fn grid_points_changes_selection_candidate_set() {
        let scores: Vec<f64> = (1..=100).map(|step| step as f64 / 100.0).collect();
        let mut correct = vec![1u8; 100];
        correct[69] = 0;
        correct[94] = 0;
        let certificate =
            selective_certificate(&scores, &correct, None, 0.05, 0.1, 0.3, 20).expect("cert");
        assert_eq!(count_field(&certificate["selection"], "grid_points"), 20);
        assert_eq!(count_field(&certificate["selection"], "min_group_n"), 91);
        assert_close(number_field(&certificate, "threshold"), 18.0 / 19.0, 1e-12);
        assert_eq!(count_field(&certificate, "accepted"), 94);
        assert_close(number_field(&certificate, "coverage"), 0.94, 1e-12);
        assert_close(
            number_field(&certificate, "empirical_risk"),
            0.010638297872340425,
            1e-12,
        );
        assert_close(
            number_field(&certificate, "upper_bound"),
            0.040749138113991626,
            1e-9,
        );
    }

    #[test]
    fn grouped_certificate_divides_delta_and_uses_sorted_group_order() {
        let (scores, correct, groups) = grouped_fixture();
        let certificate = selective_certificate(
            &scores,
            &correct,
            Some(groups.as_slice()),
            0.2,
            0.1,
            0.3,
            101,
        )
        .expect("certificate");

        assert_eq!(count_field(&certificate["selection"], "min_group_n"), 29);
        assert_close(number_field(&certificate, "threshold"), 0.53, 1e-12);
        assert_eq!(count_field(&certificate, "accepted"), 132);
        assert_close(number_field(&certificate, "coverage"), 0.44, 1e-12);
        assert_close(
            number_field(&certificate, "empirical_risk"),
            0.09090909090909091,
            1e-12,
        );
        assert_close(
            number_field(&certificate, "upper_bound"),
            0.17155923603336762,
            1e-9,
        );

        let groups_object = certificate
            .get("groups")
            .and_then(Value::as_object)
            .expect("groups object");
        let keys: Vec<&str> = groups_object.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["a", "b"]);
        for name in ["a", "b"] {
            let stats = &groups_object[name];
            assert_eq!(count_field(stats, "n"), 150);
            assert_eq!(count_field(stats, "accepted"), 66);
            assert_close(number_field(stats, "coverage"), 0.44, 1e-12);
            assert_close(
                number_field(stats, "empirical_risk"),
                0.09090909090909091,
                1e-12,
            );
            assert_close(
                number_field(stats, "upper_bound"),
                0.17155923603336762,
                1e-9,
            );
            assert_close(number_field(stats, "delta"), 0.05, 1e-15);
        }
    }

    #[test]
    fn grouped_zero_coverage_sorts_labels_and_splits_delta() {
        let scores = vec![0.05, 0.1, 0.2, 0.3, 0.05, 0.15, 0.25, 0.4, 0.02, 0.03];
        let correct = vec![1u8; 10];
        let groups: Vec<String> = ["z", "z", "z", "z", "a", "a", "a", "a", "m", "m"]
            .iter()
            .map(|label| label.to_string())
            .collect();
        let certificate = selective_certificate(
            &scores,
            &correct,
            Some(groups.as_slice()),
            0.05,
            0.1,
            0.3,
            101,
        )
        .expect("certificate");

        assert_eq!(count_field(&certificate["selection"], "min_group_n"), 135);
        assert_close(number_field(&certificate, "threshold"), -1.0, 0.0);
        assert_eq!(count_field(&certificate, "accepted"), 0);
        assert_close(number_field(&certificate, "coverage"), 0.0, 0.0);
        assert!(certificate
            .get("empirical_risk")
            .expect("empirical_risk")
            .is_null());
        assert_close(number_field(&certificate, "upper_bound"), 1.0, 0.0);

        let groups_object = certificate
            .get("groups")
            .and_then(Value::as_object)
            .expect("groups object");
        let keys: Vec<&str> = groups_object.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["a", "m", "z"]);
        assert_eq!(count_field(&groups_object["a"], "n"), 4);
        assert_eq!(count_field(&groups_object["m"], "n"), 2);
        assert_eq!(count_field(&groups_object["z"], "n"), 4);
        for name in ["a", "m", "z"] {
            let stats = &groups_object[name];
            assert_eq!(count_field(stats, "accepted"), 0);
            assert_close(number_field(stats, "coverage"), 0.0, 0.0);
            assert!(stats.get("empirical_risk").expect("risk").is_null());
            assert_close(number_field(stats, "upper_bound"), 1.0, 0.0);
            assert_close(number_field(stats, "delta"), 0.1 / 3.0, 1e-15);
        }
    }

    #[test]
    fn single_group_label_uses_its_own_name() {
        let scores: Vec<f64> = (1..=100).map(|step| step as f64 / 100.0).collect();
        let mut correct = vec![1u8; 100];
        correct[69] = 0;

        let pooled =
            selective_certificate(&scores, &correct, None, 0.05, 0.1, 0.3, 101).expect("pooled");
        let labels = vec!["only".to_string(); 100];
        let single = selective_certificate(
            &scores,
            &correct,
            Some(labels.as_slice()),
            0.05,
            0.1,
            0.3,
            101,
        )
        .expect("single");

        assert_eq!(count_field(&pooled["selection"], "min_group_n"), 91);
        assert_close(number_field(&pooled, "threshold"), 1.0, 0.0);
        assert_eq!(count_field(&pooled, "accepted"), 100);
        assert_close(number_field(&pooled, "coverage"), 1.0, 0.0);
        assert_close(number_field(&pooled, "empirical_risk"), 0.01, 1e-12);
        assert_close(
            number_field(&pooled, "upper_bound"),
            0.03833949749538697,
            1e-9,
        );
        assert!(pooled["groups"].get("all").is_some());
        assert!(single["groups"].get("only").is_some());

        assert_close(
            number_field(&single, "threshold"),
            number_field(&pooled, "threshold"),
            0.0,
        );
        assert_eq!(
            count_field(&single, "accepted"),
            count_field(&pooled, "accepted")
        );
        assert_close(
            number_field(&single, "upper_bound"),
            number_field(&pooled, "upper_bound"),
            1e-12,
        );
        assert_close(number_field(&single["groups"]["only"], "delta"), 0.1, 1e-15);
        assert_close(number_field(&pooled["groups"]["all"], "delta"), 0.1, 1e-15);
    }

    #[test]
    fn selective_certificate_rejects_invalid_parameters() {
        let (scores, correct) = dataset_90_10();
        assert!(matches!(
            selective_certificate(&scores, &correct, None, 1.5, 0.1, 0.3, 101),
            Err(ConformalError::AlphaOutOfRange(_))
        ));
        assert!(matches!(
            selective_certificate(&scores, &correct, None, 0.0, 0.1, 0.3, 101),
            Err(ConformalError::AlphaOutOfRange(_))
        ));
        assert!(matches!(
            selective_certificate(&scores, &correct, None, 0.05, 0.0, 0.3, 101),
            Err(ConformalError::DeltaOutOfRange(_))
        ));
        assert!(matches!(
            selective_certificate(&scores, &correct, None, 0.05, 0.1, -0.1, 101),
            Err(ConformalError::MinCoverageOutOfRange(_))
        ));
        assert!(matches!(
            selective_certificate(&scores, &correct, None, 0.05, 0.1, 1.1, 101),
            Err(ConformalError::MinCoverageOutOfRange(_))
        ));
        assert!(matches!(
            selective_certificate(&scores, &correct, None, 0.05, 0.1, 0.3, 1),
            Err(ConformalError::GridPointsTooSmall(1))
        ));
        assert!(matches!(
            selective_certificate(&[], &[], None, 0.05, 0.1, 0.3, 101),
            Err(ConformalError::EmptyExamples)
        ));
        assert!(matches!(
            selective_certificate(&scores, &correct[..5], None, 0.05, 0.1, 0.3, 101),
            Err(ConformalError::ScoresLengthMismatch(100, 5))
        ));
        let shifted: Vec<f64> = scores.iter().map(|score| score + 1.0).collect();
        assert!(matches!(
            selective_certificate(&shifted, &correct, None, 0.05, 0.1, 0.3, 101),
            Err(ConformalError::ScoresOutOfRange)
        ));
        assert!(matches!(
            selective_certificate(&[f64::NAN], &[1], None, 0.05, 0.1, 0.3, 101),
            Err(ConformalError::ScoresOutOfRange)
        ));
        assert!(matches!(
            selective_certificate(&[0.1], &[2], None, 0.05, 0.1, 0.3, 101),
            Err(ConformalError::InvalidCorrect)
        ));
        let bad_groups = vec!["a".to_string(), "b".to_string()];
        assert!(matches!(
            selective_certificate(
                &scores,
                &correct,
                Some(bad_groups.as_slice()),
                0.05,
                0.1,
                0.3,
                101
            ),
            Err(ConformalError::GroupsLengthMismatch(2, 100))
        ));
    }

    #[test]
    fn grouped_certificate_skips_candidates_below_min_group_n() {
        // 阈值 0.2 时 g2 尚无接受样本（< min_group_n=119），按参考实现跳过而非失败终止，
        // 继续扫到 1.0 时两组均满足上界。
        let scores = linspace_samples(0.001, 0.999, 1000);
        let mut correct = vec![1u8; 1000];
        for slot in correct.iter_mut().take(209).skip(199) {
            *slot = 0;
        }
        let groups: Vec<String> = (0..1000)
            .map(|row| if row < 500 { "g1" } else { "g2" }.to_string())
            .collect();
        let certificate = selective_certificate(
            &scores,
            &correct,
            Some(groups.as_slice()),
            0.05,
            0.1,
            0.0,
            101,
        )
        .expect("certificate");

        assert_eq!(count_field(&certificate["selection"], "min_group_n"), 119);
        assert_close(number_field(&certificate, "threshold"), 1.0, 0.0);
        assert_eq!(count_field(&certificate, "accepted"), 1000);
        assert_close(number_field(&certificate, "coverage"), 1.0, 0.0);
        assert_close(number_field(&certificate, "empirical_risk"), 0.01, 1e-12);
        assert_close(
            number_field(&certificate, "upper_bound"),
            0.03368827233114448,
            1e-9,
        );

        let g1 = &certificate["groups"]["g1"];
        assert_eq!(count_field(g1, "n"), 500);
        assert_eq!(count_field(g1, "accepted"), 500);
        assert_close(number_field(g1, "empirical_risk"), 0.02, 1e-12);
        assert_close(number_field(g1, "upper_bound"), 0.03368827233114448, 1e-9);
        assert_close(number_field(g1, "delta"), 0.05, 1e-15);
        let g2 = &certificate["groups"]["g2"];
        assert_eq!(count_field(g2, "n"), 500);
        assert_eq!(count_field(g2, "accepted"), 500);
        assert_close(number_field(g2, "empirical_risk"), 0.0, 0.0);
        assert_close(number_field(g2, "upper_bound"), 0.005973551516349557, 1e-9);
        assert_close(number_field(g2, "delta"), 0.05, 1e-15);
    }

    #[test]
    fn validate_certificate_accepts_generated_certificate() {
        let (scores, correct) = dataset_90_10();
        let certificate = selective_certificate(&scores, &correct, None, 0.1, 0.05, 0.0, 101)
            .expect("certificate");
        assert!(validate_certificate(&certificate).is_ok());

        let zero = selective_certificate(&scores, &correct, None, 0.1, 0.05, 0.99, 101)
            .expect("zero certificate");
        assert!(validate_certificate(&zero).is_ok());
        assert_close(number_field(&zero, "threshold"), -1.0, 0.0);
    }

    #[test]
    fn validate_certificate_rejects_bad_shapes_and_fields() {
        let (scores, correct) = dataset_90_10();
        let certificate = selective_certificate(&scores, &correct, None, 0.1, 0.05, 0.0, 101)
            .expect("certificate");

        for bad in [json!([]), json!("x"), json!(null), json!(3)] {
            assert!(matches!(
                validate_certificate(&bad),
                Err(ConformalError::CertificateNotObject)
            ));
        }

        let mut broken = certificate.clone();
        broken["schema_version"] = json!("2");
        assert!(matches!(
            validate_certificate(&broken),
            Err(ConformalError::SchemaVersionMismatch(_))
        ));
        let mut missing = certificate.clone();
        let _ = missing
            .as_object_mut()
            .expect("object")
            .remove("schema_version");
        assert!(matches!(
            validate_certificate(&missing),
            Err(ConformalError::SchemaVersionMismatch(_))
        ));

        let mut legacy = certificate.clone();
        legacy["method"] = json!(LEGACY_METHOD);
        let legacy_error = validate_certificate(&legacy).expect_err("legacy rejected");
        assert!(matches!(legacy_error, ConformalError::LegacyMethod));
        assert!(legacy_error.to_string().contains("legacy"));
        assert!(legacy_error.to_string().contains("refit"));

        let mut magic = certificate.clone();
        magic["method"] = json!("magic");
        assert!(matches!(
            validate_certificate(&magic),
            Err(ConformalError::MethodMismatch(_))
        ));
        let mut missing_method = certificate.clone();
        let _ = missing_method
            .as_object_mut()
            .expect("object")
            .remove("method");
        assert!(matches!(
            validate_certificate(&missing_method),
            Err(ConformalError::MethodMismatch(_))
        ));

        for (field, bad_value) in [
            ("alpha", 0.0),
            ("alpha", 1.0),
            ("delta", 0.0),
            ("delta", 1.0),
        ] {
            let mut broken = certificate.clone();
            broken[field] = json!(bad_value);
            assert!(matches!(
                validate_certificate(&broken),
                Err(ConformalError::CertificateUnitInterval { field: got_field, .. }) if got_field == field
            ));
        }
        for field in ["alpha", "delta", "threshold", "coverage"] {
            let mut missing = certificate.clone();
            let _ = missing.as_object_mut().expect("object").remove(field);
            assert!(matches!(
                validate_certificate(&missing),
                Err(ConformalError::CertificateFieldNotNumber { field: got_field, .. }) if got_field == field
            ));
            let mut wrong_type = certificate.clone();
            wrong_type[field] = json!("0.5");
            assert!(matches!(
                validate_certificate(&wrong_type),
                Err(ConformalError::CertificateFieldNotNumber { field: got_field, .. }) if got_field == field
            ));
        }

        for bad_threshold in [-1.1, 1.1, 2.0] {
            let mut broken = certificate.clone();
            broken["threshold"] = json!(bad_threshold);
            assert!(matches!(
                validate_certificate(&broken),
                Err(ConformalError::ThresholdOutOfRange(_))
            ));
        }
        for good_threshold in [-1.0, 0.0, 1.0] {
            let mut good = certificate.clone();
            good["threshold"] = json!(good_threshold);
            assert!(validate_certificate(&good).is_ok());
        }

        for bad_coverage in [-0.1, 1.5] {
            let mut broken = certificate.clone();
            broken["coverage"] = json!(bad_coverage);
            assert!(matches!(
                validate_certificate(&broken),
                Err(ConformalError::CoverageOutOfRange(_))
            ));
        }
        for good_coverage in [0.0, 0.5, 1.0] {
            let mut good = certificate.clone();
            good["coverage"] = json!(good_coverage);
            assert!(validate_certificate(&good).is_ok());
        }

        for bad_gate in [json!("ok"), json!([]), json!(1), json!(true)] {
            let mut broken = certificate.clone();
            broken["gate"] = bad_gate;
            assert!(matches!(
                validate_certificate(&broken),
                Err(ConformalError::GateNotObject)
            ));
        }
        for good_gate in [json!(null), json!({"accepted": true, "worse": []})] {
            let mut good = certificate.clone();
            good["gate"] = good_gate;
            assert!(validate_certificate(&good).is_ok());
        }
        let mut missing_gate = certificate.clone();
        let _ = missing_gate.as_object_mut().expect("object").remove("gate");
        assert!(validate_certificate(&missing_gate).is_ok());

        for bad_groups in [json!(["a", "b"]), json!("groups"), json!(1)] {
            let mut broken = certificate.clone();
            broken["groups"] = bad_groups;
            assert!(matches!(
                validate_certificate(&broken),
                Err(ConformalError::GroupsNotObject)
            ));
        }
        for good_groups in [json!(null), json!({"all": {"n": 100}})] {
            let mut good = certificate.clone();
            good["groups"] = good_groups;
            assert!(validate_certificate(&good).is_ok());
        }
        let mut missing_groups = certificate.clone();
        let _ = missing_groups
            .as_object_mut()
            .expect("object")
            .remove("groups");
        assert!(validate_certificate(&missing_groups).is_ok());
    }
}
