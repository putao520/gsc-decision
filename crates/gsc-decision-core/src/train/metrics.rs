//! 训练/评估指标与 selective 曲线（REQ-TRAIN-METRICS-4）。
//!
//! 行为真源：`~/code/tools/decision-cascade/eval/calibration/metrics.py`、
//! `eval/calibration/selective.py`、`eval/benchmark/core.py` 与 `eval/risk/core.py`
//! （v1.16.4）。
//!
//! - `accuracy` / `confusion_counts`：分类预测对比与混淆计数；
//! - `expected_calibration_error`：10-bin ECE（`index = min(9, max(0, int(p * 10)))`）；
//! - `nll`：行主序概率矩阵的目标类负对数似然均值；
//! - selective：`risk_coverage_curve` / `aurc` / `eaurc` / `risk_at_coverage` /
//!   `coverage_at_risk` / `ranker_report` / `gate_compare`；
//! - `evaluate_heads`：按问题评估头并输出 [`EvalReport`]。
//!
//! 契约锚：REQ-TRAIN-METRICS-4；测试锚：TEST-TRAIN-1。

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::encoder::StateEncoder;
use crate::error::{ErrorCode, GscDecisionError};
use crate::heads::{DecisionHeads, Head};
use crate::question::QuestionSpec;
use crate::schema::DecisionResult;
use crate::train::heads::{
    encode_examples, labels_for_question, parse_label, LabelTarget, LabeledExample,
};

/// ECE 分箱数（REQ-TRAIN-METRICS-4 / REQ-STORE-STATS-4-AC02）。
pub const ECE_BINS: usize = 10;
/// NLL 概率下界（避免 `ln(0)`）。
pub const NLL_EPSILON: f64 = 1e-12;

/// hard gate 排序指标通用容忍度（`GATE_TOL`）。
pub const GATE_TOL: f64 = 0.0005;
/// hard gate 校准 ECE 容忍度。
pub const GATE_TOL_ECE: f64 = 0.02;
/// hard gate 校准 Brier 容忍度。
pub const GATE_TOL_BRIER: f64 = 0.01;

/// hard gate 指标定义（顺序即 `gate` 证书中的顺序）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateMetric {
    pub key: &'static str,
    pub lower_better: bool,
    pub tol: f64,
}

/// `eval/risk/run.py::GATE_RANKER_METRICS`：AURC/eAURC/coverage/ece/brier。
pub const RANKER_GATE_METRICS: [GateMetric; 6] = [
    GateMetric {
        key: "aurc",
        lower_better: true,
        tol: GATE_TOL,
    },
    GateMetric {
        key: "eaurc",
        lower_better: true,
        tol: GATE_TOL,
    },
    GateMetric {
        key: "coverage_at_5pct_risk",
        lower_better: false,
        tol: GATE_TOL,
    },
    GateMetric {
        key: "coverage_at_10pct_risk",
        lower_better: false,
        tol: GATE_TOL,
    },
    GateMetric {
        key: "ece",
        lower_better: true,
        tol: GATE_TOL_ECE,
    },
    GateMetric {
        key: "brier",
        lower_better: true,
        tol: GATE_TOL_BRIER,
    },
];

/// 每问题评估摘要（REQ-TRAIN-METRICS-4）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub n: usize,
    pub accuracy: f64,
    pub ece: f64,
}

/// 头评估的完整指标（含 Brier，用于温度校准门）。
#[derive(Clone, Debug, PartialEq)]
pub struct QuestionMetrics {
    pub n: usize,
    pub accuracy: f64,
    pub ece: f64,
    pub brier: f64,
}

/// 分类准确率：`predicted[i] == expected[i]` 的比例。
///
/// 值比较兼容 Python 语义：数字按 `f64` 比较、`bool` 与 `0`/`1` 数字相等、其余按
/// JSON 值相等。长度不一致 panic（对应参考实现 `ValueError`）；空输入返回 `0.0`。
pub fn accuracy(predicted: &[Value], expected: &[Value]) -> f64 {
    assert_eq!(
        predicted.len(),
        expected.len(),
        "accuracy: predicted len {} != expected len {}",
        predicted.len(),
        expected.len()
    );
    if predicted.is_empty() {
        return 0.0;
    }
    let hits = predicted
        .iter()
        .zip(expected.iter())
        .filter(|(left, right)| values_equal(left, right))
        .count();
    hits as f64 / predicted.len() as f64
}

fn values_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Bool(a), Value::Number(b)) => b.as_f64() == Some(if *a { 1.0 } else { 0.0 }),
        (Value::Number(a), Value::Bool(b)) => a.as_f64() == Some(if *b { 1.0 } else { 0.0 }),
        _ => left == right,
    }
}

/// 混淆计数矩阵：`matrix[expected][predicted]`（`n_classes × n_classes`）。
///
/// 长度不一致、`n_classes == 0` 或标签越界返回 `REQUEST_INVALID`。
pub fn confusion_counts(
    predicted: &[usize],
    expected: &[usize],
    n_classes: usize,
) -> Result<Vec<Vec<u64>>, GscDecisionError> {
    if predicted.len() != expected.len() {
        return Err(request_invalid(format!(
            "confusion_counts: predicted len {} != expected len {}",
            predicted.len(),
            expected.len()
        )));
    }
    if n_classes == 0 {
        return Err(request_invalid("confusion_counts: n_classes must be > 0"));
    }
    let mut matrix = vec![vec![0_u64; n_classes]; n_classes];
    for (prediction, target) in predicted.iter().zip(expected.iter()) {
        if *prediction >= n_classes || *target >= n_classes {
            return Err(request_invalid(format!(
                "confusion_counts: label out of range for n_classes={n_classes}: \
                 predicted={prediction}, expected={target}"
            )));
        }
        matrix[*target][*prediction] += 1;
    }
    Ok(matrix)
}

/// 10-bin 期望校准误差（`correct` 为每条预测是否正确）。
///
/// `index = min(9, max(0, int(p * 10)))`，`ECE = Σ (n_i / N)·|acc_i - conf_i|`；
/// 空输入返回 `0.0`；长度不一致 panic。
pub fn expected_calibration_error(confidences: &[f64], correct: &[bool]) -> f64 {
    assert_eq!(
        confidences.len(),
        correct.len(),
        "expected_calibration_error: confidences len {} != correct len {}",
        confidences.len(),
        correct.len()
    );
    let outcomes: Vec<f64> = correct
        .iter()
        .map(|flag| if *flag { 1.0 } else { 0.0 })
        .collect();
    ece_numeric(confidences, &outcomes)
}

/// 数值版 ECE（`outcomes` 为 `[0, 1]` 数值结果，供 noul / 错误概率使用）。
pub(crate) fn ece_numeric(confidences: &[f64], outcomes: &[f64]) -> f64 {
    assert_eq!(
        confidences.len(),
        outcomes.len(),
        "ece: confidences len {} != outcomes len {}",
        confidences.len(),
        outcomes.len()
    );
    if confidences.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; ECE_BINS];
    let mut outcome_sums = [0.0_f64; ECE_BINS];
    let mut confidence_sums = [0.0_f64; ECE_BINS];
    for (probability, outcome) in confidences.iter().zip(outcomes.iter()) {
        let scaled = probability * ECE_BINS as f64;
        let truncated = if scaled.is_finite() {
            scaled.trunc()
        } else {
            0.0
        };
        let index = truncated.clamp(0.0, (ECE_BINS - 1) as f64) as usize;
        counts[index] += 1;
        outcome_sums[index] += *outcome;
        confidence_sums[index] += *probability;
    }
    let total = confidences.len() as f64;
    let mut error = 0.0_f64;
    for index in 0..ECE_BINS {
        if counts[index] == 0 {
            continue;
        }
        let count = counts[index] as f64;
        let average_outcome = outcome_sums[index] / count;
        let average_confidence = confidence_sums[index] / count;
        error += count / total * (average_outcome - average_confidence).abs();
    }
    error
}

/// 二分类 Brier score：`mean((p - y)^2)`。
///
/// 长度不一致 panic；空输入返回 `0.0`。
pub fn binary_brier_score(probs: &[f64], outcomes: &[bool]) -> f64 {
    assert_eq!(
        probs.len(),
        outcomes.len(),
        "binary_brier_score: probs len {} != outcomes len {}",
        probs.len(),
        outcomes.len()
    );
    let numeric: Vec<f64> = outcomes
        .iter()
        .map(|flag| if *flag { 1.0 } else { 0.0 })
        .collect();
    brier_numeric(probs, &numeric)
}

pub(crate) fn brier_numeric(probs: &[f64], outcomes: &[f64]) -> f64 {
    if probs.is_empty() {
        return 0.0;
    }
    assert_eq!(probs.len(), outcomes.len(), "brier: shape mismatch");
    let total: f64 = probs
        .iter()
        .zip(outcomes.iter())
        .map(|(probability, outcome)| {
            let diff = probability - outcome;
            diff * diff
        })
        .sum();
    total / probs.len() as f64
}

/// 多类 Brier score：`mean_i Σ_k (p_ik - onehot_ik)^2`。
///
/// 空输入返回 `0.0`；行数与标签数不符或标签越界 panic。
pub fn multiclass_brier_score(probs: &[Vec<f64>], labels: &[usize]) -> f64 {
    assert_eq!(
        probs.len(),
        labels.len(),
        "multiclass_brier_score: probs rows {} != labels len {}",
        probs.len(),
        labels.len()
    );
    if probs.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for (row, label) in probs.iter().zip(labels.iter()) {
        assert!(
            *label < row.len(),
            "multiclass_brier_score: label {label} out of range for row len {}",
            row.len()
        );
        for (index, probability) in row.iter().enumerate() {
            let target = if index == *label { 1.0 } else { 0.0 };
            let diff = probability - target;
            total += diff * diff;
        }
    }
    total / probs.len() as f64
}

/// 期望等级均值：`mean_i Σ_k k·p_ik`（categorical `mean_expected_label`）。
///
/// 空输入返回 `0.0`。
pub fn mean_expected_label(probs: &[Vec<f64>]) -> f64 {
    if probs.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for row in probs {
        for (index, probability) in row.iter().enumerate() {
            total += index as f64 * probability;
        }
    }
    total / probs.len() as f64
}

/// 负对数似然均值：`probs` 为行主序 `[n, k]` 概率矩阵，`labels` 为每行目标类索引。
///
/// `n = labels.len()`、`k = probs.len() / n`；目标概率下界裁剪为 [`NLL_EPSILON`]。
/// 空输入返回 `0.0`；`probs` 长度不能被 `n` 整除、`k == 0` 或标签越界时 panic。
pub fn nll(probs: &[f64], labels: &[usize]) -> f64 {
    let n = labels.len();
    if n == 0 {
        return 0.0;
    }
    assert_eq!(
        probs.len() % n,
        0,
        "nll: probs len {} is not divisible by labels len {n}",
        probs.len()
    );
    let classes = probs.len() / n;
    assert!(classes > 0, "nll: probability matrix has no classes");
    let mut total = 0.0_f64;
    for (row, label) in labels.iter().enumerate() {
        assert!(
            *label < classes,
            "nll: label {label} out of range for {classes} classes"
        );
        let probability = probs[row * classes + *label].clamp(NLL_EPSILON, 1.0);
        total += -probability.ln();
    }
    total / n as f64
}

/// selective 风险–覆盖曲线：按 `scores` 从高到低（稳定排序）接受决策。
///
/// 返回 `(coverages, risks)`，长度 `n + 1`，首点为 `(0, 0)`；`risks[i]` 为前 `i`
/// 个接受决策中的错误率。空输入或长度不一致返回 `REQUEST_INVALID`。
pub fn risk_coverage_curve(
    scores: &[f64],
    correct: &[bool],
) -> Result<(Vec<f64>, Vec<f64>), GscDecisionError> {
    if scores.len() != correct.len() {
        return Err(request_invalid(format!(
            "scores len {} != correct len {}",
            scores.len(),
            correct.len()
        )));
    }
    let n = scores.len();
    if n == 0 {
        return Err(request_invalid("need at least one example"));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| scores[right].total_cmp(&scores[left]));
    let mut coverages = Vec::with_capacity(n + 1);
    let mut risks = Vec::with_capacity(n + 1);
    coverages.push(0.0);
    risks.push(0.0);
    let mut errors = 0.0_f64;
    for (position, &row) in order.iter().enumerate() {
        if !correct[row] {
            errors += 1.0;
        }
        let accepted = (position + 1) as f64;
        coverages.push(accepted / n as f64);
        risks.push(errors / accepted);
    }
    Ok((coverages, risks))
}

fn trapezoid(risks: &[f64], coverages: &[f64]) -> f64 {
    let mut area = 0.0_f64;
    for index in 0..risks.len().saturating_sub(1) {
        area += (coverages[index + 1] - coverages[index]) * (risks[index] + risks[index + 1]) / 2.0;
    }
    area
}

/// AURC：风险–覆盖曲线下面积（越低越好）。
pub fn aurc(scores: &[f64], correct: &[bool]) -> Result<f64, GscDecisionError> {
    let (coverages, risks) = risk_coverage_curve(scores, correct)?;
    Ok(trapezoid(&risks, &coverages))
}

/// 最优排序（先全部正确、后全部错误）的 AURC。
pub fn optimal_aurc(correct: &[bool]) -> Result<f64, GscDecisionError> {
    if correct.is_empty() {
        return Err(request_invalid("need at least one example"));
    }
    let n = correct.len();
    let correct_count = correct.iter().filter(|flag| **flag).count();
    let mut coverages = Vec::with_capacity(n + 1);
    let mut risks = Vec::with_capacity(n + 1);
    coverages.push(0.0);
    risks.push(0.0);
    let mut errors = 0.0_f64;
    for index in 0..n {
        if index >= correct_count {
            errors += 1.0;
        }
        coverages.push((index + 1) as f64 / n as f64);
        risks.push(errors / (index + 1) as f64);
    }
    Ok(trapezoid(&risks, &coverages))
}

/// eAURC：`aurc - optimal_aurc`（0 为理想排序器）。
pub fn eaurc(scores: &[f64], correct: &[bool]) -> Result<f64, GscDecisionError> {
    let value = aurc(scores, correct)?;
    let optimal = optimal_aurc(correct)?;
    Ok(value - optimal)
}

/// 给定覆盖率的风险：`np.interp(coverage, coverages, risks)` 语义线性插值。
pub fn risk_at_coverage(
    scores: &[f64],
    correct: &[bool],
    coverage: f64,
) -> Result<f64, GscDecisionError> {
    if !(coverage.is_finite() && (0.0..=1.0).contains(&coverage)) {
        return Err(request_invalid(format!(
            "coverage must be in [0, 1], got {coverage}"
        )));
    }
    let (coverages, risks) = risk_coverage_curve(scores, correct)?;
    let last = coverages.len() - 1;
    if coverage <= coverages[0] {
        return Ok(risks[0]);
    }
    if coverage >= coverages[last] {
        return Ok(risks[last]);
    }
    for index in 0..last {
        let left = coverages[index];
        let right = coverages[index + 1];
        if coverage >= left && coverage <= right {
            let influence = (coverage - left) / (right - left);
            return Ok(risks[index] + influence * (risks[index + 1] - risks[index]));
        }
    }
    Ok(risks[last])
}

/// 最大覆盖率使风险不超过 `max_risk`（风险预算下的本地接受比例）。
pub fn coverage_at_risk(
    scores: &[f64],
    correct: &[bool],
    max_risk: f64,
) -> Result<f64, GscDecisionError> {
    if !(max_risk.is_finite() && (0.0..=1.0).contains(&max_risk)) {
        return Err(request_invalid(format!(
            "max_risk must be in [0, 1], got {max_risk}"
        )));
    }
    let (coverages, risks) = risk_coverage_curve(scores, correct)?;
    let mut best = 0.0_f64;
    for (coverage, risk) in coverages.iter().zip(risks.iter()) {
        if *risk <= max_risk {
            best = *coverage;
        }
    }
    Ok(best)
}

/// `ranker_report`：给定「决策正确」分数与正确标签，返回 AURC/eAURC/coverage/ece/brier。
///
/// 参考实现把 `scores` 视为「越高效可靠」，并用 `error_prob = 1 - score` 与
/// `errors = 1 - correct` 计算错误概率的 ECE/Brier。
pub fn ranker_report(scores: &[f64], correct: &[bool]) -> Result<Value, GscDecisionError> {
    if scores.len() != correct.len() {
        return Err(request_invalid(format!(
            "scores len {} != correct len {}",
            scores.len(),
            correct.len()
        )));
    }
    if scores.is_empty() {
        return Err(request_invalid("need at least one example"));
    }
    let error_prob: Vec<f64> = scores.iter().map(|score| 1.0 - score).collect();
    let errors: Vec<f64> = correct
        .iter()
        .map(|flag| if *flag { 0.0 } else { 1.0 })
        .collect();
    let mut map = Map::new();
    map.insert("aurc".to_string(), Value::from(aurc(scores, correct)?));
    map.insert("eaurc".to_string(), Value::from(eaurc(scores, correct)?));
    map.insert(
        "coverage_at_5pct_risk".to_string(),
        Value::from(coverage_at_risk(scores, correct, 0.05)?),
    );
    map.insert(
        "coverage_at_10pct_risk".to_string(),
        Value::from(coverage_at_risk(scores, correct, 0.10)?),
    );
    map.insert(
        "ece".to_string(),
        Value::from(ece_numeric(&error_prob, &errors)),
    );
    map.insert(
        "brier".to_string(),
        Value::from(brier_numeric(&error_prob, &errors)),
    );
    Ok(Value::Object(map))
}

/// hard gate 对比 `candidate` 与 `baseline` 指标（只接受不劣于 baseline 的候选）。
///
/// 返回 `(accepted, worse, excess)`：
/// - `worse` 为超限指标说明（`"{key}: {cand:.4} {>/<} {base:.4}±{tol:g}"`）；
/// - `excess` 为每指标超出容忍度的裕量（正值为超出容忍度的回归）。
pub fn gate_compare(
    baseline: &Value,
    candidate: &Value,
    metrics: &[GateMetric],
) -> Result<(bool, Vec<String>, IndexMap<String, Value>), GscDecisionError> {
    let baseline_object = baseline
        .as_object()
        .ok_or_else(|| request_invalid("baseline metrics must be a JSON object"))?;
    let candidate_object = candidate
        .as_object()
        .ok_or_else(|| request_invalid("candidate metrics must be a JSON object"))?;
    let mut worse = Vec::new();
    let mut excess = IndexMap::with_capacity(metrics.len());
    for metric in metrics {
        let base = baseline_object.get(metric.key).and_then(Value::as_f64);
        let cand = candidate_object.get(metric.key).and_then(Value::as_f64);
        let (Some(base), Some(cand)) = (base, cand) else {
            continue;
        };
        let limit = metric.tol;
        let bad = if metric.lower_better {
            cand > base + limit
        } else {
            cand < base - limit
        };
        if bad {
            let relation = if metric.lower_better { ">" } else { "<" };
            worse.push(format!(
                "{}: {:.4} {} {:.4}±{}",
                metric.key, cand, relation, base, limit
            ));
        }
        let margin = if metric.lower_better {
            cand - base
        } else {
            base - cand
        };
        excess.insert(metric.key.to_string(), Value::from(margin - limit));
    }
    Ok((worse.is_empty(), worse, excess))
}

/// 单问题完整指标（accuracy / top-label 或 noul ECE / Brier）。
///
/// `features` 与 `labels` 长度必须一致；空输入返回全 0 指标。`head.forward` 已应用
/// 温度缩放，因此本函数直接反映当前温度下的表现。
pub(crate) fn question_metrics(
    head: &Head,
    spec: &QuestionSpec,
    features: &[Vec<f32>],
    labels: &[Value],
) -> Result<QuestionMetrics, GscDecisionError> {
    if features.len() != labels.len() {
        return Err(request_invalid(format!(
            "features rows {} != labels len {}",
            features.len(),
            labels.len()
        )));
    }
    let n = labels.len();
    if n == 0 {
        return Ok(QuestionMetrics {
            n: 0,
            accuracy: 0.0,
            ece: 0.0,
            brier: 0.0,
        });
    }
    let mut correct_count = 0usize;
    let mut confidences = Vec::with_capacity(n);
    let mut outcomes = Vec::with_capacity(n);
    let mut brier_total = 0.0_f64;
    for (row, label_value) in features.iter().zip(labels.iter()) {
        let target = parse_label(spec, label_value)?;
        let decision = head.forward(row)?;
        match (spec, decision, target) {
            (
                QuestionSpec::Noul { .. },
                DecisionResult::Noul(result),
                LabelTarget::Noul(expected),
            ) => {
                let probability = result.noul;
                let predicted = if probability >= 0.5 { 1.0 } else { 0.0 };
                let is_correct = predicted == expected;
                if is_correct {
                    correct_count += 1;
                }
                confidences.push(probability);
                outcomes.push(expected);
                let diff = probability - expected;
                brier_total += diff * diff;
            }
            (
                QuestionSpec::Choice { options, .. },
                DecisionResult::Choice(result),
                LabelTarget::Class(index),
            ) => {
                if index >= options.len() {
                    return Err(request_invalid(format!(
                        "choice label index {index} out of range for {} options",
                        options.len()
                    )));
                }
                let probabilities = ordered_probabilities(&result.probabilities, options)?;
                let (predicted, confidence) = argmax_first(&probabilities);
                let is_correct = predicted == index;
                if is_correct {
                    correct_count += 1;
                }
                confidences.push(confidence);
                outcomes.push(if is_correct { 1.0 } else { 0.0 });
                brier_total += one_hot_brier(&probabilities, index);
            }
            (
                QuestionSpec::Score { levels, .. },
                DecisionResult::Score(result),
                LabelTarget::Class(index),
            ) => {
                if index >= levels.len() {
                    return Err(request_invalid(format!(
                        "score label index {index} out of range for {} levels",
                        levels.len()
                    )));
                }
                let probabilities = ordered_probabilities(&result.probabilities, levels)?;
                let (predicted, confidence) = argmax_first(&probabilities);
                let is_correct = predicted == index;
                if is_correct {
                    correct_count += 1;
                }
                confidences.push(confidence);
                outcomes.push(if is_correct { 1.0 } else { 0.0 });
                brier_total += one_hot_brier(&probabilities, index);
            }
            _ => return Err(internal_error("decision type does not match question spec")),
        }
    }
    let n_f64 = n as f64;
    Ok(QuestionMetrics {
        n,
        accuracy: correct_count as f64 / n_f64,
        ece: ece_numeric(&confidences, &outcomes),
        brier: brier_total / n_f64,
    })
}

fn ordered_probabilities(
    probabilities: &IndexMap<String, f64>,
    keys: &[String],
) -> Result<Vec<f64>, GscDecisionError> {
    let mut ordered = Vec::with_capacity(keys.len());
    for key in keys {
        let value = probabilities.get(key).copied().ok_or_else(|| {
            internal_error(format!("decision probabilities missing label {key:?}"))
        })?;
        ordered.push(value);
    }
    Ok(ordered)
}

fn argmax_first(probabilities: &[f64]) -> (usize, f64) {
    let mut best_index = 0usize;
    let mut best = probabilities.first().copied().unwrap_or(0.0);
    for (index, value) in probabilities.iter().enumerate().skip(1) {
        if *value > best {
            best = *value;
            best_index = index;
        }
    }
    (best_index, best)
}

fn one_hot_brier(probabilities: &[f64], target: usize) -> f64 {
    let mut total = 0.0_f64;
    for (index, probability) in probabilities.iter().enumerate() {
        let expected = if index == target { 1.0 } else { 0.0 };
        let diff = probability - expected;
        total += diff * diff;
    }
    total
}

/// 按问题评估已训练头：返回每问题 [`EvalReport`]（顺序同 `questions`）。
///
/// 特征由 `build_prompt(state, spec)` 经 `encoder` 编码；标签解析与头前向与
/// [`crate::train::heads::train_heads`] 一致。缺失问题头或标签非法返回
/// `REQUEST_INVALID`。
pub fn evaluate_heads(
    heads: &DecisionHeads,
    encoder: &dyn StateEncoder,
    questions: &IndexMap<String, QuestionSpec>,
    examples: &[LabeledExample],
) -> Result<IndexMap<String, EvalReport>, GscDecisionError> {
    let features = encode_examples(encoder, questions, examples, heads.dim)?;
    let mut reports = IndexMap::with_capacity(questions.len());
    for (name, spec) in questions {
        let head = heads.heads.get(name).ok_or_else(|| {
            request_invalid(format!("decision heads have no head for question {name:?}"))
        })?;
        let rows = features
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing features for question {name:?}")))?;
        let labels = labels_for_question(examples, name)?;
        let metrics = question_metrics(head, spec, rows, &labels)?;
        reports.insert(
            name.clone(),
            EvalReport {
                n: metrics.n,
                accuracy: metrics.accuracy,
                ece: metrics.ece,
            },
        );
    }
    Ok(reports)
}

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn internal_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::Internal, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::QuestionSpec;
    use crate::train::heads::{LabeledExample, TrainConfig};
    use serde_json::json;

    fn assert_close(left: f64, right: f64, eps: f64) {
        assert!(
            (left - right).abs() <= eps,
            "expected {left} ≈ {right} (eps {eps})"
        );
    }

    struct MarkerEncoder {
        dim: usize,
    }

    impl StateEncoder for MarkerEncoder {
        fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
            Ok(states
                .iter()
                .map(|state| {
                    let mut row = vec![0.0_f32; self.dim];
                    if state.contains("zzalpha") {
                        row[0] = 1.0;
                    } else if state.contains("zzbeta") {
                        row[1] = 1.0;
                    } else {
                        row[self.dim - 1] = 1.0;
                    }
                    row
                })
                .collect())
        }

        fn feature_dim(&self) -> usize {
            self.dim
        }

        fn name(&self) -> &str {
            "marker"
        }
    }

    #[test]
    fn accuracy_and_confusion_counts() {
        let predicted = vec![json!("a"), json!("b"), json!("a"), json!(true)];
        let expected = vec![json!("a"), json!("a"), json!("a"), json!(1)];
        assert_close(accuracy(&predicted, &expected), 0.75, 1e-12);
        assert_close(accuracy(&[json!("x")], &[json!("y")]), 0.0, 1e-12);
        assert_close(accuracy(&[], &[]), 0.0, 1e-12);

        let matrix = confusion_counts(&[0, 2, 0], &[0, 0, 2], 3).expect("confusion matrix");
        assert_eq!(matrix[0][0], 1);
        assert_eq!(matrix[0][2], 1);
        assert_eq!(matrix[2][0], 1);
        assert_eq!(matrix[1][1], 0);

        assert!(matches!(
            confusion_counts(&[0], &[0], 0),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        assert!(matches!(
            confusion_counts(&[2], &[2], 2),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        assert!(matches!(
            confusion_counts(&[0, 1], &[0], 2),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
    }

    #[test]
    fn ece_and_brier_metrics() {
        assert_close(expected_calibration_error(&[], &[]), 0.0, 1e-12);
        assert_close(
            expected_calibration_error(&[1.0, 0.0], &[true, false]),
            0.0,
            1e-12,
        );
        assert_close(
            expected_calibration_error(&[0.9; 10], &[false; 10]),
            0.9,
            1e-12,
        );
        // 0.1 → bin 1（int(1.0)），0.099 → bin 0。
        assert_close(
            expected_calibration_error(&[0.1, 0.099], &[true, false]),
            0.4995,
            1e-9,
        );
        // p=1.0 归入 bin 9。
        assert_close(expected_calibration_error(&[1.0], &[false]), 1.0, 1e-12);

        assert_close(binary_brier_score(&[0.8, 0.2], &[true, false]), 0.04, 1e-12);
        assert_close(binary_brier_score(&[], &[]), 0.0, 1e-12);
        assert_close(
            multiclass_brier_score(&[vec![0.8, 0.2], vec![0.1, 0.9]], &[0, 1]),
            0.05,
            1e-12,
        );
        assert_close(
            mean_expected_label(&[vec![0.8, 0.2], vec![0.1, 0.9]]),
            0.55,
            1e-12,
        );
    }

    #[test]
    fn nll_metrics() {
        assert_close(nll(&[], &[]), 0.0, 1e-12);
        let flat = vec![0.9, 0.1, 0.2, 0.8];
        let expected = (-(0.9_f64.ln()) - (0.8_f64.ln())) / 2.0;
        assert_close(nll(&flat, &[0, 1]), expected, 1e-12);
        // 二分类：每行 [class0, class1]，标签 1 取 0.3/0.4。
        assert_close(
            nll(&[0.7, 0.3, 0.4, 0.6], &[1, 0]),
            (-0.3_f64.ln() - 0.4_f64.ln()) / 2.0,
            1e-12,
        );
        // 下界裁剪避免 ln(0)。
        assert_close(nll(&[0.0], &[0]), -(NLL_EPSILON.ln()), 1e-12);
        assert_close(nll(&[5.0], &[0]), 0.0, 1e-12);
    }

    #[test]
    fn selective_curves_and_gate_compare() {
        let scores = [0.9, 0.8, 0.1];
        let correct = [false, true, false];
        let aurc_value = aurc(&scores, &correct).expect("aurc");
        assert_close(aurc_value, 11.0 / 18.0, 1e-9);
        let optimal = optimal_aurc(&correct).expect("optimal");
        assert_close(optimal, 5.0 / 18.0, 1e-9);
        assert_close(eaurc(&scores, &correct).expect("eaurc"), 1.0 / 3.0, 1e-9);
        assert_close(
            coverage_at_risk(&scores, &correct, 0.6).expect("coverage_at_risk"),
            2.0 / 3.0,
            1e-12,
        );
        assert_close(
            risk_at_coverage(&scores, &correct, 0.5).expect("risk_at_coverage"),
            0.75,
            1e-12,
        );
        assert!(matches!(
            risk_at_coverage(&scores, &correct, 1.5),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        assert!(matches!(
            aurc(&[], &[]),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));

        let report = ranker_report(&scores, &correct).expect("ranker_report");
        for key in [
            "aurc",
            "eaurc",
            "coverage_at_5pct_risk",
            "coverage_at_10pct_risk",
            "ece",
            "brier",
        ] {
            assert!(
                report.get(key).and_then(Value::as_f64).is_some(),
                "missing {key}"
            );
        }

        let baseline = json!({
            "aurc": 0.5,
            "eaurc": 0.3,
            "coverage_at_5pct_risk": 0.5,
            "coverage_at_10pct_risk": 0.6,
            "ece": 0.05,
            "brier": 0.1,
        });
        let within_tolerance = json!({
            "aurc": 0.5004,
            "eaurc": 0.3001,
            "coverage_at_5pct_risk": 0.4997,
            "coverage_at_10pct_risk": 0.5999,
            "ece": 0.069,
            "brier": 0.109,
        });
        let (accepted, worse, excess) =
            gate_compare(&baseline, &within_tolerance, &RANKER_GATE_METRICS).expect("gate_compare");
        assert!(accepted, "within tolerance should pass: {worse:?}");
        assert!(excess["aurc"].as_f64().expect("aurc excess") < 0.0);

        let regressed = json!({
            "aurc": 0.501,
            "eaurc": 0.3001,
            "coverage_at_5pct_risk": 0.5,
            "coverage_at_10pct_risk": 0.6,
            "ece": 0.05,
            "brier": 0.1,
        });
        let (accepted, worse, excess) =
            gate_compare(&baseline, &regressed, &RANKER_GATE_METRICS).expect("gate_compare");
        assert!(!accepted);
        assert!(worse.iter().any(|reason| reason.starts_with("aurc:")));
        assert_close(excess["aurc"].as_f64().expect("aurc excess"), 0.0005, 1e-12);
    }

    #[test]
    fn selective_curve_errors_and_all_correct_identity() {
        assert!(matches!(
            coverage_at_risk(&[0.5], &[true], 1.5),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        assert!(matches!(
            coverage_at_risk(&[0.5, 0.6], &[true], 0.5),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        assert!(matches!(
            optimal_aurc(&[]),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        let all_correct = [true, true, true];
        let scores = [0.1, 0.2, 0.3];
        assert_close(aurc(&scores, &all_correct).expect("aurc"), 0.0, 1e-12);
        assert_close(eaurc(&scores, &all_correct).expect("eaurc"), 0.0, 1e-12);
        assert_close(
            risk_at_coverage(&scores, &all_correct, 1.0).expect("risk at 1"),
            0.0,
            1e-12,
        );
    }

    #[test]
    fn confusion_counts_diagonal_and_perfect_prediction() {
        let labels = [0usize, 0, 1, 1, 2, 2, 2];
        let matrix = confusion_counts(&labels, &labels, 3).expect("confusion");
        assert_eq!(matrix[0][0], 2);
        assert_eq!(matrix[1][1], 2);
        assert_eq!(matrix[2][2], 3);
        assert_eq!(matrix[0][1], 0);
        assert_eq!(matrix[1][2], 0);
        let hits: u64 = (0..3).map(|index| matrix[index][index]).sum();
        assert_eq!(hits, labels.len() as u64);
    }

    #[test]
    fn ece_numeric_agrees_with_bool_api() {
        let confidences = [0.9, 0.6, 0.2, 0.05];
        let correct = [true, false, true, false];
        let outcomes = [1.0, 0.0, 1.0, 0.0];
        assert_close(
            expected_calibration_error(&confidences, &correct),
            ece_numeric(&confidences, &outcomes),
            1e-12,
        );
        assert_close(
            binary_brier_score(&[0.8, 0.3], &[true, false]),
            brier_numeric(&[0.8, 0.3], &[1.0, 0.0]),
            1e-12,
        );
        assert_close(mean_expected_label(&[]), 0.0, 1e-12);
    }

    #[test]
    fn evaluate_heads_rejects_missing_head_and_bad_features() {
        let mut questions = IndexMap::new();
        questions.insert(
            "tone".to_string(),
            QuestionSpec::Noul {
                instructions: "positive?".to_string(),
                criteria: None,
            },
        );
        let examples = vec![LabeledExample {
            state: "zzalpha".to_string(),
            labels: [("tone".to_string(), json!(1))].into_iter().collect(),
        }];
        let encoder = MarkerEncoder { dim: 2 };
        let mut heads = DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("heads");
        heads.heads.shift_remove("tone");
        let error = evaluate_heads(&heads, &encoder, &questions, &examples)
            .expect_err("missing head must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let wrong_dim_encoder = MarkerEncoder { dim: 3 };
        let heads = DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("heads");
        let error = evaluate_heads(&heads, &wrong_dim_encoder, &questions, &examples)
            .expect_err("feature dim mismatch must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn evaluate_heads_supports_choice_and_score_questions() {
        let mut questions = IndexMap::new();
        questions.insert(
            "route".to_string(),
            QuestionSpec::Choice {
                instructions: "which route?".to_string(),
                options: vec!["left".to_string(), "right".to_string()],
                criteria: None,
            },
        );
        questions.insert(
            "grade".to_string(),
            QuestionSpec::Score {
                instructions: "which grade?".to_string(),
                levels: vec!["low".to_string(), "high".to_string()],
                criteria: None,
            },
        );
        let examples = vec![
            LabeledExample {
                state: "zzalpha".to_string(),
                labels: [
                    ("route".to_string(), json!("left")),
                    ("grade".to_string(), json!(1)),
                ]
                .into_iter()
                .collect(),
            },
            LabeledExample {
                state: "zzbeta".to_string(),
                labels: [
                    ("route".to_string(), json!("right")),
                    ("grade".to_string(), json!(0)),
                ]
                .into_iter()
                .collect(),
            },
        ];
        let encoder = MarkerEncoder { dim: 2 };
        let heads =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded heads");
        let reports = evaluate_heads(&heads, &encoder, &questions, &examples).expect("eval");
        for name in ["route", "grade"] {
            let report = reports.get(name).expect("question report");
            assert_eq!(report.n, 2);
            assert!((0.0..=1.0).contains(&report.accuracy), "{name} accuracy");
            assert!((0.0..=1.0).contains(&report.ece), "{name} ece");
        }
    }

    #[test]
    fn evaluate_heads_reports_per_question_metrics() {
        let mut questions = IndexMap::new();
        questions.insert(
            "tone".to_string(),
            QuestionSpec::Noul {
                instructions: "positive?".to_string(),
                criteria: None,
            },
        );
        let examples = vec![
            LabeledExample {
                state: "zzalpha".to_string(),
                labels: [("tone".to_string(), json!(1))].into_iter().collect(),
            },
            LabeledExample {
                state: "zzbeta".to_string(),
                labels: [("tone".to_string(), json!(0))].into_iter().collect(),
            },
        ];
        let encoder = MarkerEncoder { dim: 2 };
        let config = TrainConfig {
            dim: 2,
            steps: 250,
            lr: 0.1,
            seed: 0,
            choice_head: "linear".to_string(),
            l2: 0.0,
        };
        let heads = crate::train::heads::train_heads(&encoder, &questions, &examples, &config)
            .expect("train_heads");
        let reports = evaluate_heads(&heads, &encoder, &questions, &examples).expect("eval");
        let report = reports.get("tone").expect("tone report");
        assert_eq!(report.n, 2);
        assert_close(report.accuracy, 1.0, 1e-12);
        assert!(report.ece >= 0.0 && report.ece <= 1.0);

        let empty = evaluate_heads(&heads, &encoder, &questions, &[]).expect("empty eval");
        assert_eq!(empty["tone"].n, 0);
        assert_close(empty["tone"].accuracy, 0.0, 1e-12);
        assert_close(empty["tone"].ece, 0.0, 1e-12);

        let summary = crate::train::evaluate(&heads, &encoder, &questions, &examples)
            .expect("evaluate summary");
        assert_eq!(summary.n, 2);
        assert_close(summary.overall_accuracy, 1.0, 1e-12);
    }
}
