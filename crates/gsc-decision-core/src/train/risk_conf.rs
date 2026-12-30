//! 风险模型与 conformal 证书拟合（REQ-TRAIN-RISKCONF-3）。
//!
//! 行为真源：`~/code/tools/decision-cascade/training/recipe/risk.py`、
//! `eval/risk/run.py`、`eval/risk/core.py`、`eval/conformal/run.py`、
//! `eval/conformal/core.py` 与 `src/conformal.py`（v1.16.4）。
//!
//! - `fit_risk_model`：`features_matrix(decisions)` + `fit_logistic(errors = 1 - correct, C)`，
//!   输出绑定 [`FEATURE_NAMES`] 的 [`ErrorRiskModel`]；
//! - `risk_gate_certificate`：hard gate 对比风险排序与置信度排序
//!   （AURC/eAURC/coverage@5%/10%/ECE/Brier，及 `excess`）；
//! - `fit_conformal_certificate`：`scores = P(error)` 不确定性分数 +
//!   [`crate::conformal::selective_certificate`] 生成 `conformal.json` 证书；
//! - `evaluate_conformal_gate`：证书在测试切片上的「不伤害」门
//!   （`gate.test{n,coverage,risk,accuracy,baseline_risk,groups}`）。
//!
//! 契约锚：REQ-TRAIN-RISKCONF-3；测试锚：TEST-TRAIN-1。

use std::collections::BTreeSet;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::conformal::{selective_certificate, validate_certificate};
use crate::error::{ErrorCode, GscDecisionError};
use crate::risk::{features_matrix, fit_logistic, ErrorRiskModel, FEATURE_NAMES};
use crate::schema::DecisionResult;
use crate::train::metrics::{gate_compare, ranker_report, risk_at_coverage, RANKER_GATE_METRICS};

/// 风险逻辑回归默认迭代上限（参考 `src/risk.py::fit_logistic(max_iter=100)`）。
pub const RISK_FIT_MAX_ITER: usize = 100;
/// 风险逻辑回归默认收敛容差（参考 `src/risk.py::fit_logistic(tol=1e-8)`）。
pub const RISK_FIT_TOL: f64 = 1e-8;
/// conformal 门默认容忍度（参考 `eval/conformal/core.py::evaluate_certificate`）。
pub const CONFORMAL_GATE_TOL: f64 = 0.01;

/// 拟合 `P(error)` 风险模型（REQ-TRAIN-RISKCONF-3）。
///
/// 标签为错误标签 `1 - correct`；`c` 为 L2 强度（必须 `> 0`，参考默认
/// [`crate::risk::RISK_C_DEFAULT`]）。样本不足 2 条或长度不一致返回
/// `REQUEST_INVALID`；全正确/全错误的退化为常数模型（权重 0）。
///
/// # Panics
/// 内部 `fit_logistic` 仅在 `c <= 0` 时 panic；本函数先校验，因此不会触发。
pub fn fit_risk_model(
    decisions: &[DecisionResult],
    correct: &[bool],
    c: f64,
) -> Result<ErrorRiskModel, GscDecisionError> {
    if decisions.len() != correct.len() {
        return Err(request_invalid(format!(
            "decisions len {} != correct len {}",
            decisions.len(),
            correct.len()
        )));
    }
    if decisions.len() < 2 {
        return Err(request_invalid(format!(
            "need at least 2 examples to fit a risk model, got {}",
            decisions.len()
        )));
    }
    if !(c.is_finite() && c > 0.0) {
        return Err(request_invalid(format!(
            "risk model L2 strength C must be > 0, got {c}"
        )));
    }
    let features = features_matrix(decisions);
    let errors: Vec<f64> = correct
        .iter()
        .map(|flag| if *flag { 0.0 } else { 1.0 })
        .collect();
    let (weights, bias) = fit_logistic(&features, &errors, c, RISK_FIT_MAX_ITER, RISK_FIT_TOL);
    let feature_names: Vec<String> = FEATURE_NAMES.iter().map(|name| name.to_string()).collect();
    Ok(ErrorRiskModel::new(weights, bias, feature_names, None))
}

/// 拟合风险模型并附带 hard gate 证书（将 gate 写入模型）：
///
/// 返回 `(model, gate)`；`gate` 形状同参考 `risk.json` 的 `gate` 字段
/// （`accepted`/`worse`/`baseline`/`candidate`/`tol`/`tolerances`/`excess`/`metrics`）。
///
/// 注意：参考脚本在 val 上拟合、在 test 上算 gate；本函数在传入的同一批数据上
/// 计算，调用方需要独立的测试切片时应直接调用 [`risk_gate_certificate`]。
pub fn fit_risk_model_with_gate(
    decisions: &[DecisionResult],
    correct: &[bool],
    c: f64,
) -> Result<(ErrorRiskModel, Value), GscDecisionError> {
    let mut model = fit_risk_model(decisions, correct, c)?;
    let gate = risk_gate_certificate(decisions, correct, &model)?;
    model.gate = Some(gate.clone());
    Ok((model, gate))
}

/// hard gate 证书：`risk_model` 排序对比 `confidence` 排序（REQ-TRAIN-RISKCONF-3）。
///
/// `confidence` 分数为 `decision.confidence()`；`risk_model` 分数为
/// `1 - model.predict_error(decision)`（均为「越高越可靠」）；指标与容忍度见
/// [`RANKER_GATE_METRICS`]。返回 `risk.json` 的 `gate` 字段形状。
///
/// 与参考实现的差异：未计算 bootstrap CI（`ci` 字段），只输出点估计与 gate。
pub fn risk_gate_certificate(
    decisions: &[DecisionResult],
    correct: &[bool],
    model: &ErrorRiskModel,
) -> Result<Value, GscDecisionError> {
    if decisions.len() != correct.len() {
        return Err(request_invalid(format!(
            "decisions len {} != correct len {}",
            decisions.len(),
            correct.len()
        )));
    }
    if decisions.is_empty() {
        return Err(request_invalid("need at least one example"));
    }
    let confidence_scores: Vec<f64> = decisions
        .iter()
        .map(|decision| decision.confidence().clamp(0.0, 1.0))
        .collect();
    let risk_scores: Vec<f64> = decisions
        .iter()
        .map(|decision| (1.0 - model.predict_error(decision)).clamp(0.0, 1.0))
        .collect();
    let confidence_report = ranker_report(&confidence_scores, correct)?;
    let risk_report = ranker_report(&risk_scores, correct)?;
    let (accepted, worse, excess) =
        gate_compare(&confidence_report, &risk_report, &RANKER_GATE_METRICS)?;

    let mut tolerances = Map::new();
    for metric in RANKER_GATE_METRICS.iter() {
        tolerances.insert(metric.key.to_string(), Value::from(metric.tol));
    }
    let mut metrics = Map::new();
    metrics.insert("confidence".to_string(), confidence_report);
    metrics.insert("risk_model".to_string(), risk_report);
    let mut excess_map = Map::new();
    for (key, value) in excess {
        excess_map.insert(key, value);
    }

    let mut gate = Map::new();
    gate.insert("accepted".to_string(), Value::from(accepted));
    gate.insert(
        "worse".to_string(),
        Value::Array(worse.into_iter().map(Value::String).collect()),
    );
    gate.insert(
        "baseline".to_string(),
        Value::String("confidence".to_string()),
    );
    gate.insert(
        "candidate".to_string(),
        Value::String("risk_model".to_string()),
    );
    gate.insert("tol".to_string(), Value::from(RANKER_GATE_METRICS[0].tol));
    gate.insert("tolerances".to_string(), Value::Object(tolerances));
    gate.insert("excess".to_string(), Value::Object(excess_map));
    gate.insert("metrics".to_string(), Value::Object(metrics));
    Ok(Value::Object(gate))
}

/// 预测类别概率（与 `store::feedback::predicted_probability` 同语义，避免 `store`
/// feature 关闭时不可用）：`noul` 取所选侧概率，`choice`/`score` 取分布最大值。
pub fn predicted_probability(decision: &DecisionResult) -> f64 {
    match decision {
        DecisionResult::Noul(result) => {
            let value = if result.noul >= 0.5 {
                result.noul
            } else {
                1.0 - result.noul
            };
            value.clamp(0.0, 1.0)
        }
        DecisionResult::Choice(result) => {
            max_probability_or_confidence(&result.probabilities, result.confidence)
        }
        DecisionResult::Score(result) => {
            max_probability_or_confidence(&result.probabilities, result.confidence)
        }
    }
}

fn max_probability_or_confidence(probabilities: &IndexMap<String, f64>, confidence: f64) -> f64 {
    if probabilities.is_empty() {
        return confidence.clamp(0.0, 1.0);
    }
    let mut highest = f64::NEG_INFINITY;
    for value in probabilities.values() {
        if *value > highest {
            highest = *value;
        }
    }
    if highest == f64::NEG_INFINITY {
        confidence.clamp(0.0, 1.0)
    } else {
        highest.clamp(0.0, 1.0)
    }
}

/// 决策的不确定性分数 `1 - P(correct)`（`P(error)` 的置信度替代）。
pub fn conformal_uncertainty_score(decision: &DecisionResult) -> f64 {
    (1.0 - predicted_probability(decision)).clamp(0.0, 1.0)
}

/// 按决策计算全部不确定性分数（顺序与 `decisions` 一致）。
pub fn conformal_uncertainty_scores(decisions: &[DecisionResult]) -> Vec<f64> {
    decisions.iter().map(conformal_uncertainty_score).collect()
}

/// 风险模型预测的错误概率 `P(error)`，用作参考实现中的 conformal 分数。
pub fn conformal_scores_from_risk_model(
    model: &ErrorRiskModel,
    decisions: &[DecisionResult],
) -> Vec<f64> {
    decisions
        .iter()
        .map(|decision| model.predict_error(decision).clamp(0.0, 1.0))
        .collect()
}

/// 由已算好的 `scores`（`P(error)`，越大越不可靠）生成 conformal 证书。
///
/// 直接委托 [`crate::conformal::selective_certificate`]；参数/长度错误映射为
/// `REQUEST_INVALID`。
pub fn fit_conformal_certificate_from_scores(
    scores: &[f64],
    correct: &[bool],
    groups: Option<&[String]>,
    alpha: f64,
    delta: f64,
    min_coverage: f64,
    grid_points: usize,
) -> Result<Value, GscDecisionError> {
    let correct_bits: Vec<u8> = correct.iter().map(|flag| u8::from(*flag)).collect();
    selective_certificate(
        scores,
        &correct_bits,
        groups,
        alpha,
        delta,
        min_coverage,
        grid_points,
    )
    .map_err(|error| request_invalid(error.to_string()))
}

/// 拟合 conformal 证书（REQ-TRAIN-RISKCONF-3）。
///
/// `scores` 使用 [`conformal_uncertainty_score`]（`1 - predicted_probability`）作为
/// 不确定性分数，`groups` 为问题名（按组 Bonferroni 分摊 `delta`），阈值网格
/// `grid_points`（参考默认 101）。返回通过 [`validate_certificate`] 的证书 JSON。
///
/// 参考实现使用风险模型 `P(error)` 作为分数；需要完全对齐时用
/// [`fit_conformal_certificate_with_model`]。
pub fn fit_conformal_certificate(
    decisions: &[DecisionResult],
    correct: &[bool],
    groups: Option<&[String]>,
    alpha: f64,
    delta: f64,
    min_coverage: f64,
    grid_points: usize,
) -> Result<Value, GscDecisionError> {
    if decisions.len() != correct.len() {
        return Err(request_invalid(format!(
            "decisions len {} != correct len {}",
            decisions.len(),
            correct.len()
        )));
    }
    let scores = conformal_uncertainty_scores(decisions);
    fit_conformal_certificate_from_scores(
        &scores,
        correct,
        groups,
        alpha,
        delta,
        min_coverage,
        grid_points,
    )
}

/// 用已拟合风险模型的 `P(error)` 拟合 conformal 证书（与参考脚本一致的分数）。
pub fn fit_conformal_certificate_with_model(
    model: &ErrorRiskModel,
    decisions: &[DecisionResult],
    correct: &[bool],
    groups: Option<&[String]>,
    alpha: f64,
    delta: f64,
    min_coverage: f64,
    grid_points: usize,
) -> Result<Value, GscDecisionError> {
    if decisions.len() != correct.len() {
        return Err(request_invalid(format!(
            "decisions len {} != correct len {}",
            decisions.len(),
            correct.len()
        )));
    }
    let scores = conformal_scores_from_risk_model(model, decisions);
    fit_conformal_certificate_from_scores(
        &scores,
        correct,
        groups,
        alpha,
        delta,
        min_coverage,
        grid_points,
    )
}

/// conformal 证书测试切片「不伤害」门（参考 `eval/conformal/core.py::evaluate_certificate`）。
///
/// `scores` 为 `P(error)`（接受条件 `score <= threshold`），`confidence_scores` 为
/// 置信度排序分数（越高越可靠），`groups` 为问题名标签。返回
/// `{accepted, baseline, tol, worse, test{n,coverage,risk,accuracy,baseline_risk,groups?}}`。
pub fn evaluate_conformal_gate(
    certificate: &Value,
    scores: &[f64],
    correct: &[bool],
    confidence_scores: &[f64],
    groups: Option<&[String]>,
    tol: f64,
) -> Result<Value, GscDecisionError> {
    validate_certificate(certificate).map_err(|error| request_invalid(error.to_string()))?;
    if scores.len() != correct.len() || scores.len() != confidence_scores.len() {
        return Err(request_invalid(format!(
            "scores len {}, correct len {} and confidence len {} must align",
            scores.len(),
            correct.len(),
            confidence_scores.len()
        )));
    }
    if scores.is_empty() {
        return Err(request_invalid("need at least one example"));
    }
    let n = scores.len();
    let object = certificate
        .as_object()
        .ok_or_else(|| internal_error("validated certificate must be an object"))?;
    let threshold = certificate_f64(object, "threshold")?;
    let alpha = certificate_f64(object, "alpha")?;
    let min_coverage = match object.get("min_coverage") {
        Some(value) => value
            .as_f64()
            .ok_or_else(|| request_invalid("certificate min_coverage must be a number"))?,
        None => 0.0,
    };
    if let Some(labels) = groups {
        if labels.len() != n {
            return Err(request_invalid(format!(
                "groups len {} != scores len {n}",
                labels.len()
            )));
        }
    }

    let accepted: Vec<bool> = scores.iter().map(|score| *score <= threshold).collect();
    let accepted_count = accepted.iter().filter(|flag| **flag).count();
    let coverage = accepted_count as f64 / n as f64;
    let risk = if accepted_count == 0 {
        1.0
    } else {
        let mut accepted_correct = 0usize;
        for (flag, ok) in accepted.iter().zip(correct.iter()) {
            if *flag && *ok {
                accepted_correct += 1;
            }
        }
        1.0 - accepted_correct as f64 / accepted_count as f64
    };
    let baseline_risk = risk_at_coverage(confidence_scores, correct, coverage)?;

    let mut worse: Vec<String> = Vec::new();
    if coverage <= 0.0 {
        worse.push("coverage is zero: сертификат не принимает ни одного решения".to_string());
    } else if coverage < min_coverage {
        worse.push(format!(
            "coverage {:.3} < min_coverage {:.3}",
            coverage, min_coverage
        ));
    }
    if risk > alpha + tol {
        worse.push(format!(
            "selective risk {:.4} > alpha {:.4} + tol {}",
            risk,
            alpha,
            format_general(tol)
        ));
    }
    if risk > baseline_risk + tol {
        worse.push(format!(
            "selective risk {:.4} > confidence {:.4} + tol {}",
            risk,
            baseline_risk,
            format_general(tol)
        ));
    }

    let mut test = Map::new();
    test.insert("n".to_string(), Value::from(n));
    test.insert("coverage".to_string(), Value::from(coverage));
    test.insert("risk".to_string(), Value::from(risk));
    test.insert("accuracy".to_string(), Value::from(1.0 - risk));
    test.insert("baseline_risk".to_string(), Value::from(baseline_risk));
    if let Some(labels) = groups {
        let unique: BTreeSet<&str> = labels.iter().map(String::as_str).collect();
        let mut group_rows = Map::new();
        for name in unique {
            let mut total = 0usize;
            let mut group_accepted = 0usize;
            let mut group_correct = 0usize;
            for index in 0..n {
                if labels[index].as_str() != name {
                    continue;
                }
                total += 1;
                if accepted[index] {
                    group_accepted += 1;
                    if correct[index] {
                        group_correct += 1;
                    }
                }
            }
            let mut row = Map::new();
            row.insert("n".to_string(), Value::from(total));
            row.insert("accepted".to_string(), Value::from(group_accepted));
            row.insert(
                "coverage".to_string(),
                Value::from(if total == 0 {
                    0.0
                } else {
                    group_accepted as f64 / total as f64
                }),
            );
            row.insert(
                "risk".to_string(),
                if group_accepted == 0 {
                    Value::Null
                } else {
                    Value::from(1.0 - group_correct as f64 / group_accepted as f64)
                },
            );
            group_rows.insert(name.to_string(), Value::Object(row));
        }
        test.insert("groups".to_string(), Value::Object(group_rows));
    }

    let mut gate = Map::new();
    gate.insert("accepted".to_string(), Value::from(worse.is_empty()));
    gate.insert(
        "baseline".to_string(),
        Value::String("confidence".to_string()),
    );
    gate.insert("tol".to_string(), Value::from(tol));
    gate.insert(
        "worse".to_string(),
        Value::Array(worse.into_iter().map(Value::String).collect()),
    );
    gate.insert("test".to_string(), Value::Object(test));
    Ok(Value::Object(gate))
}

/// 由决策计算 conformal 测试切片门（scores = `1 - predicted_probability`，
/// confidence = `decision.confidence()`）。
pub fn evaluate_conformal_gate_for_decisions(
    certificate: &Value,
    decisions: &[DecisionResult],
    correct: &[bool],
    groups: Option<&[String]>,
) -> Result<Value, GscDecisionError> {
    if decisions.len() != correct.len() {
        return Err(request_invalid(format!(
            "decisions len {} != correct len {}",
            decisions.len(),
            correct.len()
        )));
    }
    let scores = conformal_uncertainty_scores(decisions);
    let confidence_scores: Vec<f64> = decisions
        .iter()
        .map(|decision| decision.confidence().clamp(0.0, 1.0))
        .collect();
    evaluate_conformal_gate(
        certificate,
        &scores,
        correct,
        &confidence_scores,
        groups,
        CONFORMAL_GATE_TOL,
    )
}

fn certificate_f64(object: &Map<String, Value>, field: &str) -> Result<f64, GscDecisionError> {
    object
        .get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| request_invalid(format!("certificate {field} must be a number")))
}

/// 参考 `{tol:g}` 的常见形态：最短十进制、去尾零。
fn format_general(value: f64) -> String {
    let rendered = format!("{value}");
    if rendered.contains('.') {
        rendered
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    } else {
        rendered
    }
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
    use crate::conformal::{
        DEFAULT_ALPHA, DEFAULT_DELTA, DEFAULT_MIN_COVERAGE, SELECTION_GRID_POINTS,
    };
    use crate::risk::{FEATURE_NAMES, RISK_C_DEFAULT};
    use crate::schema::{ChoiceResult, NoulResult};

    fn noul_decision(p: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult::new(p).expect("noul result"))
    }

    fn confidence_decisions() -> (Vec<DecisionResult>, Vec<bool>) {
        let mut decisions = Vec::new();
        let mut correct = Vec::new();
        for _ in 0..20 {
            decisions.push(noul_decision(0.95));
            correct.push(true);
        }
        for _ in 0..20 {
            decisions.push(noul_decision(0.55));
            correct.push(false);
        }
        (decisions, correct)
    }

    #[test]
    fn fit_risk_model_validates_inputs() {
        let decisions = vec![noul_decision(0.9)];
        let error = fit_risk_model(&decisions, &[true], RISK_C_DEFAULT)
            .expect_err("need at least 2 examples");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let decisions = vec![noul_decision(0.9), noul_decision(0.1)];
        let error =
            fit_risk_model(&decisions, &[true], RISK_C_DEFAULT).expect_err("length mismatch");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let error = fit_risk_model(&decisions, &[true, false], 0.0).expect_err("C must be > 0");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn fit_risk_model_learns_error_signal() {
        let (decisions, correct) = confidence_decisions();
        let model = fit_risk_model(&decisions, &correct, RISK_C_DEFAULT).expect("fit");
        let high = model.predict_error(&noul_decision(0.95));
        let low = model.predict_error(&noul_decision(0.55));
        assert!(
            high < low,
            "high confidence {high} should have lower risk than {low}"
        );
        assert_eq!(
            model.feature_names,
            FEATURE_NAMES
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<String>>()
        );
        assert!(model.gate.is_none());
    }

    #[test]
    fn fit_risk_model_constant_when_all_correct() {
        let decisions = vec![noul_decision(0.9), noul_decision(0.8), noul_decision(0.7)];
        let correct = vec![true, true, true];
        let model = fit_risk_model(&decisions, &correct, RISK_C_DEFAULT).expect("fit");
        assert!(model.weights.iter().all(|weight| *weight == 0.0));
        assert!(model.bias.is_finite());
        assert!(model.predict_error(&noul_decision(0.9)) < 0.5);
    }

    #[test]
    fn fit_risk_model_constant_when_all_wrong() {
        let decisions = vec![noul_decision(0.9), noul_decision(0.8), noul_decision(0.7)];
        let correct = vec![false, false, false];
        let model = fit_risk_model(&decisions, &correct, RISK_C_DEFAULT).expect("fit");
        assert!(model.weights.iter().all(|weight| *weight == 0.0));
        assert!(model.bias.is_finite());
        assert!(model.predict_error(&noul_decision(0.9)) > 0.5);
    }

    #[test]
    fn risk_gate_certificate_has_reference_fields() {
        let (decisions, correct) = confidence_decisions();
        let (model, gate) =
            fit_risk_model_with_gate(&decisions, &correct, RISK_C_DEFAULT).expect("fit");
        assert_eq!(model.gate.as_ref(), Some(&gate));
        let object = gate.as_object().expect("gate object");
        for field in [
            "accepted",
            "worse",
            "baseline",
            "candidate",
            "tol",
            "tolerances",
            "excess",
            "metrics",
        ] {
            assert!(object.contains_key(field), "missing gate field {field}");
        }
        let metrics = object["metrics"].as_object().expect("metrics object");
        for side in ["confidence", "risk_model"] {
            let report = metrics[side].as_object().expect("report object");
            for metric in [
                "aurc",
                "eaurc",
                "coverage_at_5pct_risk",
                "coverage_at_10pct_risk",
                "ece",
                "brier",
            ] {
                assert!(report.get(metric).and_then(Value::as_f64).is_some());
            }
        }
        let excess = object["excess"].as_object().expect("excess object");
        assert_eq!(excess.len(), RANKER_GATE_METRICS.len());
    }

    #[test]
    fn fit_conformal_certificate_matches_reference_shape() {
        let mut decisions = Vec::new();
        let mut correct = Vec::new();
        for _ in 0..20 {
            decisions.push(noul_decision(1.0));
            correct.push(true);
        }
        for _ in 0..20 {
            decisions.push(noul_decision(0.5));
            correct.push(false);
        }
        let certificate = fit_conformal_certificate(
            &decisions,
            &correct,
            None,
            0.3,
            DEFAULT_DELTA,
            0.0,
            SELECTION_GRID_POINTS,
        )
        .expect("certificate");
        validate_certificate(&certificate).expect("valid certificate");
        let object = certificate.as_object().expect("certificate object");
        assert_eq!(object["schema_version"], Value::String("1".to_string()));
        assert_eq!(
            object["method"],
            Value::String(crate::conformal::METHOD.to_string())
        );
        assert_eq!(object["n"], Value::from(40_u64));
        assert_eq!(object["accepted"], Value::from(20_u64));
        assert_eq!(object["coverage"], Value::from(0.5));
        assert_eq!(object["empirical_risk"], Value::from(0.0));
    }

    #[test]
    fn fit_conformal_certificate_with_groups() {
        let (decisions, correct) = confidence_decisions();
        let mut groups = Vec::with_capacity(decisions.len());
        for index in 0..decisions.len() {
            groups.push(if index < 20 {
                "alpha".to_string()
            } else {
                "beta".to_string()
            });
        }
        let certificate = fit_conformal_certificate(
            &decisions,
            &correct,
            Some(&groups),
            DEFAULT_ALPHA,
            DEFAULT_DELTA,
            DEFAULT_MIN_COVERAGE,
            SELECTION_GRID_POINTS,
        )
        .expect("certificate");
        validate_certificate(&certificate).expect("valid certificate");
        let groups_object = certificate["groups"].as_object().expect("groups object");
        assert!(groups_object.contains_key("alpha"));
        assert!(groups_object.contains_key("beta"));
    }

    #[test]
    fn fit_conformal_certificate_rejects_bad_inputs() {
        let decisions = vec![noul_decision(0.9), noul_decision(0.1)];
        let error = fit_conformal_certificate(
            &decisions,
            &[true],
            None,
            DEFAULT_ALPHA,
            DEFAULT_DELTA,
            DEFAULT_MIN_COVERAGE,
            SELECTION_GRID_POINTS,
        )
        .expect_err("length mismatch");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let error = fit_conformal_certificate(
            &decisions,
            &[true, false],
            None,
            1.5,
            DEFAULT_DELTA,
            DEFAULT_MIN_COVERAGE,
            SELECTION_GRID_POINTS,
        )
        .expect_err("alpha out of range");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let error = fit_conformal_certificate(
            &[],
            &[],
            None,
            DEFAULT_ALPHA,
            DEFAULT_DELTA,
            DEFAULT_MIN_COVERAGE,
            SELECTION_GRID_POINTS,
        )
        .expect_err("empty examples");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let error = fit_conformal_certificate(
            &decisions,
            &[true, false],
            None,
            DEFAULT_ALPHA,
            DEFAULT_DELTA,
            DEFAULT_MIN_COVERAGE,
            1,
        )
        .expect_err("grid points too small");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn fit_conformal_certificate_with_risk_model() {
        let (decisions, correct) = confidence_decisions();
        let model = fit_risk_model(&decisions, &correct, RISK_C_DEFAULT).expect("fit");
        let scores = conformal_scores_from_risk_model(&model, &decisions);
        assert!(scores.iter().all(|score| (0.0..=1.0).contains(score)));
        let certificate = fit_conformal_certificate_with_model(
            &model,
            &decisions,
            &correct,
            None,
            DEFAULT_ALPHA,
            DEFAULT_DELTA,
            DEFAULT_MIN_COVERAGE,
            SELECTION_GRID_POINTS,
        )
        .expect("certificate");
        validate_certificate(&certificate).expect("valid certificate");
    }

    #[test]
    fn conformal_gate_accepts_separated_scores() {
        let certificate = serde_json::json!({
            "schema_version": "1",
            "method": crate::conformal::METHOD,
            "alpha": 0.1,
            "delta": 0.1,
            "threshold": 0.5,
            "coverage": 0.5,
            "min_coverage": 0.0,
            "gate": null,
            "groups": {},
        });
        let scores = [0.1, 0.2, 0.8];
        let correct = [true, true, false];
        let confidence = [0.9, 0.8, 0.4];
        let gate = evaluate_conformal_gate(
            &certificate,
            &scores,
            &correct,
            &confidence,
            None,
            CONFORMAL_GATE_TOL,
        )
        .expect("gate");
        assert_eq!(gate["accepted"], Value::Bool(true));
        let worse = gate["worse"].as_array().expect("worse array");
        assert!(worse.is_empty(), "accepted gate should have no violations");
        assert_eq!(gate["baseline"], Value::String("confidence".to_string()));
        let test = gate["test"].as_object().expect("test object");
        assert_eq!(test["n"], Value::from(3_u64));
        assert_eq!(test["coverage"], Value::from(2.0 / 3.0));
        assert_eq!(test["risk"], Value::from(0.0));
        assert_eq!(test["accuracy"], Value::from(1.0));
        assert!(test["baseline_risk"].as_f64().is_some());
        assert!(!test.contains_key("groups"));
    }

    #[test]
    fn conformal_gate_flags_risk_and_coverage_violations() {
        let certificate = serde_json::json!({
            "schema_version": "1",
            "method": crate::conformal::METHOD,
            "alpha": 0.1,
            "delta": 0.1,
            "threshold": 0.9,
            "coverage": 1.0,
            "min_coverage": 0.0,
            "gate": null,
            "groups": {},
        });
        let scores = [0.1, 0.2, 0.8];
        let correct = [true, true, false];
        let confidence = [0.9, 0.8, 0.4];
        let gate = evaluate_conformal_gate(
            &certificate,
            &scores,
            &correct,
            &confidence,
            None,
            CONFORMAL_GATE_TOL,
        )
        .expect("gate");
        assert_eq!(gate["accepted"], Value::Bool(false));
        let worse = gate["worse"].as_array().expect("worse array");
        assert!(!worse.is_empty());
        assert!(worse
            .iter()
            .filter_map(Value::as_str)
            .any(|reason| reason.starts_with("selective risk")));

        let zero = serde_json::json!({
            "schema_version": "1",
            "method": crate::conformal::METHOD,
            "alpha": 0.1,
            "delta": 0.1,
            "threshold": -1.0,
            "coverage": 0.0,
            "min_coverage": 0.5,
            "gate": null,
            "groups": {},
        });
        let gate = evaluate_conformal_gate(
            &zero,
            &scores,
            &correct,
            &confidence,
            None,
            CONFORMAL_GATE_TOL,
        )
        .expect("gate");
        assert_eq!(gate["accepted"], Value::Bool(false));
        assert_eq!(gate["test"]["coverage"], Value::from(0.0));
        assert_eq!(gate["test"]["risk"], Value::from(1.0));
        let worse = gate["worse"].as_array().expect("worse array");
        assert!(worse
            .iter()
            .filter_map(Value::as_str)
            .any(|reason| reason.starts_with("coverage is zero")));
    }

    #[test]
    fn conformal_gate_reports_per_group_rows() {
        let certificate = serde_json::json!({
            "schema_version": "1",
            "method": crate::conformal::METHOD,
            "alpha": 0.5,
            "delta": 0.1,
            "threshold": 0.6,
            "coverage": 0.5,
            "min_coverage": 0.0,
            "gate": null,
            "groups": {},
        });
        let scores = [0.1, 0.2, 0.8, 0.9];
        let correct = [true, false, false, true];
        let confidence = [0.9, 0.6, 0.4, 0.3];
        let groups = vec![
            "q1".to_string(),
            "q1".to_string(),
            "q2".to_string(),
            "q2".to_string(),
        ];
        let gate = evaluate_conformal_gate(
            &certificate,
            &scores,
            &correct,
            &confidence,
            Some(&groups),
            CONFORMAL_GATE_TOL,
        )
        .expect("gate");
        let rows = gate["test"]["groups"].as_object().expect("groups object");
        let q1 = rows["q1"].as_object().expect("q1 row");
        assert_eq!(q1["n"], Value::from(2_u64));
        assert_eq!(q1["accepted"], Value::from(2_u64));
        assert_eq!(q1["coverage"], Value::from(1.0));
        assert_eq!(q1["risk"], Value::from(0.5));
        let q2 = rows["q2"].as_object().expect("q2 row");
        assert_eq!(q2["n"], Value::from(2_u64));
        assert_eq!(q2["accepted"], Value::from(0_u64));
        assert_eq!(q2["coverage"], Value::from(0.0));
        assert!(q2["risk"].is_null());
    }

    #[test]
    fn conformal_gate_rejects_invalid_certificate_and_misaligned_arrays() {
        let bad = serde_json::json!({"schema_version": "1", "method": "legacy"});
        let error = evaluate_conformal_gate(&bad, &[0.1], &[true], &[0.9], None, 0.01)
            .expect_err("invalid certificate");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let certificate = serde_json::json!({
            "schema_version": "1",
            "method": crate::conformal::METHOD,
            "alpha": 0.1,
            "delta": 0.1,
            "threshold": 0.5,
            "coverage": 0.5,
            "min_coverage": 0.0,
            "gate": null,
            "groups": {},
        });
        let error =
            evaluate_conformal_gate(&certificate, &[0.1], &[true, false], &[0.9], None, 0.01)
                .expect_err("misaligned arrays");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn evaluate_conformal_gate_for_decisions_uses_confidence_ranking() {
        let certificate = serde_json::json!({
            "schema_version": "1",
            "method": crate::conformal::METHOD,
            "alpha": 0.5,
            "delta": 0.1,
            "threshold": 0.3,
            "coverage": 0.5,
            "min_coverage": 0.0,
            "gate": null,
            "groups": {},
        });
        let decisions = vec![noul_decision(0.95), noul_decision(0.6), noul_decision(0.55)];
        let correct = [true, false, false];
        let gate = evaluate_conformal_gate_for_decisions(&certificate, &decisions, &correct, None)
            .expect("gate");
        let object = gate.as_object().expect("gate object");
        assert!(object.contains_key("accepted"));
        assert!(object.contains_key("worse"));
        let test = gate["test"].as_object().expect("test object");
        assert_eq!(test["n"], Value::from(3_u64));
        // scores = 0.05, 0.4, 0.45；threshold=0.3 只接受第一条。
        assert_eq!(test["coverage"], Value::from(1.0 / 3.0));
        assert_eq!(test["risk"], Value::from(0.0));
    }

    #[test]
    fn conformal_uncertainty_score_matches_predicted_probability() {
        let assert_close = |left: f64, right: f64| {
            assert!((left - right).abs() <= 1e-12, "expected {left} ≈ {right}");
        };
        assert_close(conformal_uncertainty_score(&noul_decision(0.9)), 0.1);
        assert_close(conformal_uncertainty_score(&noul_decision(0.1)), 0.1);
        assert_close(conformal_uncertainty_score(&noul_decision(0.5)), 0.5);

        let probabilities: IndexMap<String, f64> = [("a".to_string(), 0.7), ("b".to_string(), 0.3)]
            .into_iter()
            .collect();
        let choice = DecisionResult::Choice(
            ChoiceResult::new("a", probabilities, &["a".to_string(), "b".to_string()])
                .expect("choice result"),
        );
        assert_close(conformal_uncertainty_score(&choice), 0.3);
    }
}
