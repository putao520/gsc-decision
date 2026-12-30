//! 离线训练与评估工具：头训练、温度校准、风险/conformal 拟合与指标（M14 训练桥接）。
//!
//! 行为真源：`~/code/tools/decision-cascade/training/recipe/*.py`、`eval/*`（v1.16.4）。
//! 契约锚：REQ-TRAIN-HEADS-1、REQ-TRAIN-CALIB-2、REQ-TRAIN-RISKCONF-3、
//! REQ-TRAIN-METRICS-4；测试锚：TEST-TRAIN-1。

pub mod calibrate;
pub mod heads;
pub mod metrics;
pub mod risk_conf;

pub use calibrate::{
    accept_calibration, apply_temperatures, calibrate_heads, calibrate_heads_with_report,
    fit_temperature, temperature_grid, CalibrationMetrics, CalibrationReport, ACCEPT_TOLERANCE,
    TEMPERATURE_MAX, TEMPERATURE_MIN, TEMPERATURE_STEPS,
};
pub use heads::{
    train_heads, LabeledExample, TrainConfig, DEFAULT_BATCH_SIZE, DEFAULT_DIM, DEFAULT_L2,
    DEFAULT_LR, DEFAULT_STEPS, DEFAULT_TRAIN_SEED,
};
pub use metrics::{
    accuracy, aurc, binary_brier_score, confusion_counts, coverage_at_risk, eaurc, evaluate_heads,
    expected_calibration_error, gate_compare, mean_expected_label, multiclass_brier_score, nll,
    optimal_aurc, ranker_report, risk_at_coverage, risk_coverage_curve, EvalReport, GateMetric,
    QuestionMetrics, ECE_BINS, GATE_TOL, GATE_TOL_BRIER, GATE_TOL_ECE, NLL_EPSILON,
    RANKER_GATE_METRICS,
};
pub use risk_conf::{
    conformal_scores_from_risk_model, conformal_uncertainty_score, conformal_uncertainty_scores,
    evaluate_conformal_gate, evaluate_conformal_gate_for_decisions, fit_conformal_certificate,
    fit_conformal_certificate_from_scores, fit_conformal_certificate_with_model, fit_risk_model,
    fit_risk_model_with_gate, predicted_probability, risk_gate_certificate, CONFORMAL_GATE_TOL,
    RISK_FIT_MAX_ITER, RISK_FIT_TOL,
};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::encoder::StateEncoder;
use crate::error::GscDecisionError;
use crate::heads::DecisionHeads;
use crate::question::QuestionSpec;

/// 跨问题汇总的评估报告（各问题 accuracy 的均值与逐问题摘要）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvalSummary {
    pub n: usize,
    pub overall_accuracy: f64,
    pub questions: IndexMap<String, EvalReport>,
}

/// 评估已训练头（`evaluate_heads` 的跨问题汇总版本，REQ-TRAIN-METRICS-4）。
///
/// `n` 为样本条数；`overall_accuracy` 为各问题 accuracy 均值（空问题集合为 `0.0`）；
/// `questions` 与 `questions` 输入同序。
pub fn evaluate(
    heads: &DecisionHeads,
    encoder: &dyn StateEncoder,
    questions: &IndexMap<String, QuestionSpec>,
    examples: &[LabeledExample],
) -> Result<EvalSummary, GscDecisionError> {
    let reports = evaluate_heads(heads, encoder, questions, examples)?;
    let overall_accuracy = if reports.is_empty() {
        0.0
    } else {
        reports.values().map(|report| report.accuracy).sum::<f64>() / reports.len() as f64
    };
    Ok(EvalSummary {
        n: examples.len(),
        overall_accuracy,
        questions: reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct ConstantEncoder {
        dim: usize,
    }

    impl StateEncoder for ConstantEncoder {
        fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
            Ok(states
                .iter()
                .map(|state| {
                    let mut row = vec![0.0_f32; self.dim];
                    if state.contains("one") {
                        row[0] = 1.0;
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
            "constant"
        }
    }

    #[test]
    fn evaluate_summarizes_overall_accuracy() {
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
                state: "one".to_string(),
                labels: [("tone".to_string(), json!(1))].into_iter().collect(),
            },
            LabeledExample {
                state: "two".to_string(),
                labels: [("tone".to_string(), json!(0))].into_iter().collect(),
            },
        ];
        let encoder = ConstantEncoder { dim: 2 };
        let config = TrainConfig {
            dim: 2,
            steps: 200,
            lr: 0.1,
            seed: 0,
            choice_head: "linear".to_string(),
            l2: 0.0,
        };
        let heads = train_heads(&encoder, &questions, &examples, &config).expect("train_heads");
        let summary = evaluate(&heads, &encoder, &questions, &examples).expect("evaluate");
        assert_eq!(summary.n, 2);
        assert_eq!(summary.questions.len(), 1);
        assert_eq!(
            summary.overall_accuracy,
            summary.questions.get("tone").expect("tone report").accuracy
        );
        assert!(summary.overall_accuracy > 0.5);
    }

    fn noul_questions() -> IndexMap<String, QuestionSpec> {
        let mut questions = IndexMap::new();
        questions.insert(
            "tone".to_string(),
            QuestionSpec::Noul {
                instructions: "positive?".to_string(),
                criteria: None,
            },
        );
        questions
    }

    fn noul_examples() -> Vec<LabeledExample> {
        vec![
            LabeledExample {
                state: "one".to_string(),
                labels: [("tone".to_string(), json!(1))].into_iter().collect(),
            },
            LabeledExample {
                state: "two".to_string(),
                labels: [("tone".to_string(), json!(0))].into_iter().collect(),
            },
        ]
    }

    fn config(dim: usize, steps: usize) -> TrainConfig {
        TrainConfig {
            dim,
            steps,
            lr: 0.1,
            seed: 0,
            choice_head: "linear".to_string(),
            l2: 0.0,
        }
    }

    #[test]
    fn evaluate_with_empty_questions_returns_zero_accuracy() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions: IndexMap<String, QuestionSpec> = IndexMap::new();
        let examples = noul_examples();
        let heads = DecisionHeads::with_seed(2, &noul_questions(), "linear", None, 0)
            .expect("seeded heads");
        let summary = evaluate(&heads, &encoder, &questions, &examples).expect("evaluate");
        assert_eq!(summary.n, examples.len());
        assert_eq!(summary.overall_accuracy, 0.0);
        assert!(summary.questions.is_empty());
    }

    #[test]
    fn evaluate_with_empty_examples_reports_zero_n_and_zero_accuracy() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions = noul_questions();
        let heads =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded heads");
        let summary = evaluate(&heads, &encoder, &questions, &[]).expect("evaluate");
        assert_eq!(summary.n, 0);
        assert_eq!(summary.overall_accuracy, 0.0);
        let report = summary.questions.get("tone").expect("tone report");
        assert_eq!(report.n, 0);
        assert_eq!(report.accuracy, 0.0);
        assert_eq!(report.ece, 0.0);
    }

    #[test]
    fn evaluate_averages_accuracy_across_questions() {
        let mut questions = IndexMap::new();
        questions.insert(
            "tone".to_string(),
            QuestionSpec::Noul {
                instructions: "positive?".to_string(),
                criteria: None,
            },
        );
        questions.insert(
            "route".to_string(),
            QuestionSpec::Choice {
                instructions: "which route?".to_string(),
                options: vec!["left".to_string(), "right".to_string()],
                criteria: None,
            },
        );
        let examples = vec![
            LabeledExample {
                state: "one".to_string(),
                labels: [
                    ("tone".to_string(), json!(1)),
                    ("route".to_string(), json!("left")),
                ]
                .into_iter()
                .collect(),
            },
            LabeledExample {
                state: "two".to_string(),
                labels: [
                    ("tone".to_string(), json!(0)),
                    ("route".to_string(), json!("right")),
                ]
                .into_iter()
                .collect(),
            },
        ];
        let encoder = ConstantEncoder { dim: 2 };
        let heads =
            train_heads(&encoder, &questions, &examples, &config(2, 200)).expect("train_heads");
        let summary = evaluate(&heads, &encoder, &questions, &examples).expect("evaluate");
        assert_eq!(summary.n, 2);
        assert_eq!(summary.questions.len(), 2);
        let tone = summary.questions.get("tone").expect("tone report");
        let route = summary.questions.get("route").expect("route report");
        let expected = (tone.accuracy + route.accuracy) / 2.0;
        assert!(
            (summary.overall_accuracy - expected).abs() < 1e-12,
            "overall {} should equal mean of per-question {}",
            summary.overall_accuracy,
            expected
        );
    }

    #[test]
    fn evaluate_rejects_question_without_head() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = noul_examples();
        let mut heads =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded heads");
        heads.heads.shift_remove("tone");
        let error =
            evaluate(&heads, &encoder, &questions, &examples).expect_err("missing head must fail");
        assert_eq!(error.code, crate::error::ErrorCode::RequestInvalid);
    }

    #[test]
    fn evaluate_rejects_missing_labels() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = vec![LabeledExample {
            state: "one".to_string(),
            labels: [("other".to_string(), json!(1))].into_iter().collect(),
        }];
        let heads =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded heads");
        let error =
            evaluate(&heads, &encoder, &questions, &examples).expect_err("missing label must fail");
        assert_eq!(error.code, crate::error::ErrorCode::RequestInvalid);
    }

    #[test]
    fn eval_summary_round_trips_through_json() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = noul_examples();
        let heads =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded heads");
        let summary = evaluate(&heads, &encoder, &questions, &examples).expect("evaluate");
        let encoded = serde_json::to_value(&summary).expect("serialize summary");
        assert!(encoded.get("n").is_some());
        assert!(encoded.get("overall_accuracy").is_some());
        assert!(encoded.get("questions").is_some());
        let decoded: EvalSummary = serde_json::from_value(encoded).expect("deserialize summary");
        assert_eq!(decoded, summary);
    }

    #[test]
    fn train_config_defaults_match_reference_recipe() {
        let config = TrainConfig::default();
        assert_eq!(config.dim, crate::train::DEFAULT_DIM);
        assert_eq!(config.steps, crate::train::DEFAULT_STEPS);
        assert_eq!(config.lr, crate::train::DEFAULT_LR);
        assert_eq!(config.seed, crate::train::DEFAULT_TRAIN_SEED);
        assert_eq!(config.choice_head, "linear");
        assert_eq!(config.l2, crate::train::DEFAULT_L2);
        assert_eq!(crate::train::DEFAULT_BATCH_SIZE, 32);
        assert_eq!(crate::train::TEMPERATURE_STEPS, 200);
        assert_eq!(crate::train::ECE_BINS, 10);
        assert_eq!(crate::train::RISK_FIT_MAX_ITER, 100);
        assert_eq!(crate::train::CONFORMAL_GATE_TOL, 0.01);
        assert_eq!(crate::train::RANKER_GATE_METRICS.len(), 6);
    }

    #[test]
    fn reexports_cover_train_calibrate_and_risk_apis() {
        let grid = crate::train::temperature_grid();
        assert_eq!(grid.len(), crate::train::TEMPERATURE_STEPS);
        let probs = [0.9, 0.1, 0.2, 0.8];
        let labels = [0, 1];
        let value = crate::train::nll(&probs, &labels);
        assert!(value.is_finite());
        let accuracy = crate::train::accuracy(&[json!("a")], &[json!("a")]);
        assert_eq!(accuracy, 1.0);
        let ece = crate::train::expected_calibration_error(&[0.5], &[true]);
        assert_eq!(ece, 0.5);
        let _ = crate::train::fit_temperature;
        let _ = crate::train::calibrate_heads;
        let _ = crate::train::fit_risk_model;
        let _ = crate::train::fit_conformal_certificate;
    }

    #[test]
    fn train_head_then_calibrate_and_evaluate_pipeline() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = noul_examples();
        let mut heads =
            train_heads(&encoder, &questions, &examples, &config(2, 200)).expect("train_heads");
        let temperatures =
            crate::train::calibrate_heads(&mut heads, &encoder, &questions, &examples)
                .expect("calibrate_heads");
        assert_eq!(temperatures.len(), 1);
        let summary = evaluate(&heads, &encoder, &questions, &examples).expect("evaluate");
        assert_eq!(summary.n, 2);
        assert!(summary.overall_accuracy > 0.5);
    }

    #[test]
    fn evaluate_does_not_mutate_inputs() {
        let encoder = ConstantEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = noul_examples();
        let heads =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded heads");
        let before = heads.temperatures();
        let _ = evaluate(&heads, &encoder, &questions, &examples).expect("evaluate");
        assert_eq!(heads.temperatures(), before);
        assert_eq!(examples.len(), 2);
        assert_eq!(questions.len(), 1);
    }
}
