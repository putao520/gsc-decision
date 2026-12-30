//! 温度校准（REQ-TRAIN-CALIB-2）。
//!
//! 行为真源：`~/code/tools/decision-cascade/training/recipe/calibrate_temperature.py`
//! （v1.16.4）。
//!
//! - 逐问题在验证集上最小化 NLL（`T` 网格 `[1.0, 1000.0]` 对数均匀 200 点，只软化）；
//! - `accept_calibration` 门：新 `T` 必须在 val 上让 ECE 严格下降且 Brier 不上升，
//!   否则回退 `T = 1.0`；
//! - 返回最终应用的温度表，并可输出 `CalibrationReport`（`temperature.json` 核心字段）。
//!
//! 契约锚：REQ-TRAIN-CALIB-2；测试锚：TEST-TRAIN-1。

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::encoder::StateEncoder;
use crate::error::{ErrorCode, GscDecisionError};
use crate::heads::{DecisionHeads, Head};
use crate::question::QuestionSpec;
use crate::train::heads::{
    encode_examples, labels_for_question, parse_label, LabelTarget, LabeledExample,
};
use crate::train::metrics::{question_metrics, QuestionMetrics};

/// 温度网格下界（只软化，不允许 `T < 1`）。
pub const TEMPERATURE_MIN: f64 = 1.0;
/// 温度网格上界。
pub const TEMPERATURE_MAX: f64 = 1000.0;
/// 温度网格点数（对数均匀）。
pub const TEMPERATURE_STEPS: usize = 200;
/// `accept_calibration` 的 ECE/Brier 容忍度（参考实现严格比较，无额外容忍）。
pub const ACCEPT_TOLERANCE: f64 = 0.0;

/// 对数均匀温度网格：`exp(linspace(ln(T_MIN), ln(T_MAX), TEMPERATURE_STEPS))`。
///
/// 首点恰为 `1.0`，末点为 `1000.0`（与参考实现 `torch.exp(torch.linspace(...))` 对齐）。
pub fn temperature_grid() -> Vec<f64> {
    let log_min = TEMPERATURE_MIN.ln();
    let log_max = TEMPERATURE_MAX.ln();
    let last = (TEMPERATURE_STEPS - 1) as f64;
    let mut grid = Vec::with_capacity(TEMPERATURE_STEPS);
    for index in 0..TEMPERATURE_STEPS {
        let position = index as f64 / last;
        grid.push((log_min + position * (log_max - log_min)).exp());
    }
    if let Some(first) = grid.first_mut() {
        *first = TEMPERATURE_MIN;
    }
    if let Some(end) = grid.last_mut() {
        *end = TEMPERATURE_MAX;
    }
    grid
}

/// 单问题温度拟合：网格搜索最小化 NLL（`T > 0` 且在网格内，参考范围 `[1, 1000]`）。
///
/// `features` 行对应 `labels`；标签解析同训练（noul `0/1`、choice 选项字符串、
/// score 等级索引）。空特征、长度不一致或标签非法返回 `REQUEST_INVALID`。
pub fn fit_temperature(
    head: &Head,
    spec: &QuestionSpec,
    features: &[Vec<f32>],
    labels: &[Value],
) -> Result<f64, GscDecisionError> {
    if features.len() != labels.len() {
        return Err(request_invalid(format!(
            "features rows {} != labels len {}",
            features.len(),
            labels.len()
        )));
    }
    if features.is_empty() {
        return Err(request_invalid(
            "need at least one example to fit temperature",
        ));
    }
    let mut targets = Vec::with_capacity(labels.len());
    for label in labels {
        targets.push(parse_label(spec, label)?);
    }
    let mut logits: Vec<Vec<f64>> = Vec::with_capacity(features.len());
    for row in features {
        let raw = head.logits(row)?;
        logits.push(raw.into_iter().map(f64::from).collect());
    }
    let is_noul = matches!(spec, QuestionSpec::Noul { .. });
    let mut best_temperature = TEMPERATURE_MIN;
    let mut best_loss = f64::INFINITY;
    for temperature in temperature_grid() {
        let loss = grid_loss(&logits, &targets, temperature, is_noul)?;
        if loss < best_loss {
            best_loss = loss;
            best_temperature = temperature;
        }
    }
    if !best_temperature.is_finite() || best_temperature <= 0.0 {
        return Err(internal_error("temperature search produced invalid value"));
    }
    Ok(best_temperature)
}

fn grid_loss(
    logits: &[Vec<f64>],
    targets: &[LabelTarget],
    temperature: f64,
    is_noul: bool,
) -> Result<f64, GscDecisionError> {
    let mut total = 0.0_f64;
    for (row, target) in logits.iter().zip(targets.iter()) {
        if is_noul {
            let LabelTarget::Noul(expected) = target else {
                return Err(internal_error("noul target mismatch"));
            };
            let logit = row
                .first()
                .copied()
                .ok_or_else(|| internal_error("noul head produced no logit"))?;
            let scaled = logit / temperature;
            total += binary_cross_entropy_with_logits(scaled, *expected);
        } else {
            let LabelTarget::Class(index) = target else {
                return Err(internal_error("categorical target mismatch"));
            };
            if *index >= row.len() {
                return Err(internal_error("target index out of logits range"));
            }
            let scaled: Vec<f64> = row.iter().map(|value| value / temperature).collect();
            total += cross_entropy(&scaled, *index);
        }
    }
    Ok(total / logits.len() as f64)
}

fn binary_cross_entropy_with_logits(logit: f64, target: f64) -> f64 {
    // max(z, 0) - z * y + ln(1 + exp(-|z|))
    let abs = logit.abs();
    logit.max(0.0) - logit * target + (1.0 + (-abs).exp()).ln()
}

fn cross_entropy(logits: &[f64], target: usize) -> f64 {
    let max = logits
        .iter()
        .fold(f64::NEG_INFINITY, |current, value| current.max(*value));
    let sum_exp: f64 = logits.iter().map(|value| (value - max).exp()).sum();
    let log_sum_exp = max + sum_exp.ln();
    log_sum_exp - logits[target]
}

/// 「不伤害」校准门：ECE 必须严格下降且 Brier 不上升（参考 `accept_calibration`）。
pub fn accept_calibration(before: &QuestionMetrics, after: &QuestionMetrics) -> bool {
    after.ece < before.ece - ACCEPT_TOLERANCE && after.brier <= before.brier + ACCEPT_TOLERANCE
}

/// 校准记录中的单问题指标快照。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub accuracy: f64,
    pub ece: f64,
    pub brier: f64,
}

impl From<&QuestionMetrics> for CalibrationMetrics {
    fn from(metrics: &QuestionMetrics) -> Self {
        Self {
            accuracy: metrics.accuracy,
            ece: metrics.ece,
            brier: metrics.brier,
        }
    }
}

impl CalibrationMetrics {
    fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("accuracy".to_string(), Value::from(self.accuracy));
        map.insert("ece".to_string(), Value::from(self.ece));
        map.insert("brier".to_string(), Value::from(self.brier));
        Value::Object(map)
    }
}

/// 温度校准完整报告（对应 `temperature.json` 的 `temperature`/`fitted`/`rejected`/
/// `before`/`after` 字段；`specs`/`encoder`/`feature_dim`/`seed` 由 CLI 层补充）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub temperature: IndexMap<String, f64>,
    pub fitted: IndexMap<String, f64>,
    pub rejected: Vec<String>,
    pub before: IndexMap<String, CalibrationMetrics>,
    pub after: IndexMap<String, CalibrationMetrics>,
}

impl CalibrationReport {
    /// 序列化为 `temperature.json` 核心字段对象。
    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        let temperature: Map<String, Value> = self
            .temperature
            .iter()
            .map(|(name, value)| (name.clone(), Value::from(*value)))
            .collect();
        let fitted: Map<String, Value> = self
            .fitted
            .iter()
            .map(|(name, value)| (name.clone(), Value::from(*value)))
            .collect();
        map.insert("temperature".to_string(), Value::Object(temperature));
        map.insert("fitted".to_string(), Value::Object(fitted));
        map.insert(
            "rejected".to_string(),
            Value::Array(
                self.rejected
                    .iter()
                    .map(|name| Value::String(name.clone()))
                    .collect(),
            ),
        );
        let before: Map<String, Value> = self
            .before
            .iter()
            .map(|(name, metrics)| (name.clone(), metrics.to_json()))
            .collect();
        let after: Map<String, Value> = self
            .after
            .iter()
            .map(|(name, metrics)| (name.clone(), metrics.to_json()))
            .collect();
        map.insert("before".to_string(), Value::Object(before));
        map.insert("after".to_string(), Value::Object(after));
        Value::Object(map)
    }
}

/// 校准全部问题头（REQ-TRAIN-CALIB-2）：重置温度为 1.0 → 逐问题拟合 → 应用 →
/// 按「不伤害」门回退被拒问题 → 返回最终应用温度表。
///
/// 返回值为最终写回 `heads` 的温度（被拒问题为 `1.0`）；完整记录见
/// [`calibrate_heads_with_report`]。
pub fn calibrate_heads(
    heads: &mut DecisionHeads,
    encoder: &dyn StateEncoder,
    questions: &IndexMap<String, QuestionSpec>,
    examples: &[LabeledExample],
) -> Result<IndexMap<String, f64>, GscDecisionError> {
    let report = calibrate_heads_with_report(heads, encoder, questions, examples)?;
    Ok(report.temperature)
}

/// 与 [`calibrate_heads`] 相同，但返回完整 [`CalibrationReport`]。
pub fn calibrate_heads_with_report(
    heads: &mut DecisionHeads,
    encoder: &dyn StateEncoder,
    questions: &IndexMap<String, QuestionSpec>,
    examples: &[LabeledExample],
) -> Result<CalibrationReport, GscDecisionError> {
    if examples.is_empty() {
        return Err(request_invalid(
            "need at least one example to calibrate heads",
        ));
    }
    for name in questions.keys() {
        if !heads.heads.contains_key(name) {
            return Err(request_invalid(format!(
                "decision heads have no head for question {name:?}"
            )));
        }
    }
    let features = encode_examples(encoder, questions, examples, heads.dim)?;

    // 始终从 T=1 开始，避免旧温度污染「校准前」基线。
    let reset: IndexMap<String, f64> = questions.keys().map(|name| (name.clone(), 1.0)).collect();
    heads.set_temperatures(&reset)?;

    let mut labels: IndexMap<String, Vec<Value>> = IndexMap::with_capacity(questions.len());
    for name in questions.keys() {
        labels.insert(name.clone(), labels_for_question(examples, name)?);
    }

    let mut before = IndexMap::with_capacity(questions.len());
    for (name, spec) in questions {
        let head = heads
            .heads
            .get(name)
            .ok_or_else(|| internal_error(format!("missing head for {name:?}")))?;
        let rows = features
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing features for {name:?}")))?;
        let label_values = labels
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing labels for {name:?}")))?;
        before.insert(
            name.clone(),
            question_metrics(head, spec, rows, label_values)?,
        );
    }

    let mut fitted = IndexMap::with_capacity(questions.len());
    for (name, spec) in questions {
        let head = heads
            .heads
            .get(name)
            .ok_or_else(|| internal_error(format!("missing head for {name:?}")))?;
        let rows = features
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing features for {name:?}")))?;
        let label_values = labels
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing labels for {name:?}")))?;
        let temperature = fit_temperature(head, spec, rows, label_values)?;
        fitted.insert(name.clone(), temperature);
    }
    heads.set_temperatures(&fitted)?;

    let mut after = IndexMap::with_capacity(questions.len());
    for (name, spec) in questions {
        let head = heads
            .heads
            .get(name)
            .ok_or_else(|| internal_error(format!("missing head for {name:?}")))?;
        let rows = features
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing features for {name:?}")))?;
        let label_values = labels
            .get(name.as_str())
            .ok_or_else(|| internal_error(format!("missing labels for {name:?}")))?;
        after.insert(
            name.clone(),
            question_metrics(head, spec, rows, label_values)?,
        );
    }

    let rejected: Vec<String> = questions
        .keys()
        .filter(|name| {
            let fitted_value = fitted.get(*name).copied().unwrap_or(1.0);
            let before_value = before.get(*name);
            let after_value = after.get(*name);
            match (before_value, after_value) {
                (Some(before_metrics), Some(after_metrics)) => {
                    fitted_value != 1.0 && !accept_calibration(before_metrics, after_metrics)
                }
                _ => false,
            }
        })
        .cloned()
        .collect();

    if !rejected.is_empty() {
        let fallback: IndexMap<String, f64> =
            rejected.iter().map(|name| (name.clone(), 1.0)).collect();
        heads.set_temperatures(&fallback)?;
        after.clear();
        for (name, spec) in questions {
            let head = heads
                .heads
                .get(name)
                .ok_or_else(|| internal_error(format!("missing head for {name:?}")))?;
            let rows = features
                .get(name.as_str())
                .ok_or_else(|| internal_error(format!("missing features for {name:?}")))?;
            let label_values = labels
                .get(name.as_str())
                .ok_or_else(|| internal_error(format!("missing labels for {name:?}")))?;
            after.insert(
                name.clone(),
                question_metrics(head, spec, rows, label_values)?,
            );
        }
    }

    let mut applied = IndexMap::with_capacity(questions.len());
    for name in questions.keys() {
        let value = if rejected.iter().any(|rejected_name| rejected_name == name) {
            1.0
        } else {
            fitted.get(name).copied().unwrap_or(1.0)
        };
        applied.insert(name.clone(), value);
    }

    let before_snapshot = before
        .iter()
        .map(|(name, metrics)| (name.clone(), CalibrationMetrics::from(metrics)))
        .collect();
    let after_snapshot = after
        .iter()
        .map(|(name, metrics)| (name.clone(), CalibrationMetrics::from(metrics)))
        .collect();

    Ok(CalibrationReport {
        temperature: applied,
        fitted,
        rejected,
        before: before_snapshot,
        after: after_snapshot,
    })
}

/// 写回温度表（委托 [`DecisionHeads::set_temperatures`]；未知问题名报错）。
pub fn apply_temperatures(
    heads: &mut DecisionHeads,
    temperatures: &IndexMap<String, f64>,
) -> Result<(), GscDecisionError> {
    heads.set_temperatures(temperatures)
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
    use crate::train::heads::{train_heads, LabeledExample, TrainConfig};
    use crate::train::metrics::QuestionMetrics;
    use serde_json::{json, Value};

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

    fn binary_examples() -> Vec<LabeledExample> {
        vec![
            LabeledExample {
                state: "zzalpha a".to_string(),
                labels: [("tone".to_string(), json!(1))].into_iter().collect(),
            },
            LabeledExample {
                state: "zzalpha b".to_string(),
                labels: [("tone".to_string(), json!(1))].into_iter().collect(),
            },
            LabeledExample {
                state: "zzbeta a".to_string(),
                labels: [("tone".to_string(), json!(0))].into_iter().collect(),
            },
            LabeledExample {
                state: "zzbeta b".to_string(),
                labels: [("tone".to_string(), json!(0))].into_iter().collect(),
            },
        ]
    }

    #[test]
    fn temperature_grid_matches_log_uniform_spec() {
        let grid = temperature_grid();
        assert_eq!(grid.len(), TEMPERATURE_STEPS);
        assert_eq!(grid[0], TEMPERATURE_MIN);
        assert_eq!(grid[grid.len() - 1], TEMPERATURE_MAX);
        assert!(grid.windows(2).all(|pair| pair[0] < pair[1]));
        let ratio = grid[10] / grid[9];
        assert!((ratio - 1.037).abs() < 0.01, "ratio {ratio}");
    }

    #[test]
    fn fit_temperature_recovers_overconfident_noul() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let heads = train_heads(
            &encoder,
            &questions,
            &examples,
            &TrainConfig {
                dim: 2,
                steps: 400,
                lr: 0.5,
                seed: 0,
                choice_head: "linear".to_string(),
                l2: 0.0,
            },
        )
        .expect("train_heads");
        let train_features = vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0]];
        let spec = questions.get("tone").expect("tone spec").clone();
        let before = fit_temperature(
            heads.heads.get("tone").expect("tone head"),
            &spec,
            &train_features,
            &[json!(1), json!(0)],
        )
        .expect("fit temperature");
        assert!((TEMPERATURE_MIN..=TEMPERATURE_MAX).contains(&before));

        let fitted = fit_temperature(
            heads.heads.get("tone").expect("tone head"),
            &spec,
            &train_features,
            &[json!(1), json!(1)],
        )
        .expect("fit temperature");
        assert!(
            fitted > before,
            "fitted {fitted} should soften more than {before}"
        );
    }

    #[test]
    fn fit_temperature_rejects_empty_and_invalid_labels() {
        let questions = noul_questions();
        let heads = DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("heads");
        let head = heads.heads.get("tone").expect("tone head");
        let spec = questions.get("tone").expect("tone spec").clone();
        assert!(matches!(
            fit_temperature(head, &spec, &[], &[]),
            Err(error) if error.code == ErrorCode::RequestInvalid
        ));
        let error = fit_temperature(head, &spec, &[vec![1.0, 0.0]], &[json!("bad")])
            .expect_err("invalid label must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn accept_calibration_requires_ece_improvement_and_brier_not_worse() {
        let before = QuestionMetrics {
            n: 10,
            accuracy: 0.8,
            ece: 0.2,
            brier: 0.15,
        };
        let better = QuestionMetrics {
            n: 10,
            accuracy: 0.8,
            ece: 0.1,
            brier: 0.15,
        };
        let same_ece = QuestionMetrics {
            n: 10,
            accuracy: 0.8,
            ece: 0.2,
            brier: 0.16,
        };
        let worse_brier = QuestionMetrics {
            n: 10,
            accuracy: 0.8,
            ece: 0.1,
            brier: 0.16,
        };
        assert!(accept_calibration(&before, &better));
        assert!(!accept_calibration(&before, &same_ece));
        assert!(!accept_calibration(&before, &worse_brier));
    }

    #[test]
    fn calibrate_heads_applies_and_reports() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let mut heads = train_heads(
            &encoder,
            &questions,
            &examples,
            &TrainConfig {
                dim: 2,
                steps: 200,
                lr: 0.2,
                seed: 0,
                choice_head: "linear".to_string(),
                l2: 0.0,
            },
        )
        .expect("train_heads");
        for head in heads.heads.values_mut() {
            head.set_temperature(7.0).expect("pre-set temperature");
        }
        let report = calibrate_heads_with_report(&mut heads, &encoder, &questions, &examples)
            .expect("calibrate");
        let applied = report.temperature.get("tone").copied().expect("tone");
        assert!((1.0..=1000.0).contains(&applied));
        assert_eq!(heads.temperatures().get("tone").copied(), Some(applied));
        let json = report.to_json();
        assert!(json.get("temperature").is_some());
        assert!(json.get("fitted").is_some());
        assert!(json.get("rejected").is_some());
        assert!(json.get("before").is_some());
        assert!(json.get("after").is_some());

        // 再次校准结果一致（从 T=1 起步，确定性）。
        let mut again = heads.clone();
        let second =
            calibrate_heads(&mut again, &encoder, &questions, &examples).expect("calibrate again");
        assert_eq!(second.get("tone").copied(), Some(applied));
    }

    #[test]
    fn loss_helpers_match_manual_values() {
        let ln_two = 2.0_f64.ln();
        assert!((binary_cross_entropy_with_logits(0.0, 0.0) - ln_two).abs() < 1e-12);
        assert!((binary_cross_entropy_with_logits(0.0, 1.0) - ln_two).abs() < 1e-12);
        let big = binary_cross_entropy_with_logits(20.0, 1.0);
        assert!(big > 0.0 && big < 1e-6, "large logit loss {big}");
        assert!((cross_entropy(&[0.0, 0.0], 0) - ln_two).abs() < 1e-12);
        assert!((cross_entropy(&[0.0, 0.0], 1) - ln_two).abs() < 1e-12);
        assert!(cross_entropy(&[10.0, 0.0], 0) < 1e-3);
        assert!((cross_entropy(&[0.0, 10.0], 1) - (1.0 + (-10.0_f64).exp()).ln()).abs() < 1e-12);
    }

    #[test]
    fn fit_temperature_is_on_grid_and_monotone_for_confident_wrong() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let heads = train_heads(
            &encoder,
            &questions,
            &examples,
            &TrainConfig {
                dim: 2,
                steps: 300,
                lr: 0.4,
                seed: 0,
                choice_head: "linear".to_string(),
                l2: 0.0,
            },
        )
        .expect("train_heads");
        let spec = questions.get("tone").expect("tone spec").clone();
        let features = vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0]];
        let head = heads.heads.get("tone").expect("tone head");
        let confident_wrong =
            fit_temperature(head, &spec, &features, &[json!(0), json!(1)]).expect("fit");
        let grid = temperature_grid();
        assert!(
            grid.iter()
                .any(|value| (value - confident_wrong).abs() <= 1e-9),
            "temperature {confident_wrong} should come from the grid"
        );
        assert!(confident_wrong > TEMPERATURE_MIN);
    }

    #[test]
    fn calibrate_heads_rejects_empty_examples_and_missing_heads() {
        let questions = noul_questions();
        let encoder = MarkerEncoder { dim: 2 };
        let mut heads = DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("heads");
        let error = calibrate_heads(&mut heads, &encoder, &questions, &[])
            .expect_err("empty examples must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let examples = binary_examples();
        let mut missing = heads.clone();
        missing.heads.shift_remove("tone");
        let error = calibrate_heads(&mut missing, &encoder, &questions, &examples)
            .expect_err("missing head must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn calibration_report_json_carries_all_sections() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let mut heads = train_heads(
            &encoder,
            &questions,
            &examples,
            &TrainConfig {
                dim: 2,
                steps: 100,
                lr: 0.1,
                seed: 0,
                choice_head: "linear".to_string(),
                l2: 0.0,
            },
        )
        .expect("train_heads");
        let report = calibrate_heads_with_report(&mut heads, &encoder, &questions, &examples)
            .expect("calibrate");
        let json = report.to_json();
        let object = json.as_object().expect("json object");
        let fitted = object["fitted"]["tone"].as_f64().expect("fitted tone");
        assert!((1.0..=1000.0).contains(&fitted));
        let before = object["before"]["tone"].as_object().expect("before tone");
        assert!(before.get("accuracy").and_then(Value::as_f64).is_some());
        assert!(before.get("ece").and_then(Value::as_f64).is_some());
        assert!(before.get("brier").and_then(Value::as_f64).is_some());
        assert_eq!(report.fitted.len(), 1);
        assert_eq!(report.before.len(), 1);
        assert_eq!(report.after.len(), 1);
    }

    #[test]
    fn apply_temperatures_rejects_unknown_questions() {
        let questions = noul_questions();
        let mut heads = DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("heads");
        let mut values = IndexMap::new();
        values.insert("missing".to_string(), 2.0);
        assert!(matches!(
            apply_temperatures(&mut heads, &values),
            Err(error) if error.code == ErrorCode::InvalidQuestion
        ));
        let mut valid = IndexMap::new();
        valid.insert("tone".to_string(), 2.5);
        apply_temperatures(&mut heads, &valid).expect("apply");
        assert_eq!(heads.temperatures().get("tone").copied(), Some(2.5));
    }
}
