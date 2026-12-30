//! 决策头 SFT 训练（REQ-TRAIN-HEADS-1）。
//!
//! 行为真源：`~/code/tools/decision-cascade/training/sft/train.py` 与
//! `training/recipe/train_heads.py`（v1.16.4）。
//!
//! - 每个问题独立：按 `build_prompt(state, spec)` 编码 `[n, dim]` 特征；
//! - 线性头：`noul` 用 BCE-with-logits（1 个 logit），`choice`/`score` 用交叉熵
//!   （`k` 个 logits，目标为选项索引 / 等级索引）；
//! - 优化器：Adam（beta1=0.9、beta2=0.999、eps=1e-8），小批量大小 32，
//!   索引由 `ChaCha8Rng` 以 `seed` 确定性采样（同配置同输入逐位可复现）；
//! - `choice_head="option_scoring"` 的线性训练当前不支持，显式返回
//!   `REQUEST_INVALID`（不静默降级）。
//!
//! 契约锚：REQ-TRAIN-HEADS-1；测试锚：TEST-TRAIN-1。

use indexmap::IndexMap;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::encoder::StateEncoder;
use crate::error::{ErrorCode, GscDecisionError};
use crate::heads::{DecisionHeads, Head, CHOICE_HEADS};
use crate::question::{build_prompt, QuestionSpec};

/// 默认特征维度（与参考脚本 `--dim` 缺省值一致）。
pub const DEFAULT_DIM: usize = 64;
/// 默认训练步数（参考脚本 `--train-steps` 缺省值）。
pub const DEFAULT_STEPS: usize = 200;
/// 默认学习率（参考脚本 `--lr` 缺省值）。
pub const DEFAULT_LR: f64 = 0.1;
/// 默认学习率下的小批量大小（参考 `SFTTrainer` 的 `batch_size=32`）。
pub const DEFAULT_BATCH_SIZE: usize = 32;
/// 默认 L2 权重衰减（关闭）。
pub const DEFAULT_L2: f64 = 0.0;
/// 默认随机种子。
pub const DEFAULT_TRAIN_SEED: u64 = 0;

const ADAM_BETA1: f64 = 0.9;
const ADAM_BETA2: f64 = 0.999;
const ADAM_EPS: f64 = 1e-8;

/// 单条带标签样本：`state` 为原始状态文本，`labels` 按问题名给标签。
///
/// 标签形状：`noul` 为 `0`/`1`；`choice` 为选项字符串；`score` 为等级整数索引。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LabeledExample {
    pub state: String,
    pub labels: IndexMap<String, Value>,
}

/// 头训练配置（REQ-TRAIN-HEADS-1）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub dim: usize,
    pub steps: usize,
    pub lr: f64,
    pub seed: u64,
    pub choice_head: String,
    pub l2: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_DIM,
            steps: DEFAULT_STEPS,
            lr: DEFAULT_LR,
            seed: DEFAULT_TRAIN_SEED,
            choice_head: "linear".to_string(),
            l2: DEFAULT_L2,
        }
    }
}

/// 解析后的标签目标。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LabelTarget {
    Noul(f64),
    Class(usize),
}

/// 解析 `noul` 标签（必须为 JSON 数字 0 或 1）。
pub(crate) fn parse_noul_label(value: &Value) -> Result<f64, GscDecisionError> {
    let number = value
        .as_f64()
        .ok_or_else(|| request_invalid(format!("noul label must be 0 or 1, got {value}")))?;
    if number == 0.0 {
        Ok(0.0)
    } else if number == 1.0 {
        Ok(1.0)
    } else {
        Err(request_invalid(format!(
            "noul label must be 0 or 1, got {value}"
        )))
    }
}

/// 解析 `choice` 标签（选项字符串，返回选项在 `options` 中的索引）。
pub(crate) fn parse_choice_label(
    options: &[String],
    value: &Value,
) -> Result<usize, GscDecisionError> {
    let text = value
        .as_str()
        .ok_or_else(|| request_invalid(format!("choice label must be a string, got {value}")))?;
    options
        .iter()
        .position(|option| option == text)
        .ok_or_else(|| request_invalid(format!("choice label {text:?} is not one of {options:?}")))
}

/// 解析 `score` 标签（等级整数索引，`0..levels.len()`）。
pub(crate) fn parse_score_label(n_levels: usize, value: &Value) -> Result<usize, GscDecisionError> {
    let raw = value
        .as_f64()
        .ok_or_else(|| request_invalid(format!("score label must be an integer, got {value}")))?;
    if !raw.is_finite() || raw.fract() != 0.0 || raw < 0.0 || raw >= n_levels as f64 {
        return Err(request_invalid(format!(
            "score label must be an integer in 0..{n_levels}, got {value}"
        )));
    }
    Ok(raw as usize)
}

/// 按问题规格解析标签。
pub(crate) fn parse_label(
    spec: &QuestionSpec,
    value: &Value,
) -> Result<LabelTarget, GscDecisionError> {
    match spec {
        QuestionSpec::Noul { .. } => parse_noul_label(value).map(LabelTarget::Noul),
        QuestionSpec::Choice { options, .. } => {
            parse_choice_label(options, value).map(LabelTarget::Class)
        }
        QuestionSpec::Score { levels, .. } => {
            parse_score_label(levels.len(), value).map(LabelTarget::Class)
        }
    }
}

/// 取某条样本的标签值；缺失按 `REQUEST_INVALID` 报错。
pub(crate) fn label_for_example<'a>(
    example: &'a LabeledExample,
    question: &str,
) -> Result<&'a Value, GscDecisionError> {
    example.labels.get(question).ok_or_else(|| {
        request_invalid(format!(
            "example is missing label for question {question:?}"
        ))
    })
}

/// 取某问题在全部样本上的标签值（保持样本顺序）。
pub(crate) fn labels_for_question(
    examples: &[LabeledExample],
    question: &str,
) -> Result<Vec<Value>, GscDecisionError> {
    let mut labels = Vec::with_capacity(examples.len());
    for example in examples {
        labels.push(label_for_example(example, question)?.clone());
    }
    Ok(labels)
}

/// 按问题构建 prompt 并批量编码特征 `[n_examples, dim]`（顺序与 `questions` 一致）。
pub(crate) fn encode_examples(
    encoder: &dyn StateEncoder,
    questions: &IndexMap<String, QuestionSpec>,
    examples: &[LabeledExample],
    expected_dim: usize,
) -> Result<IndexMap<String, Vec<Vec<f32>>>, GscDecisionError> {
    if expected_dim == 0 {
        return Err(request_invalid("decision heads dim must be > 0, got 0"));
    }
    let mut output = IndexMap::with_capacity(questions.len());
    for (name, spec) in questions {
        if examples.is_empty() {
            output.insert(name.clone(), Vec::new());
            continue;
        }
        let prompts: Vec<String> = examples
            .iter()
            .map(|example| build_prompt(&example.state, spec))
            .collect();
        let rows = encoder.encode(&prompts)?;
        if rows.len() != examples.len() {
            return Err(internal_error(format!(
                "encoder returned {} feature rows for {} prompts (question {name:?})",
                rows.len(),
                examples.len()
            )));
        }
        for (index, row) in rows.iter().enumerate() {
            if row.len() != expected_dim {
                return Err(request_invalid(format!(
                    "features dim {} does not match decision heads dim {} (question {name:?}, row {index})",
                    row.len(),
                    expected_dim
                )));
            }
        }
        output.insert(name.clone(), rows);
    }
    Ok(output)
}

/// 训练决策头（REQ-TRAIN-HEADS-1）。
///
/// 对 `questions` 中每个问题，将 `examples` 的状态经 [`build_prompt`] 构造 prompt 并编码；
/// 在确定性种子下用 Adam 小批量训练线性头 `steps` 步。返回与 `questions` 同序的
/// [`DecisionHeads`]，温度保持默认 `1.0`（后续由 [`crate::train::calibrate`] 校准）。
///
/// `choice_head` 仅支持 `"linear"`；`"option_scoring"` 返回 `REQUEST_INVALID`
/// （该训练路径尚未实现，不静默降级）。标签缺失/形状不符同样返回 `REQUEST_INVALID`。
pub fn train_heads(
    encoder: &dyn StateEncoder,
    questions: &IndexMap<String, QuestionSpec>,
    examples: &[LabeledExample],
    config: &TrainConfig,
) -> Result<DecisionHeads, GscDecisionError> {
    validate_config(config)?;
    if examples.is_empty() {
        return Err(request_invalid(
            "need at least one labeled example to train heads",
        ));
    }
    let mode = config.choice_head.trim().to_lowercase();
    if mode == "option_scoring" {
        return Err(request_invalid(
            "choice_head 'option_scoring' training is not implemented",
        ));
    }
    if !CHOICE_HEADS.contains(&mode.as_str()) {
        return Err(request_invalid(format!(
            "choice_head must be one of {CHOICE_HEADS:?}, got {:?}",
            config.choice_head
        )));
    }

    let features = encode_examples(encoder, questions, examples, config.dim)?;

    // 先整体校验并解析标签，避免训练中途才发现坏标签。
    let mut targets: IndexMap<String, Vec<LabelTarget>> = IndexMap::with_capacity(questions.len());
    for (name, spec) in questions {
        let mut row_targets = Vec::with_capacity(examples.len());
        for example in examples {
            let value = label_for_example(example, name)?;
            row_targets.push(parse_label(spec, value)?);
        }
        targets.insert(name.clone(), row_targets);
    }

    let mut heads = DecisionHeads::with_seed(config.dim, questions, "linear", None, config.seed)?;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut adam_states = Vec::with_capacity(heads.heads.len());
    for head in heads.heads.values() {
        let (weight_len, bias_len) = parameter_shapes(head)?;
        adam_states.push(AdamState::zeros(weight_len, bias_len));
    }

    for step in 1..=config.steps {
        for (head_index, (name, head)) in heads.heads.iter_mut().enumerate() {
            let rows = features
                .get(name.as_str())
                .ok_or_else(|| internal_error(format!("missing features for question {name:?}")))?;
            let head_targets = targets
                .get(name.as_str())
                .ok_or_else(|| internal_error(format!("missing targets for question {name:?}")))?;
            let state = adam_states
                .get_mut(head_index)
                .ok_or_else(|| internal_error("missing Adam state"))?;
            run_training_step(head, rows, head_targets, state, config, &mut rng, step)?;
        }
    }
    Ok(heads)
}

fn validate_config(config: &TrainConfig) -> Result<(), GscDecisionError> {
    if config.dim == 0 {
        return Err(request_invalid("decision heads dim must be > 0, got 0"));
    }
    if !config.lr.is_finite() || config.lr < 0.0 {
        return Err(request_invalid(format!(
            "learning rate must be finite and >= 0, got {}",
            config.lr
        )));
    }
    if !config.l2.is_finite() || config.l2 < 0.0 {
        return Err(request_invalid(format!(
            "l2 must be finite and >= 0, got {}",
            config.l2
        )));
    }
    Ok(())
}

fn parameter_shapes(head: &Head) -> Result<(usize, usize), GscDecisionError> {
    match head {
        Head::Noul(noul) => Ok((noul.weight.len(), 1)),
        Head::Choice(choice) => Ok((choice.weight.len(), choice.bias.len())),
        Head::Score(score) => Ok((score.weight.len(), score.bias.len())),
        Head::OptionScoringChoiceHead(_) => Err(request_invalid(
            "choice_head 'option_scoring' training is not implemented",
        )),
    }
}

fn run_training_step(
    head: &mut Head,
    rows: &[Vec<f32>],
    targets: &[LabelTarget],
    state: &mut AdamState,
    config: &TrainConfig,
    rng: &mut ChaCha8Rng,
    step: usize,
) -> Result<(), GscDecisionError> {
    if rows.is_empty() {
        return Err(internal_error("cannot train on empty features"));
    }
    let batch = DEFAULT_BATCH_SIZE.min(rows.len());
    let mut indices = Vec::with_capacity(batch);
    for _ in 0..batch {
        indices.push(rng.gen_range(0..rows.len()));
    }
    let (weight_grad, bias_grad) = head_gradients(head, rows, targets, &indices, config.l2)?;
    apply_adam(head, state, &weight_grad, &bias_grad, config.lr, step)
}

fn head_gradients(
    head: &Head,
    rows: &[Vec<f32>],
    targets: &[LabelTarget],
    indices: &[usize],
    l2: f64,
) -> Result<(Vec<f64>, Vec<f64>), GscDecisionError> {
    if indices.is_empty() {
        return Err(internal_error("training batch must not be empty"));
    }
    let batch = indices.len() as f64;
    match head {
        Head::Noul(noul) => {
            let dim = noul.weight.len();
            let mut weight_grad = vec![0.0_f64; dim];
            let mut bias_grad = 0.0_f64;
            for &index in indices {
                let row = rows
                    .get(index)
                    .ok_or_else(|| internal_error("training batch index out of range"))?;
                if row.len() != dim {
                    return Err(request_invalid(format!(
                        "features dim {} does not match noul head dim {dim}",
                        row.len()
                    )));
                }
                let target = match targets.get(index) {
                    Some(LabelTarget::Noul(value)) => *value,
                    _ => return Err(internal_error("noul target mismatch")),
                };
                let mut logit = f64::from(noul.bias);
                for col in 0..dim {
                    logit += f64::from(noul.weight[col]) * f64::from(row[col]);
                }
                let delta = (sigmoid_f64(logit) - target) / batch;
                for col in 0..dim {
                    weight_grad[col] += delta * f64::from(row[col]);
                }
                bias_grad += delta;
            }
            if l2 > 0.0 {
                for (grad, weight) in weight_grad.iter_mut().zip(noul.weight.iter()) {
                    *grad += l2 * f64::from(*weight);
                }
            }
            Ok((weight_grad, vec![bias_grad]))
        }
        Head::Choice(choice) => {
            let classes = choice.options.len();
            if classes == 0 {
                return Err(internal_error("choice head has no options"));
            }
            let dim = choice.weight.len() / classes;
            if choice.weight.len() != classes * dim || choice.bias.len() != classes {
                return Err(internal_error("choice head shape mismatch"));
            }
            let mut weight_grad = vec![0.0_f64; classes * dim];
            let mut bias_grad = vec![0.0_f64; classes];
            for &index in indices {
                let row = rows
                    .get(index)
                    .ok_or_else(|| internal_error("training batch index out of range"))?;
                if row.len() != dim {
                    return Err(request_invalid(format!(
                        "features dim {} does not match choice head dim {dim}",
                        row.len()
                    )));
                }
                let target = match targets.get(index) {
                    Some(LabelTarget::Class(value)) if *value < classes => *value,
                    _ => return Err(internal_error("choice target mismatch")),
                };
                let mut logits = vec![0.0_f64; classes];
                for class in 0..classes {
                    let offset = class * dim;
                    let mut value = f64::from(choice.bias[class]);
                    for col in 0..dim {
                        value += f64::from(choice.weight[offset + col]) * f64::from(row[col]);
                    }
                    logits[class] = value;
                }
                let probabilities = softmax_f64(&logits);
                for class in 0..classes {
                    let mut delta = probabilities[class];
                    if class == target {
                        delta -= 1.0;
                    }
                    delta /= batch;
                    let offset = class * dim;
                    for col in 0..dim {
                        weight_grad[offset + col] += delta * f64::from(row[col]);
                    }
                    bias_grad[class] += delta;
                }
            }
            if l2 > 0.0 {
                for (grad, weight) in weight_grad.iter_mut().zip(choice.weight.iter()) {
                    *grad += l2 * f64::from(*weight);
                }
            }
            Ok((weight_grad, bias_grad))
        }
        Head::Score(score) => {
            let classes = score.levels.len();
            if classes == 0 {
                return Err(internal_error("score head has no levels"));
            }
            let dim = score.weight.len() / classes;
            if score.weight.len() != classes * dim || score.bias.len() != classes {
                return Err(internal_error("score head shape mismatch"));
            }
            let mut weight_grad = vec![0.0_f64; classes * dim];
            let mut bias_grad = vec![0.0_f64; classes];
            for &index in indices {
                let row = rows
                    .get(index)
                    .ok_or_else(|| internal_error("training batch index out of range"))?;
                if row.len() != dim {
                    return Err(request_invalid(format!(
                        "features dim {} does not match score head dim {dim}",
                        row.len()
                    )));
                }
                let target = match targets.get(index) {
                    Some(LabelTarget::Class(value)) if *value < classes => *value,
                    _ => return Err(internal_error("score target mismatch")),
                };
                let mut logits = vec![0.0_f64; classes];
                for class in 0..classes {
                    let offset = class * dim;
                    let mut value = f64::from(score.bias[class]);
                    for col in 0..dim {
                        value += f64::from(score.weight[offset + col]) * f64::from(row[col]);
                    }
                    logits[class] = value;
                }
                let probabilities = softmax_f64(&logits);
                for class in 0..classes {
                    let mut delta = probabilities[class];
                    if class == target {
                        delta -= 1.0;
                    }
                    delta /= batch;
                    let offset = class * dim;
                    for col in 0..dim {
                        weight_grad[offset + col] += delta * f64::from(row[col]);
                    }
                    bias_grad[class] += delta;
                }
            }
            if l2 > 0.0 {
                for (grad, weight) in weight_grad.iter_mut().zip(score.weight.iter()) {
                    *grad += l2 * f64::from(*weight);
                }
            }
            Ok((weight_grad, bias_grad))
        }
        Head::OptionScoringChoiceHead(_) => Err(request_invalid(
            "choice_head 'option_scoring' training is not implemented",
        )),
    }
}

struct AdamState {
    m_weight: Vec<f64>,
    v_weight: Vec<f64>,
    m_bias: Vec<f64>,
    v_bias: Vec<f64>,
}

impl AdamState {
    fn zeros(weight_len: usize, bias_len: usize) -> Self {
        Self {
            m_weight: vec![0.0_f64; weight_len],
            v_weight: vec![0.0_f64; weight_len],
            m_bias: vec![0.0_f64; bias_len],
            v_bias: vec![0.0_f64; bias_len],
        }
    }
}

fn apply_adam(
    head: &mut Head,
    state: &mut AdamState,
    weight_grad: &[f64],
    bias_grad: &[f64],
    lr: f64,
    step: usize,
) -> Result<(), GscDecisionError> {
    let beta1_correction = 1.0 - ADAM_BETA1.powi(step as i32);
    let beta2_correction = 1.0 - ADAM_BETA2.powi(step as i32);
    match head {
        Head::Noul(noul) => {
            if weight_grad.len() != noul.weight.len()
                || bias_grad.len() != 1
                || state.m_weight.len() != noul.weight.len()
                || state.v_weight.len() != noul.weight.len()
                || state.m_bias.len() != 1
                || state.v_bias.len() != 1
            {
                return Err(internal_error("noul gradient shape mismatch"));
            }
            adam_update_slice(
                &mut noul.weight,
                weight_grad,
                &mut state.m_weight,
                &mut state.v_weight,
                lr,
                beta1_correction,
                beta2_correction,
            );
            let updated_bias = adam_update_scalar(
                noul.bias,
                bias_grad[0],
                &mut state.m_bias[0],
                &mut state.v_bias[0],
                lr,
                beta1_correction,
                beta2_correction,
            );
            noul.bias = updated_bias;
        }
        Head::Choice(choice) => {
            if weight_grad.len() != choice.weight.len()
                || bias_grad.len() != choice.bias.len()
                || state.m_weight.len() != choice.weight.len()
                || state.v_weight.len() != choice.weight.len()
                || state.m_bias.len() != choice.bias.len()
                || state.v_bias.len() != choice.bias.len()
            {
                return Err(internal_error("choice gradient shape mismatch"));
            }
            adam_update_slice(
                &mut choice.weight,
                weight_grad,
                &mut state.m_weight,
                &mut state.v_weight,
                lr,
                beta1_correction,
                beta2_correction,
            );
            adam_update_slice(
                &mut choice.bias,
                bias_grad,
                &mut state.m_bias,
                &mut state.v_bias,
                lr,
                beta1_correction,
                beta2_correction,
            );
        }
        Head::Score(score) => {
            if weight_grad.len() != score.weight.len()
                || bias_grad.len() != score.bias.len()
                || state.m_weight.len() != score.weight.len()
                || state.v_weight.len() != score.weight.len()
                || state.m_bias.len() != score.bias.len()
                || state.v_bias.len() != score.bias.len()
            {
                return Err(internal_error("score gradient shape mismatch"));
            }
            adam_update_slice(
                &mut score.weight,
                weight_grad,
                &mut state.m_weight,
                &mut state.v_weight,
                lr,
                beta1_correction,
                beta2_correction,
            );
            adam_update_slice(
                &mut score.bias,
                bias_grad,
                &mut state.m_bias,
                &mut state.v_bias,
                lr,
                beta1_correction,
                beta2_correction,
            );
        }
        Head::OptionScoringChoiceHead(_) => {
            return Err(request_invalid(
                "choice_head 'option_scoring' training is not implemented",
            ))
        }
    }
    Ok(())
}

fn adam_update_slice(
    params: &mut [f32],
    grads: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    beta1_correction: f64,
    beta2_correction: f64,
) {
    for (index, param) in params.iter_mut().enumerate() {
        let grad = grads[index];
        m[index] = ADAM_BETA1 * m[index] + (1.0 - ADAM_BETA1) * grad;
        v[index] = ADAM_BETA2 * v[index] + (1.0 - ADAM_BETA2) * grad * grad;
        let m_hat = m[index] / beta1_correction;
        let v_hat = v[index] / beta2_correction;
        let updated = f64::from(*param) - lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
        *param = updated as f32;
    }
}

fn adam_update_scalar(
    param: f32,
    grad: f64,
    m: &mut f64,
    v: &mut f64,
    lr: f64,
    beta1_correction: f64,
    beta2_correction: f64,
) -> f32 {
    *m = ADAM_BETA1 * *m + (1.0 - ADAM_BETA1) * grad;
    *v = ADAM_BETA2 * *v + (1.0 - ADAM_BETA2) * grad * grad;
    let m_hat = *m / beta1_correction;
    let v_hat = *v / beta2_correction;
    let updated = f64::from(param) - lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
    updated as f32
}

fn sigmoid_f64(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let exp_z = z.exp();
        exp_z / (1.0 + exp_z)
    }
}

fn softmax_f64(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits
        .iter()
        .fold(f64::NEG_INFINITY, |current, value| current.max(*value));
    let exp_values: Vec<f64> = logits.iter().map(|value| (value - max).exp()).collect();
    let total: f64 = exp_values.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        let uniform = 1.0 / logits.len() as f64;
        return vec![uniform; logits.len()];
    }
    exp_values.into_iter().map(|value| value / total).collect()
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
    use crate::schema::DecisionResult;
    use crate::train::metrics::nll;
    use serde_json::json;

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
                    } else if self.dim > 1 && state.contains("zzbeta") {
                        row[1] = 1.0;
                    } else if self.dim > 2 && state.contains("zzgamma") {
                        row[2] = 1.0;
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
                instructions: "Is the statement positive?".to_string(),
                criteria: Some(["positive".to_string(), "negative".to_string()]),
            },
        );
        questions
    }

    fn choice_questions() -> IndexMap<String, QuestionSpec> {
        let mut questions = IndexMap::new();
        questions.insert(
            "route".to_string(),
            QuestionSpec::Choice {
                instructions: "Which route?".to_string(),
                options: vec!["left".to_string(), "right".to_string()],
                criteria: None,
            },
        );
        questions
    }

    fn score_questions() -> IndexMap<String, QuestionSpec> {
        let mut questions = IndexMap::new();
        questions.insert(
            "grade".to_string(),
            QuestionSpec::Score {
                instructions: "Which grade?".to_string(),
                levels: vec!["low".to_string(), "high".to_string()],
                criteria: None,
            },
        );
        questions
    }

    fn example(state: &str, entries: &[(&str, Value)]) -> LabeledExample {
        let mut labels = IndexMap::new();
        for (name, value) in entries {
            labels.insert((*name).to_string(), value.clone());
        }
        LabeledExample {
            state: state.to_string(),
            labels,
        }
    }

    fn binary_examples() -> Vec<LabeledExample> {
        vec![
            example("zzalpha first", &[("tone", json!(1))]),
            example("zzalpha second", &[("tone", json!(1))]),
            example("zzbeta first", &[("tone", json!(0))]),
            example("zzbeta second", &[("tone", json!(0))]),
        ]
    }

    fn config(dim: usize, steps: usize) -> TrainConfig {
        TrainConfig {
            dim,
            steps,
            lr: DEFAULT_LR,
            seed: 0,
            choice_head: "linear".to_string(),
            l2: 0.0,
        }
    }

    fn noul_probability(heads: &DecisionHeads, question: &str, features: &[f32]) -> f64 {
        match heads
            .evaluate_single(question, features)
            .expect("evaluate_single")
        {
            DecisionResult::Noul(result) => result.noul,
            other => panic!("expected noul result, got {other:?}"),
        }
    }

    /// 二分类 NLL：每行 `[class0_prob, class1_prob] = [1 - p, p]`，标签为真实类别。
    fn binary_nll(positive_probs: &[f64], labels: &[usize]) -> f64 {
        let mut flat = Vec::with_capacity(positive_probs.len() * 2);
        for probability in positive_probs {
            flat.push(1.0 - *probability);
            flat.push(*probability);
        }
        nll(&flat, labels)
    }

    #[test]
    fn noul_training_learns_separable_data() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let trained = train_heads(&encoder, &questions, &examples, &config(2, 200))
            .expect("train_heads should succeed");
        let positive = noul_probability(&trained, "tone", &[1.0, 0.0]);
        let negative = noul_probability(&trained, "tone", &[0.0, 1.0]);
        assert!(positive > 0.5, "positive probability {positive}");
        assert!(negative < 0.5, "negative probability {negative}");

        let baseline =
            DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("baseline heads");
        let baseline_positive = noul_probability(&baseline, "tone", &[1.0, 0.0]);
        let baseline_negative = noul_probability(&baseline, "tone", &[0.0, 1.0]);
        let trained_nll = binary_nll(&[positive, positive, negative, negative], &[1, 1, 0, 0]);
        let baseline_nll = binary_nll(
            &[
                baseline_positive,
                baseline_positive,
                baseline_negative,
                baseline_negative,
            ],
            &[1, 1, 0, 0],
        );
        assert!(
            trained_nll < baseline_nll,
            "trained nll {trained_nll} should beat baseline {baseline_nll}"
        );
    }

    #[test]
    fn choice_training_learns_separable_data() {
        let questions = choice_questions();
        let examples = vec![
            example("zzalpha a", &[("route", json!("left"))]),
            example("zzalpha b", &[("route", json!("left"))]),
            example("zzbeta a", &[("route", json!("right"))]),
            example("zzbeta b", &[("route", json!("right"))]),
        ];
        let encoder = MarkerEncoder { dim: 2 };
        let heads = train_heads(&encoder, &questions, &examples, &config(2, 250))
            .expect("train_heads should succeed");
        let left = heads
            .evaluate_single("route", &[1.0, 0.0])
            .expect("left decision");
        let right = heads
            .evaluate_single("route", &[0.0, 1.0])
            .expect("right decision");
        match (&left, &right) {
            (DecisionResult::Choice(a), DecisionResult::Choice(b)) => {
                assert_eq!(a.choice, "left");
                assert_eq!(b.choice, "right");
                assert!(a.confidence > 0.5);
                assert!(b.confidence > 0.5);
            }
            _ => panic!("expected choice decisions"),
        }
    }

    #[test]
    fn score_training_learns_levels() {
        let questions = score_questions();
        let examples = vec![
            example("zzalpha a", &[("grade", json!(1))]),
            example("zzalpha b", &[("grade", json!(1))]),
            example("zzbeta a", &[("grade", json!(0))]),
            example("zzbeta b", &[("grade", json!(0))]),
        ];
        let encoder = MarkerEncoder { dim: 2 };
        let heads = train_heads(&encoder, &questions, &examples, &config(2, 250))
            .expect("train_heads should succeed");
        let high = heads
            .evaluate_single("grade", &[1.0, 0.0])
            .expect("high decision");
        let low = heads
            .evaluate_single("grade", &[0.0, 1.0])
            .expect("low decision");
        match (&high, &low) {
            (DecisionResult::Score(a), DecisionResult::Score(b)) => {
                assert!(a.score > 0.5, "high score {}", a.score);
                assert!(b.score < 0.5, "low score {}", b.score);
            }
            _ => panic!("expected score decisions"),
        }
    }

    #[test]
    fn deterministic_seed_produces_identical_heads() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let left = train_heads(&encoder, &questions, &examples, &config(2, 30)).expect("left");
        let right = train_heads(&encoder, &questions, &examples, &config(2, 30)).expect("right");
        match (
            left.heads.get("tone").expect("left head"),
            right.heads.get("tone").expect("right head"),
        ) {
            (Head::Noul(a), Head::Noul(b)) => {
                assert_eq!(a.weight, b.weight);
                assert_eq!(a.bias, b.bias);
                assert_eq!(a.temperature, b.temperature);
            }
            _ => panic!("expected noul heads"),
        }
    }

    #[test]
    fn zero_steps_returns_seeded_heads() {
        let questions = noul_questions();
        let examples = binary_examples();
        let encoder = MarkerEncoder { dim: 2 };
        let trained = train_heads(&encoder, &questions, &examples, &config(2, 0)).expect("trained");
        let seeded = DecisionHeads::with_seed(2, &questions, "linear", None, 0).expect("seeded");
        match (
            trained.heads.get("tone").expect("trained head"),
            seeded.heads.get("tone").expect("seeded head"),
        ) {
            (Head::Noul(a), Head::Noul(b)) => {
                assert_eq!(a.weight, b.weight);
                assert_eq!(a.bias, b.bias);
            }
            _ => panic!("expected noul heads"),
        }
    }

    #[test]
    fn option_scoring_training_is_rejected_explicitly() {
        let questions = choice_questions();
        let examples = vec![example("zzalpha", &[("route", json!("left"))])];
        let encoder = MarkerEncoder { dim: 2 };
        let mut cfg = config(2, 1);
        cfg.choice_head = "option_scoring".to_string();
        let error = train_heads(&encoder, &questions, &examples, &cfg)
            .expect_err("option_scoring training must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("not implemented"));
    }

    #[test]
    fn unknown_choice_head_is_rejected() {
        let questions = choice_questions();
        let examples = vec![example("zzalpha", &[("route", json!("left"))])];
        let encoder = MarkerEncoder { dim: 2 };
        let mut cfg = config(2, 1);
        cfg.choice_head = "bogus".to_string();
        let error = train_heads(&encoder, &questions, &examples, &cfg)
            .expect_err("unknown choice_head must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn missing_label_is_rejected() {
        let questions = noul_questions();
        let examples = vec![example("zzalpha", &[("other", json!(1))])];
        let encoder = MarkerEncoder { dim: 2 };
        let error = train_heads(&encoder, &questions, &examples, &config(2, 1))
            .expect_err("missing label must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn invalid_noul_and_choice_labels_are_rejected() {
        let encoder = MarkerEncoder { dim: 2 };
        let noul_q = noul_questions();
        let noul_examples = vec![example("zzalpha", &[("tone", json!(2))])];
        let error = train_heads(&encoder, &noul_q, &noul_examples, &config(2, 1))
            .expect_err("noul label 2 must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let choice_q = choice_questions();
        let choice_examples = vec![example("zzalpha", &[("route", json!("middle"))])];
        let error = train_heads(&encoder, &choice_q, &choice_examples, &config(2, 1))
            .expect_err("unknown option must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn invalid_score_labels_are_rejected() {
        let encoder = MarkerEncoder { dim: 2 };
        let questions = score_questions();
        for bad in [json!(2), json!(-1), json!(1.5), json!("high")] {
            let examples = vec![example("zzalpha", &[("grade", bad.clone())])];
            let error = train_heads(&encoder, &questions, &examples, &config(2, 1))
                .expect_err("invalid score label must be rejected");
            assert_eq!(error.code, ErrorCode::RequestInvalid);
        }
    }

    #[test]
    fn empty_examples_and_invalid_config_are_rejected() {
        let encoder = MarkerEncoder { dim: 2 };
        let questions = noul_questions();
        let error = train_heads(&encoder, &questions, &[], &config(2, 1))
            .expect_err("empty examples must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let examples = binary_examples();
        let mut bad_lr = config(2, 1);
        bad_lr.lr = -0.1;
        let error = train_heads(&encoder, &questions, &examples, &bad_lr)
            .expect_err("negative lr must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);

        let mut bad_l2 = config(2, 1);
        bad_l2.l2 = -1.0;
        let error = train_heads(&encoder, &questions, &examples, &bad_l2)
            .expect_err("negative l2 must be rejected");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn feature_dimension_mismatch_is_rejected() {
        let encoder = MarkerEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = binary_examples();
        let error = train_heads(&encoder, &questions, &examples, &config(3, 1))
            .expect_err("encoder dim 2 vs requested dim 3 must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn l2_penalty_changes_fitted_weights() {
        let encoder = MarkerEncoder { dim: 2 };
        let questions = noul_questions();
        let examples = binary_examples();
        let plain = train_heads(&encoder, &questions, &examples, &config(2, 40)).expect("plain");
        let mut cfg = config(2, 40);
        cfg.l2 = 5.0;
        let regularized = train_heads(&encoder, &questions, &examples, &cfg).expect("regularized");
        let plain_norm = match plain.heads.get("tone").expect("plain head") {
            Head::Noul(head) => head.weight.iter().map(|v| v * v).sum::<f32>(),
            _ => panic!("expected noul head"),
        };
        let regularized_norm = match regularized.heads.get("tone").expect("regularized head") {
            Head::Noul(head) => head.weight.iter().map(|v| v * v).sum::<f32>(),
            _ => panic!("expected noul head"),
        };
        assert!(regularized_norm < plain_norm);
    }
}
