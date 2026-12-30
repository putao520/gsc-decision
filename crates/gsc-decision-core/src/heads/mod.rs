//! 决策头：特征 → 类型化概率（REQ-HEAD-LINEAR-1 / REQ-HEAD-OPTION-2 / REQ-HEAD-CKPT-3）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/decision_head/heads.py`（v1.16.4）。
//!
//! - 线性头：`NoulHead` / `ChoiceHead` / `ScoreHead`；logits 先按 temperature 缩放
//!   （`scaled_logits = logits / temperature`），再经 sigmoid / softmax 得到分布。
//! - 选项打分头：`OptionScoringChoiceHead`，
//!   `logits_i = <state_proj(f), option_proj(e_i)> / sqrt(dim)`。
//! - checkpoint：写出 safetensors（`__metadata__` 保存 header 字段）；读取支持
//!   safetensors 与 PyTorch `.pt`（`pytorch-reader`）。
//!
//! 未训练头初始化说明：参考实现依赖 `torch.manual_seed(seed)` + `nn.Linear` 默认
//! 初始化；Rust 侧用 `ChaCha8Rng::seed_from_u64(seed)` 生成 Kaiming 缩放的确定性
//! 小权重（weight/bias 同为 `U(-1/sqrt(fan_in), 1/sqrt(fan_in))`），**不与 torch
//! 逐位对拍**（SPEC 未要求未训练头与 torch 逐位一致）。

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use pytorch_reader::{DType as PyTorchDType, PickleValue, PytorchReader, Tensor as PyTorchTensor};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::{build_option_prompt, spec_from_dict, spec_to_dict, QuestionSpec};
use crate::schema::{
    migrate_checkpoint, ChoiceResult, DecisionResult, NoulResult, SchemaError, ScoreResult,
    CHECKPOINT_VERSION,
};

/// 支持的 choice 头模式（REQ-HEAD-OPTION-2 / REQ-HEAD-LINEAR-1）。
pub const CHOICE_HEADS: [&str; 2] = ["linear", "option_scoring"];

/// 未训练头在 [`DecisionHeads::new`] 中使用的默认确定性种子（对应服务默认 `seed=0`）。
pub const DEFAULT_HEAD_SEED: u64 = 0;

fn invalid_question(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::InvalidQuestion, message)
}

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn internal_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::Internal, message)
}

fn schema_error(context: &str, error: SchemaError) -> GscDecisionError {
    internal_error(format!("{context}: {error}"))
}

fn validate_temperature_value(temperature: f64) -> Result<(), GscDecisionError> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(request_invalid(format!(
            "temperature must be > 0, got {temperature}"
        )));
    }
    Ok(())
}

fn scale_logits(logits: Vec<f32>, temperature: f64) -> Result<Vec<f32>, GscDecisionError> {
    validate_temperature_value(temperature)?;
    Ok(logits
        .into_iter()
        .map(|logit| (f64::from(logit) / temperature) as f32)
        .collect())
}

fn sigmoid_f64(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponents: Vec<f64> = logits
        .iter()
        .map(|logit| (f64::from(*logit) - f64::from(max)).exp())
        .collect();
    let total: f64 = exponents.iter().sum();
    exponents.into_iter().map(|value| value / total).collect()
}

fn choice_result_from_logits(
    logits: &[f32],
    options: &[String],
) -> Result<ChoiceResult, GscDecisionError> {
    if logits.len() != options.len() {
        return Err(internal_error(format!(
            "choice logits length {} != options length {}",
            logits.len(),
            options.len()
        )));
    }
    let probabilities = softmax_f64(logits);
    let mut distribution = IndexMap::with_capacity(options.len());
    for (option, probability) in options.iter().zip(probabilities.iter().copied()) {
        distribution.insert(option.clone(), probability);
    }
    let mut choice_index = 0usize;
    let mut best_probability = f64::NEG_INFINITY;
    for (index, probability) in probabilities.iter().copied().enumerate() {
        // 严格大于：并列时保留 options 顺序中的首项（Python `max` 语义）。
        if probability > best_probability {
            best_probability = probability;
            choice_index = index;
        }
    }
    let choice = options
        .get(choice_index)
        .ok_or_else(|| invalid_question("choice question has no options"))?;
    ChoiceResult::new(choice.clone(), distribution, options)
        .map_err(|error| schema_error("choice result", error))
}

/// 二分类头：`Linear(dim, 1)`，`p = sigmoid(logit / T)`（REQ-HEAD-LINEAR-1）。
///
/// `weight` 形状 `[1, dim]`（行主序展平），`bias` 为标量。
#[derive(Clone, Debug, PartialEq)]
pub struct NoulHead {
    pub weight: Vec<f32>,
    pub bias: f32,
    pub temperature: f64,
}

impl NoulHead {
    /// 零初始化（未训练头由调用方按 seed 初始化，见 [`DecisionHeads::with_seed`]）。
    pub fn new(dim: usize) -> Self {
        Self {
            weight: vec![0.0_f32; dim],
            bias: 0.0,
            temperature: 1.0,
        }
    }

    /// 原始 logit：`weight · features + bias`（f32 累加，与 torch Linear 对齐）。
    ///
    /// 契约签名返回 `f32`；`features` 维度和 `weight` 不符时 panic（调用方应走
    /// [`DecisionHeads::logits`] / [`DecisionHeads::evaluate`] 返回结构化错误）。
    pub fn logits(&self, features: &[f32]) -> f32 {
        assert_eq!(
            features.len(),
            self.weight.len(),
            "features dim {} does not match noul head dim {}",
            features.len(),
            self.weight.len()
        );
        let mut total = 0.0_f32;
        for (weight, feature) in self.weight.iter().zip(features.iter()) {
            total += *weight * *feature;
        }
        total + self.bias
    }

    /// 温度缩放后的 logit：`logits / temperature`。
    pub fn scaled_logits(&self, features: &[f32]) -> f32 {
        (f64::from(self.logits(features)) / self.temperature) as f32
    }

    /// 设置温度；要求有限且 `> 0`，否则报错（REQ-HEAD-LINEAR-1-AC01）。
    pub fn set_temperature(&mut self, temperature: f64) -> Result<(), GscDecisionError> {
        validate_temperature_value(temperature)?;
        self.temperature = temperature;
        Ok(())
    }

    /// 前向：`p = sigmoid(scaled_logits)` → [`NoulResult`]（confidence = `2|p-0.5|`）。
    pub fn forward(&self, features: &[f32]) -> Result<NoulResult, GscDecisionError> {
        if features.len() != self.weight.len() {
            return Err(request_invalid(format!(
                "features dim {} does not match noul head dim {}",
                features.len(),
                self.weight.len()
            )));
        }
        let probability = sigmoid_f64(f64::from(self.scaled_logits(features)));
        NoulResult::new(probability).map_err(|error| schema_error("noul result", error))
    }
}

/// 多选头：`Linear(dim, k)`，`softmax(scaled_logits)` → 按 options 顺序的概率表
/// （REQ-HEAD-LINEAR-1-AC02）。
///
/// `weight` 形状 `[k, dim]`（行主序展平），`bias` 形状 `[k]`。
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceHead {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub options: Vec<String>,
    pub temperature: f64,
}

impl ChoiceHead {
    /// 零初始化；`options` 的顺序即概率表与 choice 顺序。
    pub fn new<I, S>(dim: usize, options: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let options: Vec<String> = options.into_iter().map(Into::into).collect();
        let output_dim = options.len();
        Self {
            weight: vec![0.0_f32; output_dim.saturating_mul(dim)],
            bias: vec![0.0_f32; output_dim],
            options,
            temperature: 1.0,
        }
    }

    fn dim(&self) -> Result<usize, GscDecisionError> {
        let output_dim = self.options.len();
        if self.bias.len() != output_dim {
            return Err(internal_error(format!(
                "choice head bias len {} != options len {output_dim}",
                self.bias.len()
            )));
        }
        if output_dim == 0 {
            if !self.weight.is_empty() {
                return Err(internal_error(
                    "choice head has no options but non-empty weight",
                ));
            }
            return Ok(0);
        }
        if !self.weight.len().is_multiple_of(output_dim) {
            return Err(internal_error(format!(
                "choice head weight len {} is not divisible by options len {output_dim}",
                self.weight.len()
            )));
        }
        Ok(self.weight.len() / output_dim)
    }

    /// 原始 logits（长度 `k`，对应 `options` 顺序）。
    pub fn logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        let output_dim = self.options.len();
        let dim = self.dim()?;
        if features.len() != dim {
            return Err(request_invalid(format!(
                "features dim {} does not match choice head dim {dim}",
                features.len()
            )));
        }
        let mut logits = Vec::with_capacity(output_dim);
        for row in 0..output_dim {
            let offset = row * dim;
            let mut total = 0.0_f32;
            for col in 0..dim {
                total += self.weight[offset + col] * features[col];
            }
            logits.push(total + self.bias[row]);
        }
        Ok(logits)
    }

    /// 温度缩放后的 logits。
    pub fn scaled_logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        let logits = self.logits(features)?;
        scale_logits(logits, self.temperature)
    }

    /// 设置温度；要求有限且 `> 0`。
    pub fn set_temperature(&mut self, temperature: f64) -> Result<(), GscDecisionError> {
        validate_temperature_value(temperature)?;
        self.temperature = temperature;
        Ok(())
    }

    /// 前向：`softmax(scaled_logits)` → [`ChoiceResult`]（并列取 options 首项）。
    pub fn forward(&self, features: &[f32]) -> Result<ChoiceResult, GscDecisionError> {
        let logits = self.scaled_logits(features)?;
        choice_result_from_logits(&logits, &self.options)
    }
}

/// 选项打分头：状态与选项文本嵌入的双线性打分（REQ-HEAD-OPTION-2）。
///
/// `state_proj` 与 `option_proj` 均为 `[dim, dim]` 行主序（无 bias），
/// `option_embeddings` 为 `[k, dim]`（不入 checkpoint，由调用方按编码器现算）。
#[derive(Clone, Debug, PartialEq)]
pub struct OptionScoringChoiceHead {
    pub state_proj: Vec<f32>,
    pub option_proj: Vec<f32>,
    pub option_embeddings: Vec<Vec<f32>>,
    pub options: Vec<String>,
    pub temperature: f64,
}

impl OptionScoringChoiceHead {
    /// 构造并校验 `option_embeddings` 形状 `[k, dim]`、`k == options.len()`。
    pub fn new<I, S>(
        dim: usize,
        options: I,
        option_embeddings: Vec<Vec<f32>>,
    ) -> Result<Self, GscDecisionError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let options: Vec<String> = options.into_iter().map(Into::into).collect();
        if dim == 0 {
            return Err(invalid_question(
                "option_scoring choice head requires dim > 0",
            ));
        }
        let matrix_len = dim
            .checked_mul(dim)
            .ok_or_else(|| invalid_question("option_scoring choice head dim overflows"))?;
        if option_embeddings.len() != options.len() {
            return Err(invalid_question(format!(
                "option_embeddings must be ({}, {dim}), got {} rows",
                options.len(),
                option_embeddings.len()
            )));
        }
        for (index, row) in option_embeddings.iter().enumerate() {
            if row.len() != dim {
                return Err(invalid_question(format!(
                    "option_embeddings must be ({}, {dim}), got row {index} with dim {}",
                    options.len(),
                    row.len()
                )));
            }
        }
        Ok(Self {
            state_proj: vec![0.0_f32; matrix_len],
            option_proj: vec![0.0_f32; matrix_len],
            option_embeddings,
            options,
            temperature: 1.0,
        })
    }

    fn derive_dim(&self) -> Result<usize, GscDecisionError> {
        let matrix_len = self.state_proj.len();
        let dim = (matrix_len as f64).sqrt() as usize;
        if dim == 0 || dim.checked_mul(dim) != Some(matrix_len) {
            return Err(internal_error(
                "option scoring state_proj must be a square matrix",
            ));
        }
        if self.option_proj.len() != matrix_len {
            return Err(internal_error(
                "option scoring option_proj shape does not match state_proj",
            ));
        }
        if self.option_embeddings.len() != self.options.len() {
            return Err(internal_error(format!(
                "option scoring embeddings rows {} != options len {}",
                self.option_embeddings.len(),
                self.options.len()
            )));
        }
        for (index, row) in self.option_embeddings.iter().enumerate() {
            if row.len() != dim {
                return Err(internal_error(format!(
                    "option scoring embedding row {index} has dim {}, expected {dim}",
                    row.len()
                )));
            }
        }
        Ok(dim)
    }

    /// 原始 logits：`<state_proj(f), option_proj(e_i)> * dim^-0.5`。
    pub fn logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        let dim = self.derive_dim()?;
        if features.len() != dim {
            return Err(request_invalid(format!(
                "features dim {} does not match option scoring head dim {dim}",
                features.len()
            )));
        }
        let mut state = vec![0.0_f32; dim];
        for (row, slot) in state.iter_mut().enumerate() {
            let offset = row * dim;
            let mut total = 0.0_f32;
            for col in 0..dim {
                total += self.state_proj[offset + col] * features[col];
            }
            *slot = total;
        }
        let scale = (dim as f64).powf(-0.5) as f32;
        let mut logits = Vec::with_capacity(self.option_embeddings.len());
        let mut projected = vec![0.0_f32; dim];
        for embedding in &self.option_embeddings {
            for (row, slot) in projected.iter_mut().enumerate() {
                let offset = row * dim;
                let mut total = 0.0_f32;
                for col in 0..dim {
                    total += self.option_proj[offset + col] * embedding[col];
                }
                *slot = total;
            }
            let mut dot = 0.0_f32;
            for (state_value, option_value) in state.iter().zip(projected.iter()) {
                dot += *state_value * *option_value;
            }
            logits.push(dot * scale);
        }
        Ok(logits)
    }

    /// 温度缩放后的 logits。
    pub fn scaled_logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        let logits = self.logits(features)?;
        scale_logits(logits, self.temperature)
    }

    /// 设置温度；要求有限且 `> 0`。
    pub fn set_temperature(&mut self, temperature: f64) -> Result<(), GscDecisionError> {
        validate_temperature_value(temperature)?;
        self.temperature = temperature;
        Ok(())
    }

    /// 前向：`softmax(scaled_logits / T)` → [`ChoiceResult`]（并列取 options 首项）。
    pub fn forward(&self, features: &[f32]) -> Result<ChoiceResult, GscDecisionError> {
        let logits = self.scaled_logits(features)?;
        choice_result_from_logits(&logits, &self.options)
    }
}

/// 评分头：`Linear(dim, k)`，`score = Σ i·p_i`（REQ-HEAD-LINEAR-1-AC03）。
///
/// `weight` 形状 `[k, dim]`（行主序展平），`bias` 形状 `[k]`，`levels` 为等级列表。
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreHead {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub levels: Vec<String>,
    pub temperature: f64,
}

impl ScoreHead {
    /// 零初始化；`levels` 的顺序绑定到 score 的等级索引。
    pub fn new<I, S>(dim: usize, levels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let levels: Vec<String> = levels.into_iter().map(Into::into).collect();
        let output_dim = levels.len();
        Self {
            weight: vec![0.0_f32; output_dim.saturating_mul(dim)],
            bias: vec![0.0_f32; output_dim],
            levels,
            temperature: 1.0,
        }
    }

    fn dim(&self) -> Result<usize, GscDecisionError> {
        let output_dim = self.levels.len();
        if self.bias.len() != output_dim {
            return Err(internal_error(format!(
                "score head bias len {} != levels len {output_dim}",
                self.bias.len()
            )));
        }
        if output_dim == 0 {
            if !self.weight.is_empty() {
                return Err(internal_error(
                    "score head has no levels but non-empty weight",
                ));
            }
            return Ok(0);
        }
        if !self.weight.len().is_multiple_of(output_dim) {
            return Err(internal_error(format!(
                "score head weight len {} is not divisible by levels len {output_dim}",
                self.weight.len()
            )));
        }
        Ok(self.weight.len() / output_dim)
    }

    /// 原始 logits（长度 `k`，对应 `levels` 顺序）。
    pub fn logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        let output_dim = self.levels.len();
        let dim = self.dim()?;
        if features.len() != dim {
            return Err(request_invalid(format!(
                "features dim {} does not match score head dim {dim}",
                features.len()
            )));
        }
        let mut logits = Vec::with_capacity(output_dim);
        for row in 0..output_dim {
            let offset = row * dim;
            let mut total = 0.0_f32;
            for col in 0..dim {
                total += self.weight[offset + col] * features[col];
            }
            logits.push(total + self.bias[row]);
        }
        Ok(logits)
    }

    /// 温度缩放后的 logits。
    pub fn scaled_logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        let logits = self.logits(features)?;
        scale_logits(logits, self.temperature)
    }

    /// 设置温度；要求有限且 `> 0`。
    pub fn set_temperature(&mut self, temperature: f64) -> Result<(), GscDecisionError> {
        validate_temperature_value(temperature)?;
        self.temperature = temperature;
        Ok(())
    }

    /// 前向：`softmax(scaled_logits)` → [`ScoreResult`]（`score = Σ i·p_i`，`legend = levels`）。
    pub fn forward(&self, features: &[f32]) -> Result<ScoreResult, GscDecisionError> {
        let logits = self.scaled_logits(features)?;
        if logits.len() != self.levels.len() {
            return Err(internal_error(format!(
                "score logits length {} != levels length {}",
                logits.len(),
                self.levels.len()
            )));
        }
        let probabilities = softmax_f64(&logits);
        let mut distribution = IndexMap::with_capacity(self.levels.len());
        for (level, probability) in self.levels.iter().zip(probabilities.iter().copied()) {
            distribution.insert(level.clone(), probability);
        }
        ScoreResult::new(&self.levels, distribution)
            .map_err(|error| schema_error("score result", error))
    }
}

/// 单个问题的头（REQ-HEAD-LINEAR-1 / REQ-HEAD-OPTION-2）。
#[derive(Clone, Debug, PartialEq)]
pub enum Head {
    Noul(NoulHead),
    Choice(ChoiceHead),
    OptionScoringChoiceHead(OptionScoringChoiceHead),
    Score(ScoreHead),
}

impl Head {
    /// 结果判别类型：`"noul"` / `"choice"` / `"score"`。
    pub fn kind(&self) -> &'static str {
        match self {
            Head::Noul(_) => "noul",
            Head::Choice(_) | Head::OptionScoringChoiceHead(_) => "choice",
            Head::Score(_) => "score",
        }
    }

    /// 该头的温度。
    pub fn temperature(&self) -> f64 {
        match self {
            Head::Noul(head) => head.temperature,
            Head::Choice(head) => head.temperature,
            Head::OptionScoringChoiceHead(head) => head.temperature,
            Head::Score(head) => head.temperature,
        }
    }

    /// 设置温度；要求有限且 `> 0`。
    pub fn set_temperature(&mut self, temperature: f64) -> Result<(), GscDecisionError> {
        match self {
            Head::Noul(head) => head.set_temperature(temperature),
            Head::Choice(head) => head.set_temperature(temperature),
            Head::OptionScoringChoiceHead(head) => head.set_temperature(temperature),
            Head::Score(head) => head.set_temperature(temperature),
        }
    }

    /// 原始 logits 向量（noul 长度 1；choice/score 长度 = options/levels 数）。
    pub fn logits(&self, features: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        match self {
            Head::Noul(head) => {
                if features.len() != head.weight.len() {
                    return Err(request_invalid(format!(
                        "features dim {} does not match noul head dim {}",
                        features.len(),
                        head.weight.len()
                    )));
                }
                Ok(vec![head.logits(features)])
            }
            Head::Choice(head) => head.logits(features),
            Head::OptionScoringChoiceHead(head) => head.logits(features),
            Head::Score(head) => head.logits(features),
        }
    }

    /// 单行特征前向 → [`DecisionResult`]。
    pub fn forward(&self, features: &[f32]) -> Result<DecisionResult, GscDecisionError> {
        match self {
            Head::Noul(head) => head.forward(features).map(DecisionResult::Noul),
            Head::Choice(head) => head.forward(features).map(DecisionResult::Choice),
            Head::OptionScoringChoiceHead(head) => {
                head.forward(features).map(DecisionResult::Choice)
            }
            Head::Score(head) => head.forward(features).map(DecisionResult::Score),
        }
    }
}

fn kaiming_bound(fan_in: usize) -> f32 {
    if fan_in == 0 {
        return 0.0;
    }
    (1.0_f64 / (fan_in as f64).sqrt()) as f32
}

fn uniform_in(rng: &mut ChaCha8Rng, bound: f32) -> f32 {
    let unit: f32 = rng.gen();
    (unit * 2.0 - 1.0) * bound
}

fn init_matrix(rng: &mut ChaCha8Rng, weights: &mut [f32], fan_in: usize) {
    let bound = kaiming_bound(fan_in);
    for weight in weights {
        *weight = uniform_in(rng, bound);
    }
}

fn init_bias(rng: &mut ChaCha8Rng, bias: &mut [f32], fan_in: usize) {
    let bound = kaiming_bound(fan_in);
    for value in bias {
        *value = uniform_in(rng, bound);
    }
}

fn require_unique(name: &str, field: &str, values: &[String]) -> Result<(), GscDecisionError> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(values.len());
    for value in values {
        if !seen.insert(value.as_str()) {
            return Err(invalid_question(format!(
                "question {name:?} {field} must be unique; got {values:?}"
            )));
        }
    }
    Ok(())
}

fn python_repr_list(names: &[String]) -> String {
    let rendered: Vec<String> = names
        .iter()
        .map(|name| format!("'{}'", name.replace('\\', "\\\\").replace('\'', "\\'")))
        .collect();
    format!("[{}]", rendered.join(", "))
}

/// 一组问题的头与问题规格（REQ-HEAD-LINEAR-1 / REQ-HEAD-OPTION-2 / REQ-HEAD-CKPT-3）。
///
/// `heads` 与 `questions` 按相同顺序存在：`evaluate` / `logits` 的第 i 行特征对应
/// 第 i 个问题（`IndexMap` 顺序，INV-05）。
#[derive(Clone, Debug)]
pub struct DecisionHeads {
    pub dim: usize,
    pub choice_head: String,
    pub questions: IndexMap<String, QuestionSpec>,
    pub heads: IndexMap<String, Head>,
}

impl DecisionHeads {
    /// 用默认种子 [`DEFAULT_HEAD_SEED`] 构造（等价于 `with_seed(..., DEFAULT_HEAD_SEED)`）。
    pub fn new(
        dim: usize,
        questions: &IndexMap<String, QuestionSpec>,
        choice_head: &str,
        option_embeddings: Option<&IndexMap<String, Vec<Vec<f32>>>>,
    ) -> Result<Self, GscDecisionError> {
        Self::with_seed(
            dim,
            questions,
            choice_head,
            option_embeddings,
            DEFAULT_HEAD_SEED,
        )
    }

    /// 以确定性种子构造未训练头（`ChaCha8Rng::seed_from_u64(seed)`；不与 torch 逐位对拍）。
    ///
    /// `choice_head` 先 `trim().to_lowercase()`，必须属于 [`CHOICE_HEADS`]；未知模式报
    /// `REQUEST_INVALID`。`option_scoring` 要求 `option_embeddings` 覆盖每个 choice 问题。
    pub fn with_seed(
        dim: usize,
        questions: &IndexMap<String, QuestionSpec>,
        choice_head: &str,
        option_embeddings: Option<&IndexMap<String, Vec<Vec<f32>>>>,
        seed: u64,
    ) -> Result<Self, GscDecisionError> {
        if dim == 0 {
            return Err(request_invalid("decision heads dim must be > 0, got 0"));
        }
        let mode = choice_head.trim().to_lowercase();
        if !CHOICE_HEADS.contains(&mode.as_str()) {
            return Err(request_invalid(format!(
                "choice_head must be one of {:?}, got {choice_head:?}",
                CHOICE_HEADS
            )));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut heads = IndexMap::with_capacity(questions.len());
        for (name, spec) in questions {
            let head = match spec {
                QuestionSpec::Noul { .. } => {
                    let bound = kaiming_bound(dim);
                    let mut head = NoulHead::new(dim);
                    for weight in &mut head.weight {
                        *weight = uniform_in(&mut rng, bound);
                    }
                    head.bias = uniform_in(&mut rng, bound);
                    Head::Noul(head)
                }
                QuestionSpec::Choice { options, .. } => {
                    require_unique(name, "options", options)?;
                    if mode == "option_scoring" {
                        let embeddings = option_embeddings
                            .and_then(|map| map.get(name))
                            .ok_or_else(|| {
                                invalid_question(format!(
                                    "choice_head='option_scoring' requires option embeddings \
                                     for question {name:?} (build_option_embeddings)"
                                ))
                            })?;
                        let mut head =
                            OptionScoringChoiceHead::new(dim, options.clone(), embeddings.clone())?;
                        init_matrix(&mut rng, &mut head.state_proj, dim);
                        init_matrix(&mut rng, &mut head.option_proj, dim);
                        Head::OptionScoringChoiceHead(head)
                    } else {
                        let mut head = ChoiceHead::new(dim, options.clone());
                        init_matrix(&mut rng, &mut head.weight, dim);
                        init_bias(&mut rng, &mut head.bias, dim);
                        Head::Choice(head)
                    }
                }
                QuestionSpec::Score { levels, .. } => {
                    require_unique(name, "levels", levels)?;
                    let mut head = ScoreHead::new(dim, levels.clone());
                    init_matrix(&mut rng, &mut head.weight, dim);
                    init_bias(&mut rng, &mut head.bias, dim);
                    Head::Score(head)
                }
            };
            heads.insert(name.clone(), head);
        }
        Ok(Self {
            dim,
            choice_head: mode,
            questions: questions.clone(),
            heads,
        })
    }

    fn validate_feature_matrix(&self, features: &[Vec<f32>]) -> Result<(), GscDecisionError> {
        if self.heads.len() != self.questions.len() {
            return Err(internal_error(format!(
                "decision heads questions len {} != heads len {}",
                self.questions.len(),
                self.heads.len()
            )));
        }
        if features.len() != self.heads.len() {
            return Err(request_invalid(format!(
                "features must be [n_questions, dim]; got {} rows for {} questions",
                features.len(),
                self.heads.len()
            )));
        }
        for (index, row) in features.iter().enumerate() {
            if row.len() != self.dim {
                return Err(request_invalid(format!(
                    "features row {index} has dim {}, expected {}",
                    row.len(),
                    self.dim
                )));
            }
        }
        Ok(())
    }

    /// 批量原始 logits：features `[n_questions, dim]`，第 i 行对应第 i 个问题。
    ///
    /// 返回每问题一个 logits 向量（noul 长度 1；choice/score 长度 `k`），值与
    /// 参考实现 `DecisionHeads.logits` 一致（未除温度）。
    pub fn logits(
        &self,
        features: &[Vec<f32>],
    ) -> Result<IndexMap<String, Vec<f32>>, GscDecisionError> {
        self.validate_feature_matrix(features)?;
        let mut output = IndexMap::with_capacity(self.heads.len());
        for (index, (name, head)) in self.heads.iter().enumerate() {
            output.insert(name.clone(), head.logits(&features[index])?);
        }
        Ok(output)
    }

    /// 批量前向：features `[n_questions, dim]`，第 i 行对应第 i 个问题。
    pub fn evaluate(
        &self,
        features: &[Vec<f32>],
    ) -> Result<IndexMap<String, DecisionResult>, GscDecisionError> {
        self.validate_feature_matrix(features)?;
        let mut output = IndexMap::with_capacity(self.heads.len());
        for (index, (name, head)) in self.heads.iter().enumerate() {
            output.insert(name.clone(), head.forward(&features[index])?);
        }
        Ok(output)
    }

    /// 单问题前向；未知问题名报 `INVALID_QUESTION`。
    pub fn evaluate_single(
        &self,
        name: &str,
        features: &[f32],
    ) -> Result<DecisionResult, GscDecisionError> {
        let head = self
            .heads
            .get(name)
            .ok_or_else(|| invalid_question(format!("unknown question {name:?}")))?;
        if features.len() != self.dim {
            return Err(request_invalid(format!(
                "features dim {} does not match decision heads dim {}",
                features.len(),
                self.dim
            )));
        }
        head.forward(features)
    }

    /// 每问题温度（顺序同 `heads`；默认 1.0）。
    pub fn temperatures(&self) -> IndexMap<String, f64> {
        let mut temperatures = IndexMap::with_capacity(self.heads.len());
        for (name, head) in &self.heads {
            temperatures.insert(name.clone(), head.temperature());
        }
        temperatures
    }

    /// 应用温度表（REQ-HEAD-CKPT-3-AC02）。
    ///
    /// 未知问题名报 `INVALID_QUESTION`，消息为
    /// `temperature for unknown questions: ['a', 'b']`（Python 排序清单）；温度非正/
    /// 非有限报 `REQUEST_INVALID`。校验先于写入，失败时不改变已应用的温度。
    pub fn set_temperatures(
        &mut self,
        values: &IndexMap<String, f64>,
    ) -> Result<(), GscDecisionError> {
        let mut unknown: Vec<String> = values
            .keys()
            .filter(|name| !self.heads.contains_key(*name))
            .cloned()
            .collect();
        if !unknown.is_empty() {
            unknown.sort();
            return Err(invalid_question(format!(
                "temperature for unknown questions: {}",
                python_repr_list(&unknown)
            )));
        }
        for value in values.values() {
            validate_temperature_value(*value)?;
        }
        for (name, value) in values {
            if let Some(head) = self.heads.get_mut(name) {
                head.set_temperature(*value)?;
            }
        }
        Ok(())
    }

    /// 保存 checkpoint（safetensors；`__metadata__` 保存
    /// `{schema_version, dim, choice_head, questions, temperature}`，张量为 f32）。
    ///
    /// 张量键名按 SPEC 契约 `heads.{name}.linear.weight` / `heads.{name}.linear.bias`
    /// 或 `heads.{name}.state_proj.weight` / `heads.{name}.option_proj.weight`。
    /// `path` 由调用方给出（应使用 `.safetensors` 扩展名），返回写出的路径。
    pub fn save_checkpoint(&self, path: &Path) -> Result<PathBuf, GscDecisionError> {
        let metadata = self.safetensors_metadata()?;
        let tensors = self.collect_state_dict()?;
        write_safetensors_checkpoint(path, metadata, &tensors)?;
        Ok(path.to_path_buf())
    }

    /// 读取 checkpoint（safetensors 或 PyTorch `.pt`），按文件头与扩展名分派。
    ///
    /// 校验：`schema_version` 经 `migrate_checkpoint`（缺省视为 `"1"`，不兼容 major
    /// 报错）；`choice_head` 缺省 `"linear"`；张量形状必须与 `dim`/问题规格严格匹配
    /// （等价于校验 payload.dim == 由 weights 推断的 dim）；`temperature` 缺省空，
    /// 未知问题名报错。`option_scoring` 的 `option_embeddings` 不入文件，必须由调用方
    /// 传入（缺失报错）。
    ///
    /// 键名兼容：读取同时接受 SPEC 形状 `heads.{name}.*` 与参考实现 `state_dict()`
    /// 实际产出的 `{name}.*`（见测试/回报中的契约-参考冲突说明）。
    pub fn load_checkpoint(
        path: &Path,
        option_embeddings: Option<&IndexMap<String, Vec<Vec<f32>>>>,
    ) -> Result<Self, GscDecisionError> {
        let payload = read_checkpoint_payload(path)?;
        Self::from_payload(payload, option_embeddings)
    }

    fn from_payload(
        payload: CheckpointPayload,
        option_embeddings: Option<&IndexMap<String, Vec<Vec<f32>>>>,
    ) -> Result<Self, GscDecisionError> {
        let header = payload.header;
        let mode = header.choice_head.as_str();
        let mut heads = Self::new(header.dim, &header.questions, mode, option_embeddings)?;
        heads.load_state_dict(&payload.tensors)?;
        if let Some(temperatures) = &header.temperature {
            if !temperatures.is_empty() {
                heads.set_temperatures(temperatures)?;
            }
        }
        Ok(heads)
    }

    fn safetensors_metadata(&self) -> Result<HashMap<String, String>, GscDecisionError> {
        let mut questions = Map::new();
        for (name, spec) in &self.questions {
            questions.insert(name.clone(), spec_to_dict(spec));
        }
        let questions_json = serde_json::to_string(&Value::Object(questions))
            .map_err(|error| internal_error(format!("serialize checkpoint questions: {error}")))?;
        let temperature_json = serde_json::to_string(&self.temperatures()).map_err(|error| {
            internal_error(format!("serialize checkpoint temperature: {error}"))
        })?;
        let mut metadata = HashMap::new();
        metadata.insert("schema_version".to_string(), CHECKPOINT_VERSION.to_string());
        metadata.insert("dim".to_string(), self.dim.to_string());
        metadata.insert("choice_head".to_string(), self.choice_head.clone());
        metadata.insert("questions".to_string(), questions_json);
        metadata.insert("temperature".to_string(), temperature_json);
        Ok(metadata)
    }

    fn collect_state_dict(&self) -> Result<Vec<(String, Vec<f32>, Vec<usize>)>, GscDecisionError> {
        let dim = self.dim;
        let mut tensors = Vec::with_capacity(self.heads.len() * 2);
        for (name, head) in &self.heads {
            match head {
                Head::Noul(inner) => {
                    if inner.weight.len() != dim {
                        return Err(internal_error(format!(
                            "noul head {name:?} weight len {} != dim {dim}",
                            inner.weight.len()
                        )));
                    }
                    tensors.push((
                        format!("heads.{name}.linear.weight"),
                        inner.weight.clone(),
                        vec![1, dim],
                    ));
                    tensors.push((
                        format!("heads.{name}.linear.bias"),
                        vec![inner.bias],
                        vec![1],
                    ));
                }
                Head::Choice(inner) => {
                    let output_dim = inner.options.len();
                    let expected_weight = output_dim.checked_mul(dim).ok_or_else(|| {
                        internal_error(format!("choice head {name:?} weight length overflows"))
                    })?;
                    if inner.weight.len() != expected_weight || inner.bias.len() != output_dim {
                        return Err(internal_error(format!(
                            "choice head {name:?} shape mismatch: weight {}, bias {}, options {}",
                            inner.weight.len(),
                            inner.bias.len(),
                            output_dim
                        )));
                    }
                    tensors.push((
                        format!("heads.{name}.linear.weight"),
                        inner.weight.clone(),
                        vec![output_dim, dim],
                    ));
                    tensors.push((
                        format!("heads.{name}.linear.bias"),
                        inner.bias.clone(),
                        vec![output_dim],
                    ));
                }
                Head::OptionScoringChoiceHead(inner) => {
                    let matrix_len = dim.checked_mul(dim).ok_or_else(|| {
                        internal_error(format!("option scoring head {name:?} dim overflows"))
                    })?;
                    if inner.state_proj.len() != matrix_len
                        || inner.option_proj.len() != matrix_len
                        || inner.option_embeddings.len() != inner.options.len()
                        || inner.option_embeddings.iter().any(|row| row.len() != dim)
                    {
                        return Err(internal_error(format!(
                            "option scoring head {name:?} shape mismatch with dim {dim}"
                        )));
                    }
                    tensors.push((
                        format!("heads.{name}.state_proj.weight"),
                        inner.state_proj.clone(),
                        vec![dim, dim],
                    ));
                    tensors.push((
                        format!("heads.{name}.option_proj.weight"),
                        inner.option_proj.clone(),
                        vec![dim, dim],
                    ));
                }
                Head::Score(inner) => {
                    let output_dim = inner.levels.len();
                    let expected_weight = output_dim.checked_mul(dim).ok_or_else(|| {
                        internal_error(format!("score head {name:?} weight length overflows"))
                    })?;
                    if inner.weight.len() != expected_weight || inner.bias.len() != output_dim {
                        return Err(internal_error(format!(
                            "score head {name:?} shape mismatch: weight {}, bias {}, levels {}",
                            inner.weight.len(),
                            inner.bias.len(),
                            output_dim
                        )));
                    }
                    tensors.push((
                        format!("heads.{name}.linear.weight"),
                        inner.weight.clone(),
                        vec![output_dim, dim],
                    ));
                    tensors.push((
                        format!("heads.{name}.linear.bias"),
                        inner.bias.clone(),
                        vec![output_dim],
                    ));
                }
            }
        }
        Ok(tensors)
    }

    fn load_state_dict(
        &mut self,
        tensors: &HashMap<String, RawTensor>,
    ) -> Result<(), GscDecisionError> {
        let dim = self.dim;
        for (name, head) in self.heads.iter_mut() {
            match head {
                Head::Noul(inner) => {
                    let weight = require_tensor(tensors, name, "linear.weight")?;
                    expect_tensor_shape(name, "linear.weight", weight, &[1, dim])?;
                    let bias = require_tensor(tensors, name, "linear.bias")?;
                    expect_tensor_shape(name, "linear.bias", bias, &[1])?;
                    inner.weight = weight.values.clone();
                    inner.bias = bias.values[0];
                }
                Head::Choice(inner) => {
                    let output_dim = inner.options.len();
                    let weight = require_tensor(tensors, name, "linear.weight")?;
                    expect_tensor_shape(name, "linear.weight", weight, &[output_dim, dim])?;
                    let bias = require_tensor(tensors, name, "linear.bias")?;
                    expect_tensor_shape(name, "linear.bias", bias, &[output_dim])?;
                    inner.weight = weight.values.clone();
                    inner.bias = bias.values.clone();
                }
                Head::OptionScoringChoiceHead(inner) => {
                    let state = require_tensor(tensors, name, "state_proj.weight")?;
                    expect_tensor_shape(name, "state_proj.weight", state, &[dim, dim])?;
                    let option = require_tensor(tensors, name, "option_proj.weight")?;
                    expect_tensor_shape(name, "option_proj.weight", option, &[dim, dim])?;
                    inner.state_proj = state.values.clone();
                    inner.option_proj = option.values.clone();
                    inner.derive_dim()?;
                }
                Head::Score(inner) => {
                    let output_dim = inner.levels.len();
                    let weight = require_tensor(tensors, name, "linear.weight")?;
                    expect_tensor_shape(name, "linear.weight", weight, &[output_dim, dim])?;
                    let bias = require_tensor(tensors, name, "linear.bias")?;
                    expect_tensor_shape(name, "linear.bias", bias, &[output_dim])?;
                    inner.weight = weight.values.clone();
                    inner.bias = bias.values.clone();
                }
            }
        }
        Ok(())
    }
}

/// 选项打分头的选项嵌入表：`{name: [k, dim]}`（REQ-HEAD-OPTION-2-AC02）。
///
/// 对每个 choice 问题的每个 option 调用 [`build_option_prompt`]（不含 state），
/// 再整体交给 `encode`（通常为 `StateEncoder::encode`）。非 choice 问题不产生条目。
pub fn build_option_embeddings(
    questions: &IndexMap<String, QuestionSpec>,
    encode: &dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>,
) -> Result<IndexMap<String, Vec<Vec<f32>>>, GscDecisionError> {
    let mut embeddings = IndexMap::new();
    for (name, spec) in questions {
        let QuestionSpec::Choice { options, .. } = spec else {
            continue;
        };
        let mut prompts = Vec::with_capacity(options.len());
        for option in options {
            prompts.push(build_option_prompt(spec, option.as_str())?);
        }
        let rows = encode(&prompts)?;
        if rows.len() != options.len() {
            return Err(internal_error(format!(
                "encoder returned {} rows for {} option prompts of question {name:?}",
                rows.len(),
                options.len()
            )));
        }
        let width = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|row| row.len() != width) {
            return Err(internal_error(format!(
                "encoder returned inconsistent option embedding dims for question {name:?}"
            )));
        }
        embeddings.insert(name.clone(), rows);
    }
    Ok(embeddings)
}

// ---------------------------------------------------------------------------
// Checkpoint 读写（REQ-HEAD-CKPT-3）
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct CheckpointHeader {
    dim: usize,
    choice_head: String,
    questions: IndexMap<String, QuestionSpec>,
    temperature: Option<IndexMap<String, f64>>,
}

struct RawTensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

struct CheckpointPayload {
    header: CheckpointHeader,
    tensors: HashMap<String, RawTensor>,
}

fn validate_schema_version(actual: Option<&str>) -> Result<(), GscDecisionError> {
    let mut payload = Map::new();
    if let Some(version) = actual {
        payload.insert(
            "schema_version".to_string(),
            Value::String(version.to_string()),
        );
    }
    migrate_checkpoint(&payload)
        .map(|_| ())
        .map_err(|error| request_invalid(format!("checkpoint schema_version: {error}")))
}

fn question_specs_from_value(
    value: &Value,
) -> Result<IndexMap<String, QuestionSpec>, GscDecisionError> {
    let object = value
        .as_object()
        .ok_or_else(|| request_invalid("checkpoint 'questions' must be a JSON object"))?;
    let mut questions = IndexMap::with_capacity(object.len());
    for (name, spec_value) in object {
        questions.insert(name.clone(), spec_from_dict(spec_value)?);
    }
    Ok(questions)
}

fn parse_temperature_map(value: &Value) -> Result<IndexMap<String, f64>, GscDecisionError> {
    let object = value
        .as_object()
        .ok_or_else(|| request_invalid("checkpoint 'temperature' must be a JSON object"))?;
    let mut temperatures = IndexMap::with_capacity(object.len());
    for (name, item) in object {
        let number = item.as_f64().ok_or_else(|| {
            request_invalid(format!(
                "checkpoint temperature for question {name:?} must be a number"
            ))
        })?;
        temperatures.insert(name.clone(), number);
    }
    Ok(temperatures)
}

fn header_from_safetensors_metadata(
    metadata: &HashMap<String, String>,
) -> Result<CheckpointHeader, GscDecisionError> {
    let schema_version = metadata.get("schema_version").map(String::as_str);
    validate_schema_version(schema_version)?;
    let dim_text = metadata
        .get("dim")
        .ok_or_else(|| request_invalid("safetensors metadata is missing 'dim'"))?;
    let dim: usize = dim_text.trim().parse().map_err(|_| {
        request_invalid(format!(
            "safetensors metadata 'dim' is not an integer: {dim_text:?}"
        ))
    })?;
    let choice_head = metadata
        .get("choice_head")
        .cloned()
        .unwrap_or_else(|| "linear".to_string());
    let questions_text = metadata
        .get("questions")
        .ok_or_else(|| request_invalid("safetensors metadata is missing 'questions'"))?;
    let questions_value: Value = serde_json::from_str(questions_text).map_err(|error| {
        request_invalid(format!(
            "safetensors metadata 'questions' is not valid JSON: {error}"
        ))
    })?;
    let questions = question_specs_from_value(&questions_value)?;
    let temperature = match metadata.get("temperature") {
        None => None,
        Some(text) => {
            let value: Value = serde_json::from_str(text).map_err(|error| {
                request_invalid(format!(
                    "safetensors metadata 'temperature' is not valid JSON: {error}"
                ))
            })?;
            if value.is_null() {
                None
            } else {
                Some(parse_temperature_map(&value)?)
            }
        }
    };
    Ok(CheckpointHeader {
        dim,
        choice_head,
        questions,
        temperature,
    })
}

/// `PickleValue` → JSON 值；`None` 映射为 `Null`（参考实现的 `criteria: None`）。
///
/// 字典按键排序，保证 `pytorch-reader` 的 `HashMap` 不引入非确定性顺序。
fn pickle_to_json(value: PickleValue, field: &str) -> Result<Value, GscDecisionError> {
    Ok(match value {
        PickleValue::None => Value::Null,
        PickleValue::Bool(flag) => Value::Bool(flag),
        PickleValue::Int(number) => Value::Number(number.into()),
        PickleValue::Float(number) => {
            let finite = serde_json::Number::from_f64(number).ok_or_else(|| {
                request_invalid(format!(
                    "checkpoint header field {field:?} contains a non-finite float"
                ))
            })?;
            Value::Number(finite)
        }
        PickleValue::String(text) => Value::String(text),
        PickleValue::List(items) => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                values.push(pickle_to_json(item, field)?);
            }
            Value::Array(values)
        }
        PickleValue::Dict(entries) => {
            let mut sorted: Vec<(String, PickleValue)> = entries.into_iter().collect();
            sorted.sort_by(|left, right| left.0.cmp(&right.0));
            let mut map = Map::new();
            for (key, item) in sorted {
                map.insert(key, pickle_to_json(item, field)?);
            }
            Value::Object(map)
        }
        PickleValue::Bytes(bytes) => Value::Array(
            bytes
                .into_iter()
                .map(|byte| Value::Number(u64::from(byte).into()))
                .collect(),
        ),
        PickleValue::Unsupported(type_name) => {
            return Err(request_invalid(format!(
                "checkpoint header field {field:?} contains unsupported Python value {type_name}"
            )));
        }
    })
}

/// 解析 `.pt` payload 的 header（参考实现 `torch.save` 的字典根）。
///
/// 使用 `read_pickle_data` 而非 `load_config`：`pytorch-reader` 的 `load_config` 用
/// `NestedValue::Default(None)` 表示 Python `None`，反序列化到任意 `serde_json::Value`
/// 会报 "cannot deserialize an untyped value"，而参考实现 `spec_to_dict` 在无 criteria
/// 时显式写入 `None`。直接转换 `PickleValue` 保留 `None → null` 语义。
fn header_from_pickle(value: PickleValue) -> Result<CheckpointHeader, GscDecisionError> {
    let PickleValue::Dict(mut root) = value else {
        return Err(request_invalid(
            "PyTorch checkpoint root must be a dictionary",
        ));
    };
    let schema_version_value = match root.remove("schema_version") {
        None => Value::Null,
        Some(pickle) => pickle_to_json(pickle, "schema_version")?,
    };
    let schema_version = match schema_version_value {
        Value::Null => None,
        Value::String(text) => Some(text),
        other => Some(other.to_string()),
    };
    validate_schema_version(schema_version.as_deref())?;
    let dim_value = root
        .remove("dim")
        .ok_or_else(|| request_invalid("PyTorch checkpoint payload is missing 'dim'"))?;
    let dim_json = pickle_to_json(dim_value, "dim")?;
    let dim = dim_json
        .as_u64()
        .ok_or_else(|| request_invalid("PyTorch checkpoint 'dim' must be a non-negative integer"))?
        as usize;
    let choice_head = match root.remove("choice_head") {
        None | Some(PickleValue::None) => "linear".to_string(),
        Some(PickleValue::String(text)) => text,
        Some(other) => {
            return Err(request_invalid(format!(
                "PyTorch checkpoint 'choice_head' must be a string, got {other:?}"
            )));
        }
    };
    let questions_value = root
        .remove("questions")
        .ok_or_else(|| request_invalid("PyTorch checkpoint payload is missing 'questions'"))?;
    let questions_json = pickle_to_json(questions_value, "questions")?;
    let questions = question_specs_from_value(&questions_json)?;
    let temperature = match root.remove("temperature") {
        None | Some(PickleValue::None) => None,
        Some(other) => {
            let value = pickle_to_json(other, "temperature")?;
            if value.is_null() {
                None
            } else {
                Some(parse_temperature_map(&value)?)
            }
        }
    };
    Ok(CheckpointHeader {
        dim,
        choice_head,
        questions,
        temperature,
    })
}

enum FloatFormat {
    F32,
    F64,
    F16,
    BF16,
}

fn decode_float_bytes(
    bytes: &[u8],
    format: FloatFormat,
    little_endian: bool,
) -> Result<Vec<f32>, GscDecisionError> {
    let (width, name) = match format {
        FloatFormat::F32 => (4, "F32"),
        FloatFormat::F64 => (8, "F64"),
        FloatFormat::F16 => (2, "F16"),
        FloatFormat::BF16 => (2, "BF16"),
    };
    if !bytes.len().is_multiple_of(width) {
        return Err(request_invalid(format!(
            "tensor byte length {} is not divisible by {width} for dtype {name}",
            bytes.len()
        )));
    }
    let mut values = Vec::with_capacity(bytes.len() / width);
    for chunk in bytes.chunks_exact(width) {
        match format {
            FloatFormat::F32 => {
                let array = [chunk[0], chunk[1], chunk[2], chunk[3]];
                values.push(if little_endian {
                    f32::from_le_bytes(array)
                } else {
                    f32::from_ne_bytes(array)
                });
            }
            FloatFormat::F64 => {
                let array = [
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ];
                let value = if little_endian {
                    f64::from_le_bytes(array)
                } else {
                    f64::from_ne_bytes(array)
                };
                values.push(value as f32);
            }
            FloatFormat::F16 => {
                let array = [chunk[0], chunk[1]];
                let bits = if little_endian {
                    u16::from_le_bytes(array)
                } else {
                    u16::from_ne_bytes(array)
                };
                values.push(half::f16::from_bits(bits).to_f32());
            }
            FloatFormat::BF16 => {
                let array = [chunk[0], chunk[1]];
                let bits = if little_endian {
                    u16::from_le_bytes(array)
                } else {
                    u16::from_ne_bytes(array)
                };
                values.push(half::bf16::from_bits(bits).to_f32());
            }
        }
    }
    Ok(values)
}

fn validate_tensor_numel(name: &str, shape: &[usize], len: usize) -> Result<(), GscDecisionError> {
    let expected = shape
        .iter()
        .copied()
        .try_fold(1usize, |acc, dim| acc.checked_mul(dim))
        .ok_or_else(|| request_invalid(format!("checkpoint tensor {name:?} shape overflows")))?;
    if expected != len {
        return Err(request_invalid(format!(
            "checkpoint tensor {name:?} declares {expected} values in shape {shape:?}, got {len}"
        )));
    }
    Ok(())
}

fn safetensors_view_to_f32(view: &TensorView<'_>) -> Result<Vec<f32>, GscDecisionError> {
    let format = match view.dtype() {
        Dtype::F32 => FloatFormat::F32,
        Dtype::F64 => FloatFormat::F64,
        Dtype::F16 => FloatFormat::F16,
        Dtype::BF16 => FloatFormat::BF16,
        other => {
            return Err(request_invalid(format!(
                "unsupported safetensors dtype {other:?}"
            )));
        }
    };
    decode_float_bytes(view.data(), format, true)
}

fn pytorch_tensor_to_f32(tensor: &PyTorchTensor) -> Result<Vec<f32>, GscDecisionError> {
    let format = match tensor.dtype() {
        PyTorchDType::F32 => FloatFormat::F32,
        PyTorchDType::F64 => FloatFormat::F64,
        PyTorchDType::F16 => FloatFormat::F16,
        PyTorchDType::BF16 => FloatFormat::BF16,
        other => {
            return Err(request_invalid(format!(
                "unsupported PyTorch tensor dtype {other:?} for {:?}",
                tensor.name
            )));
        }
    };
    let bytes = tensor.read().map_err(|error| {
        request_invalid(format!("read PyTorch tensor {:?}: {error}", tensor.name))
    })?;
    decode_float_bytes(&bytes, format, false)
}

fn parse_safetensors_payload(bytes: &[u8]) -> Result<CheckpointPayload, GscDecisionError> {
    let (_, header_metadata) = SafeTensors::read_metadata(bytes)
        .map_err(|error| request_invalid(format!("invalid safetensors checkpoint: {error}")))?;
    let metadata = header_metadata
        .metadata()
        .clone()
        .ok_or_else(|| request_invalid("safetensors checkpoint is missing __metadata__ header"))?;
    let safe_tensors = SafeTensors::deserialize(bytes)
        .map_err(|error| request_invalid(format!("invalid safetensors checkpoint: {error}")))?;
    let header = header_from_safetensors_metadata(&metadata)?;
    let mut tensors = HashMap::with_capacity(safe_tensors.len());
    for name in safe_tensors.names() {
        let view = safe_tensors
            .tensor(name)
            .map_err(|error| request_invalid(format!("safetensors tensor {name:?}: {error}")))?;
        let shape = view.shape().to_vec();
        let values = safetensors_view_to_f32(&view)?;
        validate_tensor_numel(name, &shape, values.len())?;
        tensors.insert(name.to_string(), RawTensor { shape, values });
    }
    Ok(CheckpointPayload { header, tensors })
}

fn parse_pt_payload(path: &Path) -> Result<CheckpointPayload, GscDecisionError> {
    let pickle = PytorchReader::read_pickle_data(path, None).map_err(|error| {
        request_invalid(format!(
            "read PyTorch checkpoint {}: {error}",
            path.display()
        ))
    })?;
    let header = header_from_pickle(pickle)?;
    let reader = PytorchReader::with_top_level_key(path, "state_dict").map_err(|error| {
        request_invalid(format!(
            "read PyTorch state_dict in {}: {error}",
            path.display()
        ))
    })?;
    let mut tensors = HashMap::with_capacity(reader.len());
    for (name, tensor) in reader.tensors() {
        let shape = tensor.shape().to_vec();
        let values = pytorch_tensor_to_f32(tensor)?;
        validate_tensor_numel(name, &shape, values.len())?;
        tensors.insert(name.clone(), RawTensor { shape, values });
    }
    Ok(CheckpointPayload { header, tensors })
}

fn looks_like_safetensors(bytes: &[u8]) -> bool {
    if bytes.len() < 9 || bytes[8] != b'{' {
        return false;
    }
    let mut length_bytes = [0_u8; 8];
    length_bytes.copy_from_slice(&bytes[..8]);
    let header_len = u64::from_le_bytes(length_bytes);
    header_len > 0 && header_len <= (bytes.len() - 8) as u64
}

fn read_checkpoint_payload(path: &Path) -> Result<CheckpointPayload, GscDecisionError> {
    let bytes = fs::read(path)
        .map_err(|error| request_invalid(format!("read checkpoint {}: {error}", path.display())))?;
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase());
    if bytes.starts_with(b"PK") {
        return parse_pt_payload(path);
    }
    if looks_like_safetensors(&bytes) {
        return parse_safetensors_payload(&bytes);
    }
    match extension.as_deref() {
        // Legacy PyTorch pickle stream（非 ZIP）：仍交给 pytorch-reader。
        Some("pt") | Some("pth") => parse_pt_payload(path),
        Some("safetensors") => parse_safetensors_payload(&bytes),
        _ => Err(request_invalid(format!(
            "unrecognized checkpoint format: {}",
            path.display()
        ))),
    }
}

fn write_safetensors_checkpoint(
    path: &Path,
    metadata: HashMap<String, String>,
    tensors: &[(String, Vec<f32>, Vec<usize>)],
) -> Result<(), GscDecisionError> {
    struct OwnedTensor {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }
    let mut owned = Vec::with_capacity(tensors.len());
    for (name, values, shape) in tensors {
        let expected_len: usize = shape.iter().copied().product();
        if values.len() != expected_len {
            return Err(internal_error(format!(
                "checkpoint tensor {name} has {} values, expected {expected_len}",
                values.len()
            )));
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        owned.push(OwnedTensor {
            name: name.clone(),
            shape: shape.clone(),
            bytes,
        });
    }
    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for tensor in &owned {
        let view =
            TensorView::new(Dtype::F32, tensor.shape.clone(), &tensor.bytes).map_err(|error| {
                internal_error(format!("safetensors tensor {}: {error}", tensor.name))
            })?;
        views.push((tensor.name.clone(), view));
    }
    let serialized = safetensors::serialize(views, Some(metadata))
        .map_err(|error| internal_error(format!("serialize safetensors checkpoint: {error}")))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                internal_error(format!(
                    "create checkpoint dir {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    fs::write(path, &serialized)
        .map_err(|error| internal_error(format!("write checkpoint {}: {error}", path.display())))?;
    Ok(())
}

fn require_tensor<'a>(
    tensors: &'a HashMap<String, RawTensor>,
    name: &str,
    suffix: &str,
) -> Result<&'a RawTensor, GscDecisionError> {
    // 参考实现 `state_dict()` 实际键名为 `{name}.<suffix>`（`self.heads` 是普通 dict，
    // 不参与 module 命名）；SPEC 写作 `heads.{name}.<suffix>`。读取两者以兼容。
    let direct = format!("{name}.{suffix}");
    if let Some(tensor) = tensors.get(&direct) {
        return Ok(tensor);
    }
    let prefixed = format!("heads.{name}.{suffix}");
    tensors.get(&prefixed).ok_or_else(|| {
        request_invalid(format!(
            "checkpoint is missing tensor {direct:?} (or {prefixed:?})"
        ))
    })
}

fn expect_tensor_shape(
    name: &str,
    suffix: &str,
    tensor: &RawTensor,
    expected: &[usize],
) -> Result<(), GscDecisionError> {
    if tensor.shape != expected {
        return Err(request_invalid(format!(
            "checkpoint tensor {name}.{suffix} has shape {:?}, expected {expected:?}",
            tensor.shape
        )));
    }
    let expected_len: usize = expected.iter().copied().product();
    if tensor.values.len() != expected_len {
        return Err(request_invalid(format!(
            "checkpoint tensor {name}.{suffix} has {} values, expected {expected_len}",
            tensor.values.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::encoder::{HashStateEncoder, StateEncoder};

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    fn softmax_reference(logits: &[f64]) -> Vec<f64> {
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponents: Vec<f64> = logits.iter().map(|value| (value - max).exp()).collect();
        let total: f64 = exponents.iter().sum();
        exponents.into_iter().map(|value| value / total).collect()
    }

    fn identity_matrix(dim: usize) -> Vec<f32> {
        let mut matrix = vec![0.0_f32; dim * dim];
        for index in 0..dim {
            matrix[index * dim + index] = 1.0;
        }
        matrix
    }

    fn mixed_questions() -> IndexMap<String, QuestionSpec> {
        let mut questions = IndexMap::new();
        questions.insert(
            "u".to_string(),
            QuestionSpec::Noul {
                instructions: "urgent?".to_string(),
                criteria: Some(["yes".to_string(), "no".to_string()]),
            },
        );
        questions.insert(
            "c".to_string(),
            QuestionSpec::Choice {
                instructions: "who?".to_string(),
                options: vec!["billing".to_string(), "sales".to_string()],
                criteria: None,
            },
        );
        questions.insert(
            "s".to_string(),
            QuestionSpec::Score {
                instructions: "how bad?".to_string(),
                levels: vec!["low".to_string(), "mid".to_string(), "high".to_string()],
                criteria: None,
            },
        );
        questions
    }

    fn configure_noul_and_score(heads: &mut DecisionHeads) {
        match heads.heads.get_mut("u").expect("u head") {
            Head::Noul(head) => {
                head.weight = vec![1.0, -1.0];
                head.bias = 0.25;
            }
            other => panic!("unexpected head for u: {other:?}"),
        }
        match heads.heads.get_mut("s").expect("s head") {
            Head::Score(head) => {
                head.weight = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
                head.bias = vec![0.0, 0.0, 0.0];
            }
            other => panic!("unexpected head for s: {other:?}"),
        }
    }

    fn configure_linear_choice(heads: &mut DecisionHeads) {
        match heads.heads.get_mut("c").expect("c head") {
            Head::Choice(head) => {
                head.weight = vec![1.0, 0.0, 0.0, 1.0];
                head.bias = vec![0.0, 0.5];
            }
            other => panic!("unexpected head for c: {other:?}"),
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let index = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("gsc-heads-{}-{index}-{label}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn rewrite_safetensors_metadata(path: &Path, updates: &[(&str, &str)]) {
        let bytes = fs::read(path).expect("read checkpoint");
        let (_, parsed) = SafeTensors::read_metadata(&bytes).expect("parse header");
        let mut metadata = parsed.metadata().clone().expect("metadata");
        let safe_tensors = SafeTensors::deserialize(&bytes).expect("parse safetensors");
        for (key, value) in updates {
            metadata.insert((*key).to_string(), (*value).to_string());
        }
        let views: Vec<(String, TensorView<'_>)> = safe_tensors
            .names()
            .iter()
            .map(|name| {
                (
                    (*name).to_string(),
                    safe_tensors.tensor(name).expect("tensor"),
                )
            })
            .collect();
        let rewritten =
            safetensors::serialize(views, Some(metadata)).expect("reserialize safetensors");
        fs::write(path, rewritten).expect("write checkpoint");
    }

    #[test]
    fn noul_head_forward_and_confidence() {
        let mut head = NoulHead::new(2);
        head.weight = vec![4.0, -4.0];
        head.bias = 0.0;
        let high = head.forward(&[1.0, -1.0]).expect("high decision");
        assert_eq!(high.r#type, "noul");
        assert_close(high.noul, 1.0 / (1.0 + (-8.0_f64).exp()), 1e-6);
        assert!(high.noul > 0.5);
        assert_close(high.confidence, 2.0 * (high.noul - 0.5).abs(), 1e-6);

        let low = head.forward(&[-1.0, 1.0]).expect("low decision");
        assert_close(low.noul, 1.0 / (1.0 + 8.0_f64.exp()), 1e-6);
        assert!(low.noul < 0.5);
        assert!(low.noul > 0.0);
    }

    #[test]
    fn noul_head_temperature_scaling() {
        let mut head = NoulHead::new(2);
        head.weight = vec![4.0, -4.0];
        head.bias = 0.0;
        head.set_temperature(2.0).expect("set temperature");
        assert_close(f64::from(head.scaled_logits(&[1.0, -1.0])), 4.0, 1e-6);
        let result = head.forward(&[1.0, -1.0]).expect("decision");
        assert_close(result.noul, 1.0 / (1.0 + (-4.0_f64).exp()), 1e-6);
    }

    #[test]
    fn head_temperature_rejects_invalid_values() {
        let mut noul = NoulHead::new(1);
        let mut choice = ChoiceHead::new(1, vec!["a", "b"]);
        let mut score = ScoreHead::new(1, vec!["low", "high"]);
        let mut option =
            OptionScoringChoiceHead::new(1, vec!["a", "b"], vec![vec![1.0], vec![0.0]])
                .expect("option head");
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(noul.set_temperature(value).is_err());
            assert!(choice.set_temperature(value).is_err());
            assert!(score.set_temperature(value).is_err());
            assert!(option.set_temperature(value).is_err());
        }
        assert!(noul.set_temperature(0.5).is_ok());
        assert_close(noul.temperature, 0.5, 0.0);
    }

    #[test]
    fn choice_head_softmax_argmax_and_confidence() {
        let mut head = ChoiceHead::new(2, vec!["a", "b", "c"]);
        head.weight = vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5];
        head.bias = vec![0.0; 3];
        let result = head.forward(&[2.0, 1.0]).expect("choice");
        assert_eq!(result.r#type, "choice");
        assert_eq!(result.choice, "a");
        let expected = softmax_reference(&[2.0, 1.0, 1.5]);
        for (option, value) in ["a", "b", "c"].iter().zip(expected.iter()) {
            assert_close(result.probabilities[*option], *value, 1e-6);
        }
        let total: f64 = result.probabilities.values().sum();
        assert_close(total, 1.0, 1e-6);
        assert_close(result.confidence, expected[0], 1e-6);
        assert_eq!(
            result.probabilities.keys().cloned().collect::<Vec<_>>(),
            vec!["a", "b", "c"]
        );
    }

    #[test]
    fn choice_head_ties_pick_first_option() {
        let mut head = ChoiceHead::new(1, vec!["first", "second", "third"]);
        head.weight = vec![1.0, 1.0, 1.0];
        head.bias = vec![0.0; 3];
        let result = head.forward(&[1.0]).expect("choice");
        assert_eq!(result.choice, "first");
        for value in result.probabilities.values() {
            assert_close(*value, 1.0 / 3.0, 1e-6);
        }
    }

    #[test]
    fn choice_head_temperature_widens_distribution() {
        let mut head = ChoiceHead::new(2, vec!["a", "b"]);
        head.weight = vec![2.0, 0.0, 0.0, 1.0];
        head.bias = vec![0.0, 0.0];
        let base = head.forward(&[1.0, 0.0]).expect("base choice");
        head.set_temperature(4.0).expect("set temperature");
        let cooled = head.forward(&[1.0, 0.0]).expect("cooled choice");
        assert_eq!(base.choice, "a");
        assert_eq!(cooled.choice, "a");
        assert!(cooled.probabilities["a"] < base.probabilities["a"]);
        assert!(cooled.probabilities["a"] > 0.5);
        let expected = softmax_reference(&[0.5, 0.0]);
        assert_close(cooled.probabilities["a"], expected[0], 1e-6);
    }

    #[test]
    fn score_head_weighted_mean_and_uniform_mid_point() {
        let mut head = ScoreHead::new(1, vec!["low", "mid", "high"]);
        head.weight = vec![2.0, 3.0, 4.0];
        head.bias = vec![0.0; 3];
        let result = head.forward(&[1.0]).expect("score");
        assert_eq!(result.r#type, "score");
        assert_eq!(result.legend, vec!["low", "mid", "high"]);
        let expected_probs = softmax_reference(&[2.0, 3.0, 4.0]);
        let expected_score =
            0.0 * expected_probs[0] + 1.0 * expected_probs[1] + 2.0 * expected_probs[2];
        assert_close(result.score, expected_score, 1e-6);
        assert_close(
            result.confidence,
            expected_probs.iter().copied().fold(f64::MIN, f64::max),
            1e-6,
        );

        let mut uniform = ScoreHead::new(1, vec!["low", "high"]);
        uniform.weight = vec![0.0, 0.0];
        uniform.bias = vec![0.0, 0.0];
        let mid = uniform.forward(&[0.0]).expect("uniform score");
        assert_close(mid.score, 0.5, 1e-6);
        assert_close(mid.confidence, 0.5, 1e-6);
    }

    #[test]
    fn option_scoring_logits_formula_and_state_dependence() {
        let dim = 3;
        let mut head = OptionScoringChoiceHead::new(
            dim,
            vec!["a", "b", "c"],
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
        )
        .expect("option head");
        head.state_proj = identity_matrix(dim);
        head.option_proj = identity_matrix(dim);

        let scale = 3.0_f64.powf(-0.5) as f32;
        let logits = head.logits(&[9.0, 0.0, 0.0]).expect("logits");
        assert_close(f64::from(logits[0]), f64::from(9.0_f32 * scale), 1e-6);
        assert_close(f64::from(logits[1]), 0.0, 1e-6);
        assert_close(f64::from(logits[2]), 0.0, 1e-6);

        assert_eq!(head.forward(&[9.0, 0.0, 0.0]).expect("choice").choice, "a");
        assert_eq!(head.forward(&[0.0, 9.0, 0.0]).expect("choice").choice, "b");
        assert_eq!(head.forward(&[0.0, 0.0, 9.0]).expect("choice").choice, "c");

        let mixed = head.forward(&[1.0, 2.0, 0.0]).expect("choice");
        assert_eq!(mixed.choice, "b");
        let total: f64 = mixed.probabilities.values().sum();
        assert_close(total, 1.0, 1e-6);
        let expected = softmax_reference(&[f64::from(scale), f64::from(2.0_f32 * scale), 0.0]);
        assert_close(mixed.probabilities["b"], expected[1], 1e-6);
    }

    #[test]
    fn option_scoring_rejects_bad_embedding_shape_and_feature_dim() {
        // options 数（2）!= embeddings 行数（3）
        assert!(OptionScoringChoiceHead::new(
            3,
            vec!["a", "b"],
            vec![vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]]
        )
        .is_err());
        // 行宽（4）!= dim（3）
        assert!(
            OptionScoringChoiceHead::new(3, vec!["a", "b"], vec![vec![0.0; 4], vec![0.0; 4]])
                .is_err()
        );

        let mut head = OptionScoringChoiceHead::new(
            3,
            vec!["a", "b"],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .expect("valid option head");
        head.state_proj = identity_matrix(3);
        head.option_proj = identity_matrix(3);
        let error = head.forward(&[1.0, 0.0]).expect_err("wrong dim");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
    }

    #[test]
    fn decision_heads_option_scoring_requires_embeddings() {
        let mut questions = IndexMap::new();
        questions.insert(
            "c".to_string(),
            QuestionSpec::Choice {
                instructions: "who?".to_string(),
                options: vec!["a".to_string(), "b".to_string()],
                criteria: None,
            },
        );
        let error = DecisionHeads::new(2, &questions, "option_scoring", None)
            .expect_err("missing embeddings");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
        assert!(error.message.contains("option embeddings"));

        let mut embeddings = IndexMap::new();
        embeddings.insert("c".to_string(), vec![vec![0.0_f32; 2]]);
        let error = DecisionHeads::new(2, &questions, "option_scoring", Some(&embeddings))
            .expect_err("wrong embedding row count");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
    }

    #[test]
    fn decision_heads_rejects_duplicate_options_and_levels() {
        let mut questions = IndexMap::new();
        questions.insert(
            "c".to_string(),
            QuestionSpec::Choice {
                instructions: "who?".to_string(),
                options: vec!["a".to_string(), "a".to_string()],
                criteria: None,
            },
        );
        let error =
            DecisionHeads::new(2, &questions, "linear", None).expect_err("duplicate options");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
        assert!(error.message.contains("unique"));

        let mut questions = IndexMap::new();
        questions.insert(
            "s".to_string(),
            QuestionSpec::Score {
                instructions: "level?".to_string(),
                levels: vec!["a".to_string(), "a".to_string(), "b".to_string()],
                criteria: None,
            },
        );
        let error =
            DecisionHeads::new(2, &questions, "linear", None).expect_err("duplicate levels");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
        assert!(error.message.contains("unique"));
    }

    #[test]
    fn decision_heads_rejects_invalid_choice_head() {
        let questions = mixed_questions();
        let error =
            DecisionHeads::new(2, &questions, "softmax", None).expect_err("invalid choice head");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        let error = DecisionHeads::new(0, &questions, "linear", None).expect_err("zero dim");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        // 大小写与空白归一化
        let heads = DecisionHeads::new(2, &questions, " Linear ", None).expect("normalized");
        assert_eq!(heads.choice_head, "linear");
    }

    #[test]
    fn decision_heads_evaluate_order_kinds_and_single() {
        let questions = mixed_questions();
        let mut heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        configure_noul_and_score(&mut heads);
        configure_linear_choice(&mut heads);
        let features = vec![
            vec![1.0, -1.0], // u: logit 2.25
            vec![2.0, 1.0],  // c: logits [2.0, 1.5]
            vec![1.0, 0.0],  // s: logits [1, 2, 3]
        ];
        let evaluation = heads.evaluate(&features).expect("evaluate");
        assert_eq!(
            evaluation.keys().cloned().collect::<Vec<_>>(),
            vec!["u", "c", "s"]
        );
        match &evaluation["u"] {
            DecisionResult::Noul(result) => {
                assert_close(result.noul, 1.0 / (1.0 + (-2.25_f64).exp()), 1e-6);
            }
            other => panic!("expected noul, got {other:?}"),
        }
        match &evaluation["c"] {
            DecisionResult::Choice(result) => assert_eq!(result.choice, "billing"),
            other => panic!("expected choice, got {other:?}"),
        }
        match &evaluation["s"] {
            DecisionResult::Score(result) => {
                let expected = softmax_reference(&[1.0, 2.0, 3.0]);
                assert_close(result.score, expected[1] + 2.0 * expected[2], 1e-6);
            }
            other => panic!("expected score, got {other:?}"),
        }
        for (index, name) in ["u", "c", "s"].iter().enumerate() {
            let single = heads
                .evaluate_single(name, &features[index])
                .expect("single");
            assert_eq!(single, evaluation[*name]);
        }
    }

    #[test]
    fn decision_heads_evaluate_single_unknown_question_errors() {
        let questions = mixed_questions();
        let heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        let error = heads
            .evaluate_single("ghost", &[0.0, 0.0])
            .expect_err("unknown question");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
        assert!(error.message.contains("ghost"));
    }

    #[test]
    fn decision_heads_logits_shapes_and_values() {
        let questions = mixed_questions();
        let mut heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        configure_noul_and_score(&mut heads);
        configure_linear_choice(&mut heads);
        let features = vec![vec![1.0, -1.0], vec![2.0, 1.0], vec![1.0, 0.0]];
        let logits = heads.logits(&features).expect("logits");
        assert_eq!(
            logits.keys().cloned().collect::<Vec<_>>(),
            vec!["u", "c", "s"]
        );
        assert_eq!(logits["u"].len(), 1);
        assert_close(f64::from(logits["u"][0]), 2.25, 1e-5);
        assert_eq!(logits["c"], vec![2.0, 1.5]);
        assert_eq!(logits["s"], vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn decision_heads_rejects_feature_shape_mismatch() {
        let questions = mixed_questions();
        let heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        let error = heads.evaluate(&[vec![0.0, 0.0]]).expect_err("too few rows");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        let error = heads
            .evaluate(&[vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0]])
            .expect_err("wrong row dim");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        let error = heads
            .evaluate_single("u", &[0.0])
            .expect_err("wrong single dim");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        let error = heads
            .logits(&[vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0, 0.0]])
            .expect_err("wrong logits row dim");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
    }

    #[test]
    fn decision_heads_temperatures_roundtrip_and_unknown_error() {
        let questions = mixed_questions();
        let mut heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        let mut temperatures = IndexMap::new();
        temperatures.insert("u".to_string(), 2.0);
        temperatures.insert("c".to_string(), 0.5);
        heads
            .set_temperatures(&temperatures)
            .expect("set temperatures");
        let actual = heads.temperatures();
        assert_eq!(
            actual.keys().cloned().collect::<Vec<_>>(),
            vec!["u", "c", "s"]
        );
        assert_close(actual["u"], 2.0, 0.0);
        assert_close(actual["c"], 0.5, 0.0);
        assert_close(actual["s"], 1.0, 0.0);

        let mut unknown = IndexMap::new();
        unknown.insert("ghost".to_string(), 1.0);
        unknown.insert("also".to_string(), 2.0);
        let error = heads
            .set_temperatures(&unknown)
            .expect_err("unknown questions");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
        assert_eq!(
            error.message,
            "temperature for unknown questions: ['also', 'ghost']"
        );

        let mut invalid = IndexMap::new();
        invalid.insert("u".to_string(), 0.0);
        invalid.insert("c".to_string(), 3.0);
        let error = heads
            .set_temperatures(&invalid)
            .expect_err("invalid temperature");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        // 校验先于写入：失败后温度保持原值。
        assert_close(heads.temperatures()["u"], 2.0, 0.0);
        assert_close(heads.temperatures()["c"], 0.5, 0.0);
    }

    #[test]
    fn decision_heads_seeded_initialization_is_deterministic() {
        let questions = mixed_questions();
        let first = DecisionHeads::with_seed(2, &questions, "linear", None, 7).expect("seeded");
        let second = DecisionHeads::with_seed(2, &questions, "linear", None, 7).expect("seeded");
        let different = DecisionHeads::with_seed(2, &questions, "linear", None, 8).expect("seeded");
        assert_eq!(first.heads, second.heads);
        assert_ne!(first.heads, different.heads);
        for head in first.heads.values() {
            match head {
                Head::Noul(inner) => {
                    assert!(inner.weight.iter().all(|value| value.is_finite()));
                    assert!(inner.weight.iter().any(|value| *value != 0.0));
                }
                Head::Choice(inner) => {
                    assert!(inner.weight.iter().any(|value| *value != 0.0));
                }
                Head::Score(inner) => {
                    assert!(inner.weight.iter().any(|value| *value != 0.0));
                }
                Head::OptionScoringChoiceHead(_) => panic!("unexpected option scoring head"),
            }
        }
    }

    #[test]
    fn safetensors_checkpoint_roundtrip() {
        let questions = mixed_questions();
        let dir = temp_dir("roundtrip");
        let path = dir.join("heads.safetensors");

        let mut heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        configure_noul_and_score(&mut heads);
        configure_linear_choice(&mut heads);
        let mut temperatures = IndexMap::new();
        temperatures.insert("u".to_string(), 1.5);
        temperatures.insert("s".to_string(), 0.75);
        heads.set_temperatures(&temperatures).expect("temperatures");

        let saved = heads.save_checkpoint(&path).expect("save checkpoint");
        assert_eq!(saved, path);
        assert!(path.exists());

        let restored = DecisionHeads::load_checkpoint(&path, None).expect("load checkpoint");
        assert_eq!(restored.dim, 2);
        assert_eq!(restored.choice_head, "linear");
        assert_eq!(restored.questions, heads.questions);
        assert_eq!(
            restored.questions.keys().cloned().collect::<Vec<_>>(),
            heads.questions.keys().cloned().collect::<Vec<_>>()
        );
        assert_eq!(restored.temperatures(), heads.temperatures());

        let features = vec![vec![1.0, -1.0], vec![2.0, 1.0], vec![1.0, 0.0]];
        let expected = heads.evaluate(&features).expect("evaluate");
        let actual = restored.evaluate(&features).expect("evaluate");
        assert_eq!(actual, expected);

        // option_scoring：embeddings 不入文件，由调用方传入。
        let option_dir = dir.join("option");
        let option_path = option_dir.join("option_heads.safetensors");
        let mut embeddings = IndexMap::new();
        embeddings.insert(
            "c".to_string(),
            vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0]],
        );
        let mut option_heads =
            DecisionHeads::new(2, &questions, "option_scoring", Some(&embeddings))
                .expect("option heads");
        configure_noul_and_score(&mut option_heads);
        match option_heads.heads.get_mut("c").expect("c head") {
            Head::OptionScoringChoiceHead(head) => {
                head.state_proj = identity_matrix(2);
                head.option_proj = identity_matrix(2);
            }
            other => panic!("expected option scoring head, got {other:?}"),
        }
        let mut option_temperatures = IndexMap::new();
        option_temperatures.insert("c".to_string(), 2.0);
        option_heads
            .set_temperatures(&option_temperatures)
            .expect("option temperature");
        let saved_option = option_heads
            .save_checkpoint(&option_path)
            .expect("save option checkpoint");
        assert_eq!(saved_option, option_path);
        let restored_option = DecisionHeads::load_checkpoint(&option_path, Some(&embeddings))
            .expect("load option checkpoint");
        assert_eq!(restored_option.choice_head, "option_scoring");
        let expected_option = option_heads.evaluate(&features).expect("evaluate");
        let actual_option = restored_option.evaluate(&features).expect("evaluate");
        assert_eq!(actual_option, expected_option);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_checkpoint_rejects_incompatible_schema() {
        let questions = mixed_questions();
        let dir = temp_dir("schema");
        let path = dir.join("heads.safetensors");
        let heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        heads.save_checkpoint(&path).expect("save checkpoint");
        rewrite_safetensors_metadata(&path, &[("schema_version", "2")]);
        let error = DecisionHeads::load_checkpoint(&path, None).expect_err("incompatible");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        assert!(error.message.contains("schema_version"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_checkpoint_rejects_mismatched_dim() {
        let questions = mixed_questions();
        let dir = temp_dir("dim");
        let path = dir.join("heads.safetensors");
        let heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        heads.save_checkpoint(&path).expect("save checkpoint");
        rewrite_safetensors_metadata(&path, &[("dim", "3")]);
        let error = DecisionHeads::load_checkpoint(&path, None).expect_err("dim mismatch");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        assert!(error.message.contains("shape"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_checkpoint_rejects_unknown_temperature() {
        let questions = mixed_questions();
        let dir = temp_dir("temperature");
        let path = dir.join("heads.safetensors");
        let heads = DecisionHeads::new(2, &questions, "linear", None).expect("heads");
        heads.save_checkpoint(&path).expect("save checkpoint");
        rewrite_safetensors_metadata(&path, &[("temperature", "{\"ghost\": 1.5}")]);
        let error = DecisionHeads::load_checkpoint(&path, None).expect_err("unknown temperature");
        assert_eq!(error.code.code_str(), "INVALID_QUESTION");
        assert!(error.message.contains("temperature for unknown questions"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_option_embeddings_uses_option_prompts() {
        let mut questions = IndexMap::new();
        let mut criteria = IndexMap::new();
        criteria.insert("billing".to_string(), "money".to_string());
        criteria.insert("sales".to_string(), "deals".to_string());
        questions.insert(
            "c".to_string(),
            QuestionSpec::Choice {
                instructions: "who handles it?".to_string(),
                options: vec!["billing".to_string(), "sales".to_string()],
                criteria: Some(criteria),
            },
        );
        questions.insert(
            "u".to_string(),
            QuestionSpec::Noul {
                instructions: "urgent?".to_string(),
                criteria: None,
            },
        );
        let encoder = HashStateEncoder::new(8);
        let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
        let embeddings = build_option_embeddings(&questions, &|prompts: &[String]| {
            calls.borrow_mut().push(prompts.to_vec());
            encoder.encode(prompts)
        })
        .expect("embeddings");

        assert_eq!(embeddings.len(), 1);
        let rows = embeddings.get("c").expect("choice embeddings");
        assert_eq!(rows.len(), 2);
        for (row, option) in rows.iter().zip(["billing", "sales"]) {
            let prompt = build_option_prompt(&questions["c"], option).expect("option prompt");
            assert_eq!(*row, encoder.encode_one(&prompt));
        }
        let recorded = calls.borrow();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].len(), 2);
        assert!(recorded[0][0].contains("Option: billing"));
    }

    #[test]
    fn build_option_embeddings_propagates_encoder_error() {
        let mut questions = IndexMap::new();
        questions.insert(
            "c".to_string(),
            QuestionSpec::Choice {
                instructions: "who?".to_string(),
                options: vec!["a".to_string(), "b".to_string()],
                criteria: None,
            },
        );
        let error = build_option_embeddings(&questions, &|_: &[String]| {
            Err(GscDecisionError::new(
                ErrorCode::BackendUnavailable,
                "encoder down",
            ))
        })
        .expect_err("encoder error");
        assert_eq!(error.code.code_str(), "BACKEND_UNAVAILABLE");

        let error = build_option_embeddings(&questions, &|_: &[String]| Ok(vec![vec![0.0_f32; 4]]))
            .expect_err("row count mismatch");
        assert_eq!(error.code.code_str(), "INTERNAL");
    }

    #[test]
    fn pt_header_from_pickle_handles_none_criteria_and_ignores_state_dict() {
        let mut spec = HashMap::new();
        spec.insert("type".to_string(), PickleValue::String("noul".to_string()));
        spec.insert(
            "instructions".to_string(),
            PickleValue::String("urgent?".to_string()),
        );
        spec.insert("criteria".to_string(), PickleValue::None);
        let mut questions = HashMap::new();
        questions.insert("u".to_string(), PickleValue::Dict(spec));
        let mut temperature = HashMap::new();
        temperature.insert("u".to_string(), PickleValue::Float(1.5));
        let mut root = HashMap::new();
        root.insert(
            "schema_version".to_string(),
            PickleValue::String("1".to_string()),
        );
        root.insert("dim".to_string(), PickleValue::Int(2));
        root.insert(
            "choice_head".to_string(),
            PickleValue::String("linear".to_string()),
        );
        root.insert("questions".to_string(), PickleValue::Dict(questions));
        root.insert("temperature".to_string(), PickleValue::Dict(temperature));
        root.insert(
            "state_dict".to_string(),
            PickleValue::Unsupported("dict".to_string()),
        );

        let header = header_from_pickle(PickleValue::Dict(root)).expect("header");
        assert_eq!(header.dim, 2);
        assert_eq!(header.choice_head, "linear");
        assert_eq!(header.questions.len(), 1);
        assert_eq!(
            header.questions["u"],
            QuestionSpec::Noul {
                instructions: "urgent?".to_string(),
                criteria: None,
            }
        );
        assert_close(
            header.temperature.as_ref().expect("temperature")["u"],
            1.5,
            0.0,
        );

        // 缺省 schema_version / choice_head / temperature：schema 视为 "1"，choice_head 默认 linear。
        let mut minimal = HashMap::new();
        minimal.insert("dim".to_string(), PickleValue::Int(3));
        minimal.insert("questions".to_string(), PickleValue::Dict(HashMap::new()));
        let header = header_from_pickle(PickleValue::Dict(minimal)).expect("minimal header");
        assert_eq!(header.dim, 3);
        assert_eq!(header.choice_head, "linear");
        assert!(header.questions.is_empty());
        assert!(header.temperature.is_none());

        // 不兼容 major 报错。
        let mut incompatible = HashMap::new();
        incompatible.insert(
            "schema_version".to_string(),
            PickleValue::String("2".to_string()),
        );
        incompatible.insert("dim".to_string(), PickleValue::Int(3));
        incompatible.insert("questions".to_string(), PickleValue::Dict(HashMap::new()));
        let error = header_from_pickle(PickleValue::Dict(incompatible)).expect_err("schema 2");
        assert_eq!(error.code.code_str(), "REQUEST_INVALID");
        assert!(error.message.contains("schema_version"));
    }
}
