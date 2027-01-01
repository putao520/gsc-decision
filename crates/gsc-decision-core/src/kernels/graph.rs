//! 模型图执行：HF `config.json` 解析、gpt2 / bert / modernbert 前向、pool 与投影
//! （REQ-KERNEL-STACK-5-AC01/AC04、ALGO-MODEL-GRAPH、ALGO-POOL-PROJECT）。
//!
//! 权重由调用方经 [`WeightSource`] 注入，命名与 HF safetensors 张量名一致，唯一约定是
//! **所有 Linear 权重按 `[out, in]` 行主序存储**（HF GPT-2 的 Conv1D `[in, out]` 由
//! 权重加载层转置）；前缀候选依次尝试 `transformer.` / `model.` / `bert.` 与裸名。
//! 权重缺失或形状不符一律返回 [`ErrorCode::RequestInvalid`]（fail-closed）。

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ErrorCode, GscDecisionError};

use super::{ops, KernelBackend};

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

/// 支持的模型架构（ALGO-MODEL-GRAPH）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arch {
    /// GPT-2：因果 decoder，LayerNorm + GELU + 学习式绝对位置编码。
    Gpt2,
    /// BERT 类：encoder-only，双向 attention，LayerNorm + GELU + 绝对位置/段编码。
    Bert,
    /// ModernBERT：encoder-only，双向局部滑窗/全局交替注意力，RoPE + LayerNorm + GeGLU。
    ModernBert,
}

fn default_global_rope_theta() -> f32 {
    160_000.0
}

fn default_local_rope_theta() -> f32 {
    10_000.0
}

fn default_global_attn_every_n_layers() -> usize {
    3
}

fn default_local_attention() -> usize {
    128
}

/// 从 HF `config.json` 解析出的模型结构配置。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// 架构类型。
    pub arch: Arch,
    /// 隐藏维。
    pub hidden_size: usize,
    /// 层数。
    pub num_layers: usize,
    /// query 头数。
    pub num_heads: usize,
    /// key/value 头数（GQA；MHA 时等于 `num_heads`）。
    pub num_kv_heads: usize,
    /// MLP 中间维。
    pub intermediate_size: usize,
    /// 词表大小。
    pub vocab_size: usize,
    /// 归一化 eps（LayerNorm / RMSNorm）。
    pub layer_norm_eps: f32,
    /// 通用 RoPE theta 配置值（ModernBERT 全局层 theta 见 `global_rope_theta`）。
    pub rope_theta: f32,
    /// 激活函数名（`gelu` / `gelu_new` / `gelu_pytorch_tanh` / `silu` 等）。
    pub activation: String,
    /// 最大位置数（绝对位置编码上限；ModernBERT 使用 RoPE，仅记录配置值）。
    pub max_position_embeddings: usize,
    /// 可选显式 head_dim；缺省为 `hidden_size / num_heads`。
    pub head_dim: Option<usize>,
    /// ModernBERT 全局注意力层 RoPE theta（`global_rope_theta`，亦接受 `rope_theta` 别名）。
    #[serde(default = "default_global_rope_theta")]
    pub global_rope_theta: f32,
    /// ModernBERT 局部注意力层 RoPE theta（`local_rope_theta`；JSON `null` 时取 `global_rope_theta`）。
    #[serde(default = "default_local_rope_theta")]
    pub local_rope_theta: f32,
    /// ModernBERT 全局层间隔：`layer % global_attn_every_n_layers == 0` 为全局层，其余为局部滑窗层。
    #[serde(default = "default_global_attn_every_n_layers")]
    pub global_attn_every_n_layers: usize,
    /// ModernBERT 局部注意力窗口总宽（key 需满足 `|i - j| <= local_attention / 2`）。
    #[serde(default = "default_local_attention")]
    pub local_attention: usize,
    /// ModernBERT 归一化层是否要求 bias（`norm_bias`）；缺省 false 时无 bias 张量按零 bias 处理。
    #[serde(default)]
    pub norm_bias: bool,
}

impl ModelConfig {
    /// 解析 HF `config.json`（ALGO-MODEL-GRAPH、REQ-KERNEL-STACK-5-AC04）。
    ///
    /// 读取 `architectures` / `model_type`、`hidden_size`/`n_embd`、
    /// `num_hidden_layers`/`n_layer`、`num_attention_heads`/`n_head`、
    /// `num_key_value_heads`、`intermediate_size`/`n_inner`、`layer_norm_eps` 等 eps 键、
    /// `rope_theta`、`hidden_act`/`activation_function`/`hidden_activation`、
    /// `max_position_embeddings`/`n_positions`、`vocab_size`、`head_dim`，以及 ModernBERT 的
    /// `norm_eps`/`norm_bias`/`global_rope_theta`/`local_rope_theta`/`global_attn_every_n_layers`/`local_attention`。
    /// 不支持的架构（仅 gpt2/bert/modernbert 受支持）或关键字段非法/缺失报错。
    pub fn from_hf_json(value: &Value) -> Result<Self, GscDecisionError> {
        if !value.is_object() {
            return Err(request_invalid(
                "model config: expected a JSON object (config.json)",
            ));
        }
        let arch = detect_arch(value)?;
        let hidden_size = require_usize(value, &["hidden_size", "n_embd"], "hidden_size")?;
        let num_layers = require_usize(
            value,
            &["num_hidden_layers", "n_layer"],
            "num_hidden_layers",
        )?;
        let num_heads = require_usize(
            value,
            &["num_attention_heads", "n_head"],
            "num_attention_heads",
        )?;
        let num_kv_heads = match get_usize(value, &["num_key_value_heads", "n_head_kv"]) {
            Some(v) if v > 0 => v,
            Some(v) => {
                return Err(request_invalid(format!(
                    "model config: num_key_value_heads must be > 0, got {v}"
                )))
            }
            None => num_heads,
        };
        if num_heads % num_kv_heads != 0 {
            return Err(request_invalid(format!(
                "model config: num_attention_heads {num_heads} must be divisible by num_key_value_heads {num_kv_heads}"
            )));
        }
        let intermediate_size = match get_usize(value, &["intermediate_size", "n_inner"]) {
            Some(v) if v > 0 => v,
            Some(v) => {
                return Err(request_invalid(format!(
                    "model config: intermediate_size must be > 0, got {v}"
                )))
            }
            None if arch == Arch::Gpt2 => hidden_size.checked_mul(4).ok_or_else(|| {
                request_invalid("model config: hidden_size overflow for default n_inner")
            })?,
            None => return Err(request_invalid("model config: missing intermediate_size")),
        };
        let vocab_size = require_usize(value, &["vocab_size"], "vocab_size")?;

        let default_eps = match arch {
            Arch::Gpt2 => 1e-5,
            Arch::Bert => 1e-12,
            Arch::ModernBert => 1e-5,
        };
        let eps_keys: &[&str] = match arch {
            Arch::ModernBert => &["norm_eps", "layer_norm_eps", "layer_norm_epsilon"],
            Arch::Gpt2 | Arch::Bert => &["layer_norm_eps", "layer_norm_epsilon", "rms_norm_eps"],
        };
        let layer_norm_eps = get_f32(value, eps_keys).unwrap_or(default_eps);
        if !(layer_norm_eps.is_finite() && layer_norm_eps > 0.0) {
            return Err(request_invalid(format!(
                "model config: layer_norm_eps must be positive finite, got {layer_norm_eps}"
            )));
        }

        let rope_theta = get_f32(value, &["rope_theta"]).unwrap_or(10_000.0);
        if !(rope_theta.is_finite() && rope_theta > 0.0) {
            return Err(request_invalid(format!(
                "model config: rope_theta must be positive finite, got {rope_theta}"
            )));
        }

        let default_activation = match arch {
            Arch::Gpt2 => "gelu_new",
            Arch::Bert | Arch::ModernBert => "gelu",
        };
        let activation_keys: &[&str] = match arch {
            Arch::ModernBert => &["hidden_activation", "hidden_act", "activation_function"],
            Arch::Gpt2 | Arch::Bert => &["hidden_act", "activation_function"],
        };
        let activation =
            get_string(value, activation_keys).unwrap_or_else(|| default_activation.to_string());
        parse_activation(&activation)?;

        let default_max_pos = match arch {
            Arch::Gpt2 => 1024,
            Arch::Bert => 512,
            Arch::ModernBert => 8192,
        };
        let max_position_embeddings =
            match get_usize(value, &["max_position_embeddings", "n_positions"]) {
                Some(v) if v > 0 => v,
                Some(v) => {
                    return Err(request_invalid(format!(
                        "model config: max_position_embeddings must be > 0, got {v}"
                    )))
                }
                None => default_max_pos,
            };

        let head_dim = match value.get("head_dim") {
            Some(v) if v.is_null() => None,
            Some(_) => {
                let d = get_usize(value, &["head_dim"]).ok_or_else(|| {
                    request_invalid("model config: head_dim must be a positive integer")
                })?;
                if d == 0 {
                    return Err(request_invalid("model config: head_dim must be > 0"));
                }
                Some(d)
            }
            None => None,
        };

        let global_rope_theta = get_f32(value, &["global_rope_theta", "rope_theta"])
            .unwrap_or_else(default_global_rope_theta);
        if !(global_rope_theta.is_finite() && global_rope_theta > 0.0) {
            return Err(request_invalid(format!(
                "model config: global_rope_theta must be positive finite, got {global_rope_theta}"
            )));
        }

        let local_rope_theta = match value.get("local_rope_theta") {
            Some(v) if v.is_null() => global_rope_theta,
            Some(_) => get_f32(value, &["local_rope_theta"]).ok_or_else(|| {
                request_invalid(
                    "model config: local_rope_theta must be a positive finite number or null",
                )
            })?,
            None => default_local_rope_theta(),
        };
        if !(local_rope_theta.is_finite() && local_rope_theta > 0.0) {
            return Err(request_invalid(format!(
                "model config: local_rope_theta must be positive finite, got {local_rope_theta}"
            )));
        }

        let global_attn_every_n_layers = match get_usize(value, &["global_attn_every_n_layers"]) {
            Some(v) if v > 0 => v,
            Some(v) => {
                return Err(request_invalid(format!(
                    "model config: global_attn_every_n_layers must be > 0, got {v}"
                )))
            }
            None => default_global_attn_every_n_layers(),
        };
        let local_attention = match get_usize(value, &["local_attention"]) {
            Some(v) if v > 0 => v,
            Some(v) => {
                return Err(request_invalid(format!(
                    "model config: local_attention must be > 0, got {v}"
                )))
            }
            None => default_local_attention(),
        };
        let norm_bias = value
            .get("norm_bias")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let config = Self {
            arch,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            intermediate_size,
            vocab_size,
            layer_norm_eps,
            rope_theta,
            activation,
            max_position_embeddings,
            head_dim,
            global_rope_theta,
            local_rope_theta,
            global_attn_every_n_layers,
            local_attention,
            norm_bias,
        };
        // 校验 head_dim 与 hidden_size 的整除关系（缺省时 hidden_size 必须可被头数整除）。
        config.resolved_head_dim()?;
        Ok(config)
    }

    /// 解析后的单头维度：显式 `head_dim` 优先，否则 `hidden_size / num_heads`。
    pub fn resolved_head_dim(&self) -> Result<usize, GscDecisionError> {
        match self.head_dim {
            Some(d) if d > 0 => Ok(d),
            Some(d) => Err(request_invalid(format!(
                "model config: head_dim must be > 0, got {d}"
            ))),
            None => {
                if self.num_heads == 0 {
                    return Err(request_invalid(
                        "model config: num_attention_heads must be > 0",
                    ));
                }
                if !self.hidden_size.is_multiple_of(self.num_heads) {
                    return Err(request_invalid(format!(
                        "model config: hidden_size {} is not divisible by num_attention_heads {}",
                        self.hidden_size, self.num_heads
                    )));
                }
                Ok(self.hidden_size / self.num_heads)
            }
        }
    }
}

/// 权重来源抽象：按张量名取 f32 切片（Linear 权重视为 `[out, in]` 行主序）。
pub trait WeightSource {
    /// 返回指定张量；缺失返回 `None`。
    fn get(&self, name: &str) -> Option<&[f32]>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activation {
    Gelu,
    GeluTanh,
    Silu,
}

fn parse_activation(name: &str) -> Result<Activation, GscDecisionError> {
    match name {
        "gelu" => Ok(Activation::Gelu),
        "gelu_new" | "gelu_pytorch_tanh" | "gelu_tanh" | "gelu_fast" => Ok(Activation::GeluTanh),
        "silu" | "swish" => Ok(Activation::Silu),
        other => Err(request_invalid(format!(
            "unsupported model activation: {other}"
        ))),
    }
}

fn apply_activation(backend: &dyn KernelBackend, xs: &mut [f32], act: Activation) {
    match act {
        Activation::Gelu => backend.gelu(xs),
        Activation::GeluTanh => backend.gelu_tanh(xs),
        Activation::Silu => backend.silu(xs),
    }
}

fn detect_arch(value: &Value) -> Result<Arch, GscDecisionError> {
    let mut candidates: Vec<String> = Vec::new();
    if let Some(mt) = value.get("model_type").and_then(Value::as_str) {
        candidates.push(mt.to_string());
    }
    if let Some(archs) = value.get("architectures").and_then(Value::as_array) {
        for item in archs {
            if let Some(s) = item.as_str() {
                candidates.push(s.to_string());
            }
        }
    }
    for candidate in &candidates {
        if let Some(arch) = arch_from_name(candidate) {
            return Ok(arch);
        }
    }
    let seen = if candidates.is_empty() {
        "<missing model_type/architectures>".to_string()
    } else {
        candidates.join(", ")
    };
    Err(request_invalid(format!(
        "unsupported model architecture: {seen}"
    )))
}

fn arch_from_name(name: &str) -> Option<Arch> {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("gpt2") {
        return Some(Arch::Gpt2);
    }
    if lower.starts_with("modernbert") || lower.starts_with("granite-embedding") {
        return Some(Arch::ModernBert);
    }
    if lower.starts_with("bert") {
        return Some(Arch::Bert);
    }
    None
}

fn get_usize(value: &Value, keys: &[&str]) -> Option<usize> {
    for key in keys {
        if let Some(v) = value.get(*key) {
            if let Some(u) = v.as_u64() {
                return usize::try_from(u).ok();
            }
            if let Some(f) = v.as_f64() {
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= usize::MAX as f64 {
                    return Some(f as usize);
                }
            }
        }
    }
    None
}

fn require_usize(value: &Value, keys: &[&str], label: &str) -> Result<usize, GscDecisionError> {
    match get_usize(value, keys) {
        Some(v) if v > 0 => Ok(v),
        Some(v) => Err(request_invalid(format!(
            "model config: {label} must be > 0, got {v}"
        ))),
        None => Err(request_invalid(format!(
            "model config: missing required field {label} (tried {keys:?})"
        ))),
    }
}

fn get_f32(value: &Value, keys: &[&str]) -> Option<f32> {
    for key in keys {
        if let Some(v) = value.get(*key) {
            if let Some(f) = v.as_f64() {
                return Some(f as f32);
            }
        }
    }
    None
}

fn get_string(value: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(v) = value.get(*key).and_then(Value::as_str) {
            return Some(v.to_string());
        }
    }
    None
}

/// 生成带前缀候选的权重名列表（`prefixed(&["transformer.", ""], "wte.weight")`）。
fn prefixed(prefixes: &[&str], suffix: &str) -> Vec<String> {
    prefixes.iter().map(|p| format!("{p}{suffix}")).collect()
}

fn fetch<'a>(
    weights: &'a dyn WeightSource,
    candidates: &[String],
    what: &str,
) -> Result<&'a [f32], GscDecisionError> {
    for name in candidates {
        if let Some(w) = weights.get(name) {
            return Ok(w);
        }
    }
    Err(request_invalid(format!(
        "missing weight tensor for {what}: tried [{}]",
        candidates.join(", ")
    )))
}

fn fetch_opt<'a>(weights: &'a dyn WeightSource, candidates: &[String]) -> Option<&'a [f32]> {
    candidates.iter().find_map(|name| weights.get(name))
}

fn expect_len(name: &str, actual: usize, expected: usize) -> Result<(), GscDecisionError> {
    if actual != expected {
        return Err(request_invalid(format!(
            "weight {name}: expected {expected} elements, got {actual}"
        )));
    }
    Ok(())
}

fn expect_shape(
    name: &str,
    weight: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(), GscDecisionError> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        request_invalid(format!("weight {name}: shape overflow ({rows} x {cols})"))
    })?;
    expect_len(name, weight.len(), expected)
}

#[allow(clippy::too_many_arguments)]
fn linear_w(
    backend: &dyn KernelBackend,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    name: &str,
) -> Result<Vec<f32>, GscDecisionError> {
    expect_shape(name, weight, out_dim, in_dim)?;
    if let Some(b) = bias {
        expect_len(&format!("{name} bias"), b.len(), out_dim)?;
    }
    backend.linear(x, rows, in_dim, weight, out_dim, bias)
}

fn embed_tokens(
    backend: &dyn KernelBackend,
    table: &[f32],
    vocab: usize,
    hidden: usize,
    tokens: &[u32],
    scale: f32,
    name: &str,
) -> Result<Vec<f32>, GscDecisionError> {
    expect_shape(name, table, vocab, hidden)?;
    let mut out = Vec::with_capacity(tokens.len() * hidden);
    for token in tokens {
        let mut row = backend.embedding(table, hidden, *token)?;
        if scale != 1.0 {
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
        out.extend_from_slice(&row);
    }
    Ok(out)
}

fn add_absolute_position_embeddings(
    hidden: &mut [f32],
    seq: usize,
    hidden_size: usize,
    position_table: &[f32],
    max_positions: usize,
    name: &str,
) -> Result<(), GscDecisionError> {
    if seq > max_positions {
        return Err(request_invalid(format!(
            "forward: sequence length {seq} exceeds max_position_embeddings {max_positions}"
        )));
    }
    expect_shape(name, position_table, max_positions, hidden_size)?;
    for t in 0..seq {
        let row = &position_table[t * hidden_size..(t + 1) * hidden_size];
        let target = &mut hidden[t * hidden_size..(t + 1) * hidden_size];
        for j in 0..hidden_size {
            target[j] += row[j];
        }
    }
    Ok(())
}

/// 前向执行最后一层隐藏状态 `[seq, hidden_size]`（行主序扁平返回）。
///
/// 支持 gpt2（因果）、bert（encoder-only 双向）、modernbert（RoPE + GeGLU + 局部/全局双向编码）。
/// 权重缺失/形状不符/序列超长/token 越界均报错（fail-closed）。
pub fn forward(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    forward_with_mask(config, weights, tokens, None, backend)
}

/// 带可选 key padding mask 的前向（BERT / ModernBERT 双向编码传入 tokenizer `attention_mask`，
/// 使 padding 位置不作为 key 参与真实 token 的注意力，对齐 HF `BertModel` / `ModernBertModel` 语义；
/// 因果模型右 padding 已由因果掩码屏蔽未来位置）。
pub fn forward_with_mask(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    key_mask: Option<&[f32]>,
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    if tokens.is_empty() {
        return Err(request_invalid("forward: token sequence must not be empty"));
    }
    if let Some(mask) = key_mask {
        if mask.len() != tokens.len() {
            return Err(request_invalid(format!(
                "forward: key_mask length {} must equal tokens length {}",
                mask.len(),
                tokens.len()
            )));
        }
    }
    for (pos, token) in tokens.iter().enumerate() {
        if *token as usize >= config.vocab_size {
            return Err(request_invalid(format!(
                "forward: token id {token} at position {pos} out of range for vocab_size {}",
                config.vocab_size
            )));
        }
    }
    match config.arch {
        Arch::Gpt2 => forward_gpt2(config, weights, tokens, backend),
        Arch::Bert => forward_bert(config, weights, tokens, key_mask, backend),
        Arch::ModernBert => forward_modernbert(config, weights, tokens, key_mask, backend),
    }
}

fn forward_gpt2(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    let seq = tokens.len();
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let head_dim = config.resolved_head_dim()?;
    if head_dim * heads != hidden {
        return Err(request_invalid(format!(
            "gpt2: head_dim * num_heads ({head_dim} * {heads}) must equal hidden_size {hidden}"
        )));
    }
    let prefixes: [&str; 2] = ["transformer.", ""];
    let act = parse_activation(&config.activation)?;

    let wte = fetch(weights, &prefixed(&prefixes, "wte.weight"), "wte.weight")?;
    let wpe = fetch(weights, &prefixed(&prefixes, "wpe.weight"), "wpe.weight")?;
    let mut h = embed_tokens(
        backend,
        wte,
        config.vocab_size,
        hidden,
        tokens,
        1.0,
        "wte.weight",
    )?;
    add_absolute_position_embeddings(
        &mut h,
        seq,
        hidden,
        wpe,
        config.max_position_embeddings,
        "wpe.weight",
    )?;

    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    for layer in 0..config.num_layers {
        let base = format!("h.{layer}");
        let name = |suffix: &str| prefixed(&prefixes, &format!("{base}.{suffix}"));
        // pre-norm attention
        let ln1_w = fetch(
            weights,
            &name("ln_1.weight"),
            &format!("{base}.ln_1.weight"),
        )?;
        let ln1_b = fetch(weights, &name("ln_1.bias"), &format!("{base}.ln_1.bias"))?;
        expect_len("ln_1.weight", ln1_w.len(), hidden)?;
        expect_len("ln_1.bias", ln1_b.len(), hidden)?;
        let mut normed = h.clone();
        backend.layer_norm(
            &mut normed,
            seq,
            hidden,
            ln1_w,
            ln1_b,
            config.layer_norm_eps,
        )?;

        let c_attn_w = fetch(
            weights,
            &name("attn.c_attn.weight"),
            &format!("{base}.attn.c_attn.weight"),
        )?;
        let c_attn_b = fetch(
            weights,
            &name("attn.c_attn.bias"),
            &format!("{base}.attn.c_attn.bias"),
        )?;
        let qkv = linear_w(
            backend,
            &normed,
            seq,
            hidden,
            hidden * 3,
            c_attn_w,
            Some(c_attn_b),
            &format!("{base}.attn.c_attn.weight"),
        )?;
        let mut q = vec![0.0f32; seq * hidden];
        let mut k = vec![0.0f32; seq * hidden];
        let mut v = vec![0.0f32; seq * hidden];
        for t in 0..seq {
            let src = &qkv[t * hidden * 3..(t + 1) * hidden * 3];
            let dst = t * hidden..(t + 1) * hidden;
            q[dst.clone()].copy_from_slice(&src[0..hidden]);
            k[dst.clone()].copy_from_slice(&src[hidden..hidden * 2]);
            v[dst].copy_from_slice(&src[hidden * 2..hidden * 3]);
        }
        let attn = backend.attention(
            &q, &k, &v, seq, seq, heads, heads, head_dim, true, attn_scale,
        )?;
        let c_proj_w = fetch(
            weights,
            &name("attn.c_proj.weight"),
            &format!("{base}.attn.c_proj.weight"),
        )?;
        let c_proj_b = fetch(
            weights,
            &name("attn.c_proj.bias"),
            &format!("{base}.attn.c_proj.bias"),
        )?;
        let proj = linear_w(
            backend,
            &attn,
            seq,
            hidden,
            hidden,
            c_proj_w,
            Some(c_proj_b),
            &format!("{base}.attn.c_proj.weight"),
        )?;
        backend.residual_add(&mut h, &proj)?;

        // pre-norm MLP（GELU）
        let ln2_w = fetch(
            weights,
            &name("ln_2.weight"),
            &format!("{base}.ln_2.weight"),
        )?;
        let ln2_b = fetch(weights, &name("ln_2.bias"), &format!("{base}.ln_2.bias"))?;
        expect_len("ln_2.weight", ln2_w.len(), hidden)?;
        expect_len("ln_2.bias", ln2_b.len(), hidden)?;
        let mut normed2 = h.clone();
        backend.layer_norm(
            &mut normed2,
            seq,
            hidden,
            ln2_w,
            ln2_b,
            config.layer_norm_eps,
        )?;
        let inter = config.intermediate_size;
        let fc_w = fetch(
            weights,
            &name("mlp.c_fc.weight"),
            &format!("{base}.mlp.c_fc.weight"),
        )?;
        let fc_b = fetch(
            weights,
            &name("mlp.c_fc.bias"),
            &format!("{base}.mlp.c_fc.bias"),
        )?;
        let mut mlp = linear_w(
            backend,
            &normed2,
            seq,
            hidden,
            inter,
            fc_w,
            Some(fc_b),
            &format!("{base}.mlp.c_fc.weight"),
        )?;
        apply_activation(backend, &mut mlp, act);
        let out_w = fetch(
            weights,
            &name("mlp.c_proj.weight"),
            &format!("{base}.mlp.c_proj.weight"),
        )?;
        let out_b = fetch(
            weights,
            &name("mlp.c_proj.bias"),
            &format!("{base}.mlp.c_proj.bias"),
        )?;
        let mlp_out = linear_w(
            backend,
            &mlp,
            seq,
            inter,
            hidden,
            out_w,
            Some(out_b),
            &format!("{base}.mlp.c_proj.weight"),
        )?;
        backend.residual_add(&mut h, &mlp_out)?;
    }

    let lnf_w = fetch(weights, &prefixed(&prefixes, "ln_f.weight"), "ln_f.weight")?;
    let lnf_b = fetch(weights, &prefixed(&prefixes, "ln_f.bias"), "ln_f.bias")?;
    expect_len("ln_f.weight", lnf_w.len(), hidden)?;
    expect_len("ln_f.bias", lnf_b.len(), hidden)?;
    backend.layer_norm(&mut h, seq, hidden, lnf_w, lnf_b, config.layer_norm_eps)?;
    Ok(h)
}

/// ModernBERT LayerNorm（官方 `nn.LayerNorm(eps=norm_eps, bias=norm_bias)`；`norm_bias=false` 且无
/// bias 张量时以零向量 bias 走 `layer_norm`，`norm_bias=true` 缺 bias 张量则 fail-closed）。
fn modernbert_norm_bias<'a>(
    weights: &'a dyn WeightSource,
    candidates: &[String],
    norm_bias: bool,
    hidden: usize,
    what: &str,
) -> Result<Option<&'a [f32]>, GscDecisionError> {
    let bias = fetch_opt(weights, candidates);
    if bias.is_none() && norm_bias {
        return Err(request_invalid(format!(
            "missing weight tensor for {what} (norm_bias=true)"
        )));
    }
    if let Some(b) = bias {
        expect_len(what, b.len(), hidden)?;
    }
    Ok(bias)
}

fn modernbert_norm(
    backend: &dyn KernelBackend,
    xs: &mut [f32],
    seq: usize,
    hidden: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<(), GscDecisionError> {
    expect_len("modernbert norm weight", weight.len(), hidden)?;
    match bias {
        Some(b) => backend.layer_norm(xs, seq, hidden, weight, b, eps),
        None => {
            let zeros = vec![0.0f32; hidden];
            backend.layer_norm(xs, seq, hidden, weight, &zeros, eps)
        }
    }
}

/// ModernBERT 局部双向滑窗 attention：`|i - j| <= half_window` 且满足 `key_mask`（非因果）。
/// 通过后端 `matmul` + `softmax_rows` 施加逐 query 不同的窗口掩码（对齐 `attention_masked` 数值约定）。
#[allow(clippy::too_many_arguments)]
fn sliding_window_attention(
    backend: &dyn KernelBackend,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    half_window: usize,
    scale: f32,
    key_mask: Option<&[f32]>,
) -> Result<Vec<f32>, GscDecisionError> {
    let stride = heads * head_dim;
    if q.len() != seq * stride || k.len() != seq * stride || v.len() != seq * stride {
        return Err(request_invalid(
            "modernbert local attention: q/k/v buffer length mismatch",
        ));
    }
    if let Some(mask) = key_mask {
        if mask.len() != seq {
            return Err(request_invalid(format!(
                "modernbert local attention: key_mask length {} must equal seq {seq}",
                mask.len()
            )));
        }
    }
    if seq == 0 || heads == 0 || head_dim == 0 {
        return Err(request_invalid(
            "modernbert local attention: seq, heads and head_dim must be > 0",
        ));
    }

    let mut key_allowed = vec![true; seq];
    if let Some(mask) = key_mask {
        for (j, allowed) in key_allowed.iter_mut().enumerate() {
            *allowed = mask[j] > 0.0;
        }
    }

    let mut out = vec![0.0f32; seq * stride];
    let mut qh = vec![0.0f32; seq * head_dim];
    let mut kh_t = vec![0.0f32; head_dim * seq];
    let mut vh = vec![0.0f32; seq * head_dim];
    for h in 0..heads {
        for i in 0..seq {
            let src = i * stride + h * head_dim;
            qh[i * head_dim..(i + 1) * head_dim].copy_from_slice(&q[src..src + head_dim]);
            vh[i * head_dim..(i + 1) * head_dim].copy_from_slice(&v[src..src + head_dim]);
        }
        for p in 0..seq {
            let src = p * stride + h * head_dim;
            for d in 0..head_dim {
                kh_t[d * seq + p] = k[src + d];
            }
        }
        let mut scores = backend.matmul(&qh, seq, head_dim, &kh_t, seq)?;
        for i in 0..seq {
            let lo = i.saturating_sub(half_window);
            let hi = i.saturating_add(half_window).min(seq - 1);
            for (j, allowed) in key_allowed.iter().enumerate().take(seq) {
                let idx = i * seq + j;
                if j >= lo && j <= hi && *allowed {
                    scores[idx] *= scale;
                } else {
                    scores[idx] = -1.0e30f32;
                }
            }
        }
        backend.softmax_rows(&mut scores, seq, seq);
        let ctx = backend.matmul(&scores, seq, seq, &vh, head_dim)?;
        for i in 0..seq {
            let dst = i * stride + h * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&ctx[i * head_dim..(i + 1) * head_dim]);
        }
    }
    Ok(out)
}

fn forward_modernbert(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    key_mask: Option<&[f32]>,
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    let seq = tokens.len();
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let head_dim = config.resolved_head_dim()?;
    let q_dim = heads
        .checked_mul(head_dim)
        .ok_or_else(|| request_invalid("modernbert: head_dim * num_heads overflow"))?;
    if q_dim != hidden {
        return Err(request_invalid(format!(
            "modernbert: head_dim * num_heads ({head_dim} * {heads}) must equal hidden_size {hidden}"
        )));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(request_invalid(format!(
            "modernbert: head_dim must be positive and even for RoPE, got {head_dim}"
        )));
    }
    if config.global_attn_every_n_layers == 0 {
        return Err(request_invalid(
            "modernbert: global_attn_every_n_layers must be > 0",
        ));
    }
    if !(config.global_rope_theta.is_finite() && config.global_rope_theta > 0.0)
        || !(config.local_rope_theta.is_finite() && config.local_rope_theta > 0.0)
    {
        return Err(request_invalid(format!(
            "modernbert: RoPE theta must be positive finite (global={}, local={})",
            config.global_rope_theta, config.local_rope_theta
        )));
    }

    let inter = config.intermediate_size;
    let wi_out_dim = inter
        .checked_mul(2)
        .ok_or_else(|| request_invalid("modernbert: 2 * intermediate_size overflow"))?;
    let qkv_dim = q_dim
        .checked_mul(3)
        .ok_or_else(|| request_invalid("modernbert: 3 * q_dim overflow"))?;
    let act = parse_activation(&config.activation)?;
    let prefixes: [&str; 2] = ["", "model."];
    let eps = config.layer_norm_eps;

    let tok_emb = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.tok_embeddings.weight"),
        "embeddings.tok_embeddings.weight",
    )?;
    let mut h = embed_tokens(
        backend,
        tok_emb,
        config.vocab_size,
        hidden,
        tokens,
        1.0,
        "embeddings.tok_embeddings.weight",
    )?;

    let emb_norm_w = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.norm.weight"),
        "embeddings.norm.weight",
    )?;
    let emb_norm_b = modernbert_norm_bias(
        weights,
        &prefixed(&prefixes, "embeddings.norm.bias"),
        config.norm_bias,
        hidden,
        "embeddings.norm.bias",
    )?;
    modernbert_norm(backend, &mut h, seq, hidden, emb_norm_w, emb_norm_b, eps)?;

    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let half_window = config.local_attention / 2;
    for layer in 0..config.num_layers {
        let base = format!("layers.{layer}");
        let name = |suffix: &str| prefixed(&prefixes, &format!("{base}.{suffix}"));
        let full = |suffix: &str| format!("{base}.{suffix}");

        // 官方 ModernBertEncoderLayer 第 0 层 attn_norm 为 nn.Identity（checkpoint 中无对应张量）。
        let attn_in = if layer == 0 {
            h.clone()
        } else {
            let ln_w = fetch(
                weights,
                &name("attn_norm.weight"),
                &full("attn_norm.weight"),
            )?;
            let ln_b = modernbert_norm_bias(
                weights,
                &name("attn_norm.bias"),
                config.norm_bias,
                hidden,
                &full("attn_norm.bias"),
            )?;
            let mut normed = h.clone();
            modernbert_norm(backend, &mut normed, seq, hidden, ln_w, ln_b, eps)?;
            normed
        };

        let is_global = layer % config.global_attn_every_n_layers == 0;
        let rope_theta = if is_global {
            config.global_rope_theta
        } else {
            config.local_rope_theta
        };

        let qkv_w = fetch(
            weights,
            &name("attn.Wqkv.weight"),
            &full("attn.Wqkv.weight"),
        )?;
        let qkv_b = fetch_opt(weights, &name("attn.Wqkv.bias"));
        let qkv = linear_w(
            backend,
            &attn_in,
            seq,
            hidden,
            qkv_dim,
            qkv_w,
            qkv_b,
            &full("attn.Wqkv.weight"),
        )?;
        let mut q = vec![0.0f32; seq * q_dim];
        let mut k = vec![0.0f32; seq * q_dim];
        let mut v = vec![0.0f32; seq * q_dim];
        for t in 0..seq {
            let src = &qkv[t * qkv_dim..(t + 1) * qkv_dim];
            let dst = t * q_dim..(t + 1) * q_dim;
            q[dst.clone()].copy_from_slice(&src[..q_dim]);
            k[dst.clone()].copy_from_slice(&src[q_dim..2 * q_dim]);
            v[dst].copy_from_slice(&src[2 * q_dim..qkv_dim]);
        }
        for t in 0..seq {
            backend.rope(
                &mut q[t * q_dim..(t + 1) * q_dim],
                t,
                heads,
                head_dim,
                rope_theta,
            );
            backend.rope(
                &mut k[t * q_dim..(t + 1) * q_dim],
                t,
                heads,
                head_dim,
                rope_theta,
            );
        }

        // ModernBertModel 为双向 encoder（is_causal=false）：全局层全局双向，局部层滑窗双向。
        let context = if is_global {
            backend.attention_masked(
                &q, &k, &v, seq, seq, heads, heads, head_dim, false, attn_scale, key_mask,
            )?
        } else {
            sliding_window_attention(
                backend,
                &q,
                &k,
                &v,
                seq,
                heads,
                head_dim,
                half_window,
                attn_scale,
                key_mask,
            )?
        };
        let wo_w = fetch(weights, &name("attn.Wo.weight"), &full("attn.Wo.weight"))?;
        let wo_b = fetch_opt(weights, &name("attn.Wo.bias"));
        let attn_out = linear_w(
            backend,
            &context,
            seq,
            hidden,
            hidden,
            wo_w,
            wo_b,
            &full("attn.Wo.weight"),
        )?;
        backend.residual_add(&mut h, &attn_out)?;

        let mlp_norm_w = fetch(weights, &name("mlp_norm.weight"), &full("mlp_norm.weight"))?;
        let mlp_norm_b = modernbert_norm_bias(
            weights,
            &name("mlp_norm.bias"),
            config.norm_bias,
            hidden,
            &full("mlp_norm.bias"),
        )?;
        let mut mlp_in = h.clone();
        modernbert_norm(
            backend,
            &mut mlp_in,
            seq,
            hidden,
            mlp_norm_w,
            mlp_norm_b,
            eps,
        )?;

        let wi_w = fetch(weights, &name("mlp.Wi.weight"), &full("mlp.Wi.weight"))?;
        let wi_b = fetch_opt(weights, &name("mlp.Wi.bias"));
        let wi = linear_w(
            backend,
            &mlp_in,
            seq,
            hidden,
            wi_out_dim,
            wi_w,
            wi_b,
            &full("mlp.Wi.weight"),
        )?;
        // 官方 ModernBertMLP: `input, gate = Wi(x).chunk(2, dim=-1)` → `act(input) * gate`。
        let mut input = vec![0.0f32; seq * inter];
        let mut gate = vec![0.0f32; seq * inter];
        for t in 0..seq {
            let row = &wi[t * wi_out_dim..(t + 1) * wi_out_dim];
            input[t * inter..(t + 1) * inter].copy_from_slice(&row[..inter]);
            gate[t * inter..(t + 1) * inter].copy_from_slice(&row[inter..wi_out_dim]);
        }
        match act {
            Activation::Gelu => backend.geglu(&mut input, &gate, false)?,
            Activation::GeluTanh => backend.geglu(&mut input, &gate, true)?,
            Activation::Silu => backend.swiglu(&mut input, &gate)?,
        }
        let mlp_wo_w = fetch(weights, &name("mlp.Wo.weight"), &full("mlp.Wo.weight"))?;
        let mlp_wo_b = fetch_opt(weights, &name("mlp.Wo.bias"));
        let mlp_out = linear_w(
            backend,
            &input,
            seq,
            inter,
            hidden,
            mlp_wo_w,
            mlp_wo_b,
            &full("mlp.Wo.weight"),
        )?;
        backend.residual_add(&mut h, &mlp_out)?;
    }

    let final_w = fetch(
        weights,
        &prefixed(&prefixes, "final_norm.weight"),
        "final_norm.weight",
    )?;
    let final_b = modernbert_norm_bias(
        weights,
        &prefixed(&prefixes, "final_norm.bias"),
        config.norm_bias,
        hidden,
        "final_norm.bias",
    )?;
    modernbert_norm(backend, &mut h, seq, hidden, final_w, final_b, eps)?;
    Ok(h)
}

fn forward_bert(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    key_mask: Option<&[f32]>,
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    let seq = tokens.len();
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let head_dim = config.resolved_head_dim()?;
    if head_dim * heads != hidden {
        return Err(request_invalid(format!(
            "bert: head_dim * num_heads ({head_dim} * {heads}) must equal hidden_size {hidden}"
        )));
    }
    let inter = config.intermediate_size;
    let act = parse_activation(&config.activation)?;
    let prefixes: [&str; 2] = ["bert.", ""];

    let word_emb = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.word_embeddings.weight"),
        "embeddings.word_embeddings.weight",
    )?;
    let pos_emb = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.position_embeddings.weight"),
        "embeddings.position_embeddings.weight",
    )?;
    let token_type_emb = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.token_type_embeddings.weight"),
        "embeddings.token_type_embeddings.weight",
    )?;
    let mut h = embed_tokens(
        backend,
        word_emb,
        config.vocab_size,
        hidden,
        tokens,
        1.0,
        "embeddings.word_embeddings.weight",
    )?;
    add_absolute_position_embeddings(
        &mut h,
        seq,
        hidden,
        pos_emb,
        config.max_position_embeddings,
        "embeddings.position_embeddings.weight",
    )?;
    // 单序列：所有 token 的 segment id 为 0，加 token_type_embeddings 第 0 行。
    if token_type_emb.len() < hidden || token_type_emb.len() % hidden != 0 {
        return Err(request_invalid(format!(
            "weight embeddings.token_type_embeddings.weight: expected a positive multiple of hidden_size {hidden}, got {}",
            token_type_emb.len()
        )));
    }
    let type0 = &token_type_emb[0..hidden];
    for t in 0..seq {
        let target = &mut h[t * hidden..(t + 1) * hidden];
        for j in 0..hidden {
            target[j] += type0[j];
        }
    }
    let emb_ln_w = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.LayerNorm.weight"),
        "embeddings.LayerNorm.weight",
    )?;
    let emb_ln_b = fetch(
        weights,
        &prefixed(&prefixes, "embeddings.LayerNorm.bias"),
        "embeddings.LayerNorm.bias",
    )?;
    expect_len("embeddings.LayerNorm.weight", emb_ln_w.len(), hidden)?;
    expect_len("embeddings.LayerNorm.bias", emb_ln_b.len(), hidden)?;
    backend.layer_norm(
        &mut h,
        seq,
        hidden,
        emb_ln_w,
        emb_ln_b,
        config.layer_norm_eps,
    )?;

    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    for layer in 0..config.num_layers {
        let base = format!("encoder.layer.{layer}");
        let name = |suffix: &str| prefixed(&prefixes, &format!("{base}.{suffix}"));
        let full = |suffix: &str| format!("{base}.{suffix}");

        // 后归一化（post-norm）attention 块，非因果（双向）
        let q_w = fetch(
            weights,
            &name("attention.self.query.weight"),
            &full("attention.self.query.weight"),
        )?;
        let q_b = fetch(
            weights,
            &name("attention.self.query.bias"),
            &full("attention.self.query.bias"),
        )?;
        let k_w = fetch(
            weights,
            &name("attention.self.key.weight"),
            &full("attention.self.key.weight"),
        )?;
        let k_b = fetch(
            weights,
            &name("attention.self.key.bias"),
            &full("attention.self.key.bias"),
        )?;
        let v_w = fetch(
            weights,
            &name("attention.self.value.weight"),
            &full("attention.self.value.weight"),
        )?;
        let v_b = fetch(
            weights,
            &name("attention.self.value.bias"),
            &full("attention.self.value.bias"),
        )?;
        let q = linear_w(
            backend,
            &h,
            seq,
            hidden,
            hidden,
            q_w,
            Some(q_b),
            &full("attention.self.query.weight"),
        )?;
        let k = linear_w(
            backend,
            &h,
            seq,
            hidden,
            hidden,
            k_w,
            Some(k_b),
            &full("attention.self.key.weight"),
        )?;
        let v = linear_w(
            backend,
            &h,
            seq,
            hidden,
            hidden,
            v_w,
            Some(v_b),
            &full("attention.self.value.weight"),
        )?;
        let context = backend.attention_masked(
            &q, &k, &v, seq, seq, heads, heads, head_dim, false, attn_scale, key_mask,
        )?;
        let out_w = fetch(
            weights,
            &name("attention.output.dense.weight"),
            &full("attention.output.dense.weight"),
        )?;
        let out_b = fetch(
            weights,
            &name("attention.output.dense.bias"),
            &full("attention.output.dense.bias"),
        )?;
        let attn_out = linear_w(
            backend,
            &context,
            seq,
            hidden,
            hidden,
            out_w,
            Some(out_b),
            &full("attention.output.dense.weight"),
        )?;
        backend.residual_add(&mut h, &attn_out)?;
        let attn_ln_w = fetch(
            weights,
            &name("attention.output.LayerNorm.weight"),
            &full("attention.output.LayerNorm.weight"),
        )?;
        let attn_ln_b = fetch(
            weights,
            &name("attention.output.LayerNorm.bias"),
            &full("attention.output.LayerNorm.bias"),
        )?;
        expect_len("attention.output.LayerNorm.weight", attn_ln_w.len(), hidden)?;
        expect_len("attention.output.LayerNorm.bias", attn_ln_b.len(), hidden)?;
        backend.layer_norm(
            &mut h,
            seq,
            hidden,
            attn_ln_w,
            attn_ln_b,
            config.layer_norm_eps,
        )?;

        // 后归一化 MLP 块（GELU）
        let fc_w = fetch(
            weights,
            &name("intermediate.dense.weight"),
            &full("intermediate.dense.weight"),
        )?;
        let fc_b = fetch(
            weights,
            &name("intermediate.dense.bias"),
            &full("intermediate.dense.bias"),
        )?;
        let mut inter_h = linear_w(
            backend,
            &h,
            seq,
            hidden,
            inter,
            fc_w,
            Some(fc_b),
            &full("intermediate.dense.weight"),
        )?;
        apply_activation(backend, &mut inter_h, act);
        let mlp_w = fetch(
            weights,
            &name("output.dense.weight"),
            &full("output.dense.weight"),
        )?;
        let mlp_b = fetch(
            weights,
            &name("output.dense.bias"),
            &full("output.dense.bias"),
        )?;
        let mlp_out = linear_w(
            backend,
            &inter_h,
            seq,
            inter,
            hidden,
            mlp_w,
            Some(mlp_b),
            &full("output.dense.weight"),
        )?;
        backend.residual_add(&mut h, &mlp_out)?;
        let mlp_ln_w = fetch(
            weights,
            &name("output.LayerNorm.weight"),
            &full("output.LayerNorm.weight"),
        )?;
        let mlp_ln_b = fetch(
            weights,
            &name("output.LayerNorm.bias"),
            &full("output.LayerNorm.bias"),
        )?;
        expect_len("output.LayerNorm.weight", mlp_ln_w.len(), hidden)?;
        expect_len("output.LayerNorm.bias", mlp_ln_b.len(), hidden)?;
        backend.layer_norm(
            &mut h,
            seq,
            hidden,
            mlp_ln_w,
            mlp_ln_b,
            config.layer_norm_eps,
        )?;
    }
    Ok(h)
}

/// masked mean pool（ALGO-POOL-PROJECT）：`pooled = Σ(hidden * mask) / max(Σmask, 1)`，
/// 全 padding（`mask` 全 0）得零向量。
pub fn masked_mean_pool(
    hidden: &[f32],
    seq: usize,
    hidden_size: usize,
    mask: Option<&[f32]>,
) -> Vec<f32> {
    ops::masked_mean_pool(hidden, seq, hidden_size, mask)
}

/// 固定投影到 `feature_dim`（ALGO-POOL-PROJECT）：超长取前 `feature_dim` 列，不足右补零。
pub fn project_features(hidden: &[f32], feature_dim: usize) -> Vec<f32> {
    let hidden_dim = hidden.len();
    ops::project_features(hidden, hidden_dim, feature_dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cpu::CpuKernelBackend;
    use crate::kernels::DType;
    use serde_json::json;
    use std::collections::HashMap;

    struct MapWeights {
        map: HashMap<String, Vec<f32>>,
    }

    impl MapWeights {
        fn new() -> Self {
            Self {
                map: HashMap::new(),
            }
        }

        fn random(&mut self, name: &str, len: usize, seed: u64) {
            let mut state = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = ((state >> 33) as u32) & 0x00FF_FFFF;
                let unit = bits as f32 / (1u32 << 24) as f32;
                out.push((unit - 0.5) * 0.4);
            }
            self.map.insert(name.to_string(), out);
        }

        fn ones(&mut self, name: &str, len: usize) {
            self.map.insert(name.to_string(), vec![1.0; len]);
        }

        fn zeros(&mut self, name: &str, len: usize) {
            self.map.insert(name.to_string(), vec![0.0; len]);
        }
    }

    impl WeightSource for MapWeights {
        fn get(&self, name: &str) -> Option<&[f32]> {
            self.map.get(name).map(Vec::as_slice)
        }
    }

    fn backend() -> CpuKernelBackend {
        CpuKernelBackend::new(1)
    }

    fn gpt2_config() -> ModelConfig {
        ModelConfig::from_hf_json(&json!({
            "model_type": "gpt2",
            "n_embd": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_positions": 8,
            "n_inner": 16,
            "vocab_size": 11,
            "activation_function": "gelu_new",
            "layer_norm_epsilon": 1e-5
        }))
        .expect("gpt2 config")
    }

    fn gpt2_weights() -> MapWeights {
        let mut w = MapWeights::new();
        let h = 8usize;
        let inter = 16usize;
        let vocab = 11usize;
        let positions = 8usize;
        w.random("transformer.wte.weight", vocab * h, 1);
        w.random("transformer.wpe.weight", positions * h, 2);
        w.ones("transformer.h.0.ln_1.weight", h);
        w.zeros("transformer.h.0.ln_1.bias", h);
        w.random("transformer.h.0.attn.c_attn.weight", 3 * h * h, 3);
        w.random("transformer.h.0.attn.c_attn.bias", 3 * h, 4);
        w.random("transformer.h.0.attn.c_proj.weight", h * h, 5);
        w.random("transformer.h.0.attn.c_proj.bias", h, 6);
        w.ones("transformer.h.0.ln_2.weight", h);
        w.zeros("transformer.h.0.ln_2.bias", h);
        w.random("transformer.h.0.mlp.c_fc.weight", inter * h, 7);
        w.random("transformer.h.0.mlp.c_fc.bias", inter, 8);
        w.random("transformer.h.0.mlp.c_proj.weight", h * inter, 9);
        w.random("transformer.h.0.mlp.c_proj.bias", h, 10);
        w.ones("transformer.ln_f.weight", h);
        w.zeros("transformer.ln_f.bias", h);
        w
    }

    fn modernbert_config() -> ModelConfig {
        ModelConfig::from_hf_json(&json!({
            "architectures": ["ModernBertModel"],
            "model_type": "modernbert",
            "hidden_size": 8,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "intermediate_size": 6,
            "vocab_size": 11,
            "norm_eps": 1e-12,
            "norm_bias": false,
            "hidden_activation": "gelu",
            "global_rope_theta": 150000.0,
            "local_rope_theta": 160000.0,
            "global_attn_every_n_layers": 3,
            "local_attention": 4,
            "max_position_embeddings": 32768
        }))
        .expect("modernbert config")
    }

    /// 与官方 HF `ModernBertModel` safetensors 同名（默认裸名前缀，不含 `layers.0.attn_norm`）。
    fn modernbert_weights(config: &ModelConfig, with_bias: bool) -> MapWeights {
        let mut w = MapWeights::new();
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let q_dim = config.num_heads * config.resolved_head_dim().expect("head_dim");
        let vocab = config.vocab_size;
        let mut seed = 100u64;
        let mut next_seed = || {
            seed += 1;
            seed
        };

        w.random("embeddings.tok_embeddings.weight", vocab * h, next_seed());
        w.random("embeddings.norm.weight", h, next_seed());
        if with_bias {
            w.random("embeddings.norm.bias", h, next_seed());
        }
        for layer in 0..config.num_layers {
            let base = format!("layers.{layer}");
            if layer > 0 {
                w.random(&format!("{base}.attn_norm.weight"), h, next_seed());
                if with_bias {
                    w.random(&format!("{base}.attn_norm.bias"), h, next_seed());
                }
            }
            w.random(
                &format!("{base}.attn.Wqkv.weight"),
                3 * q_dim * h,
                next_seed(),
            );
            if with_bias {
                w.random(&format!("{base}.attn.Wqkv.bias"), 3 * q_dim, next_seed());
            }
            w.random(&format!("{base}.attn.Wo.weight"), h * q_dim, next_seed());
            if with_bias {
                w.random(&format!("{base}.attn.Wo.bias"), h, next_seed());
            }
            w.random(&format!("{base}.mlp_norm.weight"), h, next_seed());
            if with_bias {
                w.random(&format!("{base}.mlp_norm.bias"), h, next_seed());
            }
            w.random(&format!("{base}.mlp.Wi.weight"), 2 * inter * h, next_seed());
            if with_bias {
                w.random(&format!("{base}.mlp.Wi.bias"), 2 * inter, next_seed());
            }
            w.random(&format!("{base}.mlp.Wo.weight"), h * inter, next_seed());
            if with_bias {
                w.random(&format!("{base}.mlp.Wo.bias"), h, next_seed());
            }
        }
        w.random("final_norm.weight", h, next_seed());
        if with_bias {
            w.random("final_norm.bias", h, next_seed());
        }
        w
    }

    fn ref_erf(x: f64) -> f64 {
        let sign = if x >= 0.0 { 1.0 } else { -1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t;
        sign * (1.0 - poly * (-ax * ax).exp())
    }

    fn ref_act(x: f64, act: Activation) -> f64 {
        match act {
            Activation::Gelu => 0.5 * x * (1.0 + ref_erf(x / std::f64::consts::SQRT_2)),
            Activation::GeluTanh => {
                let c = (2.0 / std::f64::consts::PI).sqrt();
                0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
            }
            Activation::Silu => x / (1.0 + (-x).exp()),
        }
    }

    fn ref_linear(
        x: &[f64],
        rows: usize,
        in_dim: usize,
        w: &[f32],
        b: Option<&[f32]>,
        out_dim: usize,
    ) -> Vec<f64> {
        assert_eq!(x.len(), rows * in_dim);
        assert_eq!(w.len(), out_dim * in_dim);
        let mut out = vec![0.0f64; rows * out_dim];
        for r in 0..rows {
            for o in 0..out_dim {
                let mut acc = b.map_or(0.0, |bv| bv[o] as f64);
                for i in 0..in_dim {
                    acc += x[r * in_dim + i] * w[o * in_dim + i] as f64;
                }
                out[r * out_dim + o] = acc;
            }
        }
        out
    }

    fn ref_layer_norm(x: &[f64], dim: usize, w: &[f32], b: Option<&[f32]>, eps: f64) -> Vec<f64> {
        let mut out = x.to_vec();
        for row in out.chunks_mut(dim) {
            let mean = row.iter().sum::<f64>() / dim as f64;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / dim as f64;
            let inv = 1.0 / (var + eps).sqrt();
            for (j, v) in row.iter_mut().enumerate() {
                let bias = b.map_or(0.0, |bv| bv[j] as f64);
                *v = (*v - mean) * inv * w[j] as f64 + bias;
            }
        }
        out
    }

    fn ref_rope(row: &mut [f64], pos: usize, heads: usize, head_dim: usize, theta: f32) {
        let half = head_dim / 2;
        for h in 0..heads {
            let base = h * head_dim;
            for j in 0..half {
                let inv_freq = (theta as f64).powf(-(2.0 * j as f64) / head_dim as f64);
                let angle = pos as f64 * inv_freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = row[base + j];
                let x1 = row[base + j + half];
                row[base + j] = x0 * cos - x1 * sin;
                row[base + j + half] = x1 * cos + x0 * sin;
            }
        }
    }

    /// 纯标量参考：按 HF `modeling_modernbert.py` 的 ModernBertModel 前向语义独立计算。
    fn ref_modernbert(
        config: &ModelConfig,
        weights: &MapWeights,
        tokens: &[u32],
        key_mask: Option<&[f32]>,
    ) -> Vec<f32> {
        let seq = tokens.len();
        let hidden = config.hidden_size;
        let heads = config.num_heads;
        let head_dim = config.resolved_head_dim().expect("head_dim");
        let q_dim = heads * head_dim;
        let inter = config.intermediate_size;
        let eps = config.layer_norm_eps as f64;
        let act = parse_activation(&config.activation).expect("activation");
        let get = |name: &str| {
            weights
                .map
                .get(name)
                .map(Vec::as_slice)
                .unwrap_or_else(|| panic!("missing fixture tensor {name}"))
        };
        let get_opt = |name: &str| weights.map.get(name).map(Vec::as_slice);

        let tok = get("embeddings.tok_embeddings.weight");
        let mut h = vec![0.0f64; seq * hidden];
        for (t, token) in tokens.iter().enumerate() {
            for j in 0..hidden {
                h[t * hidden + j] = tok[*token as usize * hidden + j] as f64;
            }
        }
        h = ref_layer_norm(
            &h,
            hidden,
            get("embeddings.norm.weight"),
            get_opt("embeddings.norm.bias"),
            eps,
        );

        for layer in 0..config.num_layers {
            let base = format!("layers.{layer}");
            let attn_in = if layer == 0 {
                h.clone()
            } else {
                ref_layer_norm(
                    &h,
                    hidden,
                    get(&format!("{base}.attn_norm.weight")),
                    get_opt(&format!("{base}.attn_norm.bias")),
                    eps,
                )
            };

            let qkv = ref_linear(
                &attn_in,
                seq,
                hidden,
                get(&format!("{base}.attn.Wqkv.weight")),
                get_opt(&format!("{base}.attn.Wqkv.bias")),
                3 * q_dim,
            );
            let mut q = vec![0.0f64; seq * q_dim];
            let mut k = vec![0.0f64; seq * q_dim];
            let mut v = vec![0.0f64; seq * q_dim];
            for t in 0..seq {
                for d in 0..q_dim {
                    q[t * q_dim + d] = qkv[t * 3 * q_dim + d];
                    k[t * q_dim + d] = qkv[t * 3 * q_dim + q_dim + d];
                    v[t * q_dim + d] = qkv[t * 3 * q_dim + 2 * q_dim + d];
                }
            }
            let is_global = layer % config.global_attn_every_n_layers == 0;
            let theta = if is_global {
                config.global_rope_theta
            } else {
                config.local_rope_theta
            };
            for t in 0..seq {
                ref_rope(
                    &mut q[t * q_dim..(t + 1) * q_dim],
                    t,
                    heads,
                    head_dim,
                    theta,
                );
                ref_rope(
                    &mut k[t * q_dim..(t + 1) * q_dim],
                    t,
                    heads,
                    head_dim,
                    theta,
                );
            }

            let half_window = config.local_attention / 2;
            let scale = 1.0 / (head_dim as f64).sqrt();
            let mut context = vec![0.0f64; seq * q_dim];
            for hd in 0..heads {
                for i in 0..seq {
                    let mut scores = vec![f64::NEG_INFINITY; seq];
                    let mut max_score = f64::NEG_INFINITY;
                    for p in 0..seq {
                        let allowed = (is_global || i.abs_diff(p) <= half_window)
                            && key_mask.is_none_or(|m| m[p] > 0.0);
                        if allowed {
                            let mut dot = 0.0;
                            for d in 0..head_dim {
                                dot += q[i * q_dim + hd * head_dim + d]
                                    * k[p * q_dim + hd * head_dim + d];
                            }
                            let s = dot * scale;
                            scores[p] = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }
                    }
                    assert!(max_score.is_finite(), "reference row has no allowed key");
                    let mut sum = 0.0;
                    for s in scores.iter_mut() {
                        if s.is_finite() {
                            *s = (*s - max_score).exp();
                            sum += *s;
                        } else {
                            *s = 0.0;
                        }
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0;
                        for p in 0..seq {
                            acc += scores[p] * v[p * q_dim + hd * head_dim + d];
                        }
                        context[i * q_dim + hd * head_dim + d] = acc / sum;
                    }
                }
            }

            let proj = ref_linear(
                &context,
                seq,
                q_dim,
                get(&format!("{base}.attn.Wo.weight")),
                get_opt(&format!("{base}.attn.Wo.bias")),
                hidden,
            );
            for (hv, pv) in h.iter_mut().zip(proj.iter()) {
                *hv += *pv;
            }

            let mlp_in = ref_layer_norm(
                &h,
                hidden,
                get(&format!("{base}.mlp_norm.weight")),
                get_opt(&format!("{base}.mlp_norm.bias")),
                eps,
            );
            let wi = ref_linear(
                &mlp_in,
                seq,
                hidden,
                get(&format!("{base}.mlp.Wi.weight")),
                get_opt(&format!("{base}.mlp.Wi.bias")),
                2 * inter,
            );
            let mut gated = vec![0.0f64; seq * inter];
            for r in 0..seq {
                for c in 0..inter {
                    let input = wi[r * 2 * inter + c];
                    let gate = wi[r * 2 * inter + inter + c];
                    gated[r * inter + c] = ref_act(input, act) * gate;
                }
            }
            let down = ref_linear(
                &gated,
                seq,
                inter,
                get(&format!("{base}.mlp.Wo.weight")),
                get_opt(&format!("{base}.mlp.Wo.bias")),
                hidden,
            );
            for (hv, dv) in h.iter_mut().zip(down.iter()) {
                *hv += *dv;
            }
        }
        let h = ref_layer_norm(
            &h,
            hidden,
            get("final_norm.weight"),
            get_opt("final_norm.bias"),
            eps,
        );
        h.into_iter().map(|v| v as f32).collect()
    }

    fn bert_config() -> ModelConfig {
        ModelConfig::from_hf_json(&json!({
            "architectures": ["BertModel"],
            "model_type": "bert",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "vocab_size": 11,
            "layer_norm_eps": 1e-12,
            "max_position_embeddings": 16,
            "hidden_act": "gelu"
        }))
        .expect("bert config")
    }

    fn bert_weights() -> MapWeights {
        let mut w = MapWeights::new();
        let h = 8usize;
        let inter = 16usize;
        let vocab = 11usize;
        let max_pos = 16usize;
        w.random("bert.embeddings.word_embeddings.weight", vocab * h, 21);
        w.random(
            "bert.embeddings.position_embeddings.weight",
            max_pos * h,
            22,
        );
        w.random("bert.embeddings.token_type_embeddings.weight", 2 * h, 23);
        w.ones("bert.embeddings.LayerNorm.weight", h);
        w.zeros("bert.embeddings.LayerNorm.bias", h);
        let base = "bert.encoder.layer.0";
        let specs: [(&str, usize, usize, u64); 6] = [
            ("attention.self.query", h, h, 24),
            ("attention.self.key", h, h, 25),
            ("attention.self.value", h, h, 26),
            ("attention.output.dense", h, h, 27),
            ("intermediate.dense", inter, h, 28),
            ("output.dense", h, inter, 29),
        ];
        for (suffix, out_dim, in_dim, seed) in specs {
            w.random(&format!("{base}.{suffix}.weight"), out_dim * in_dim, seed);
            w.random(&format!("{base}.{suffix}.bias"), out_dim, seed + 100);
        }
        w.ones(&format!("{base}.attention.output.LayerNorm.weight"), h);
        w.zeros(&format!("{base}.attention.output.LayerNorm.bias"), h);
        w.ones(&format!("{base}.output.LayerNorm.weight"), h);
        w.zeros(&format!("{base}.output.LayerNorm.bias"), h);
        w
    }

    fn assert_finite(values: &[f32], label: &str) {
        for (i, v) in values.iter().enumerate() {
            assert!(v.is_finite(), "{label}: non-finite value {v} at index {i}");
        }
    }

    #[test]
    fn model_config_parses_gpt2_and_bert_aliases() {
        let gpt2 = gpt2_config();
        assert_eq!(gpt2.arch, Arch::Gpt2);
        assert_eq!(gpt2.hidden_size, 8);
        assert_eq!(gpt2.num_layers, 1);
        assert_eq!(gpt2.num_heads, 2);
        assert_eq!(gpt2.num_kv_heads, 2);
        assert_eq!(gpt2.intermediate_size, 16);
        assert_eq!(gpt2.vocab_size, 11);
        assert_eq!(gpt2.max_position_embeddings, 8);
        assert!((gpt2.layer_norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(gpt2.activation, "gelu_new");
        assert_eq!(gpt2.resolved_head_dim().expect("head_dim"), 4);

        // gpt2 缺省 n_inner -> 4 * hidden；缺省 activation -> gelu_new；缺省 max_pos -> 1024
        let minimal = ModelConfig::from_hf_json(&json!({
            "model_type": "gpt2",
            "n_embd": 16,
            "n_layer": 2,
            "n_head": 4,
            "vocab_size": 100,
            "n_inner": null
        }))
        .expect("minimal gpt2");
        assert_eq!(minimal.intermediate_size, 64);
        assert_eq!(minimal.activation, "gelu_new");
        assert_eq!(minimal.max_position_embeddings, 1024);
        assert_eq!(minimal.layer_norm_eps, 1e-5);

        let bert = bert_config();
        assert_eq!(bert.arch, Arch::Bert);
        assert_eq!(bert.num_kv_heads, 2);
        assert_eq!(bert.activation, "gelu");
        assert_eq!(bert.intermediate_size, 16);
    }

    #[test]
    fn model_config_parses_modernbert() {
        let cfg = modernbert_config();
        assert_eq!(cfg.arch, Arch::ModernBert);
        assert_eq!(cfg.hidden_size, 8);
        assert_eq!(cfg.num_layers, 4);
        assert_eq!(cfg.num_heads, 2);
        assert_eq!(cfg.num_kv_heads, 2);
        assert_eq!(cfg.intermediate_size, 6);
        assert_eq!(cfg.vocab_size, 11);
        assert!((cfg.layer_norm_eps - 1e-12).abs() < 1e-20);
        assert_eq!(cfg.activation, "gelu");
        assert!((cfg.global_rope_theta - 150_000.0).abs() < 1e-3);
        assert!((cfg.local_rope_theta - 160_000.0).abs() < 1e-3);
        assert_eq!(cfg.global_attn_every_n_layers, 3);
        assert_eq!(cfg.local_attention, 4);
        assert_eq!(cfg.max_position_embeddings, 32768);
        assert!(!cfg.norm_bias);
        assert_eq!(cfg.resolved_head_dim().expect("head_dim"), 4);

        // 缺省值：norm_eps=1e-5、hidden_activation=gelu、global_rope_theta=160000、
        // local_rope_theta=10000、global_attn_every_n_layers=3、local_attention=128、max_pos=8192
        let minimal = ModelConfig::from_hf_json(&json!({
            "model_type": "modernbert",
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "vocab_size": 50
        }))
        .expect("minimal modernbert");
        assert_eq!(minimal.arch, Arch::ModernBert);
        assert!((minimal.layer_norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(minimal.activation, "gelu");
        assert!((minimal.global_rope_theta - 160_000.0).abs() < 1e-3);
        assert!((minimal.local_rope_theta - 10_000.0).abs() < 1e-3);
        assert_eq!(minimal.global_attn_every_n_layers, 3);
        assert_eq!(minimal.local_attention, 128);
        assert_eq!(minimal.max_position_embeddings, 8192);
        assert!(!minimal.norm_bias);

        // local_rope_theta 为 null 时取 global；global_rope_theta 可用 rope_theta 别名
        let null_local = ModelConfig::from_hf_json(&json!({
            "architectures": ["ModernBertModel"],
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "vocab_size": 50,
            "rope_theta": 42000.0,
            "local_rope_theta": null
        }))
        .expect("null local_rope_theta");
        assert_eq!(null_local.arch, Arch::ModernBert);
        assert!((null_local.global_rope_theta - 42_000.0).abs() < 1e-3);
        assert!((null_local.local_rope_theta - 42_000.0).abs() < 1e-3);

        // arch_from_name 大小写不敏感识别 modernbert / granite-embedding，显式 head_dim 优先
        let by_name = ModelConfig::from_hf_json(&json!({
            "model_type": "Granite-Embedding",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "head_dim": 6,
            "intermediate_size": 32,
            "vocab_size": 50
        }))
        .expect("granite-embedding model_type");
        assert_eq!(by_name.arch, Arch::ModernBert);
        assert_eq!(by_name.head_dim, Some(6));
        assert_eq!(by_name.resolved_head_dim().expect("explicit head_dim"), 6);
        assert_eq!(
            arch_from_name("ModernBertForMaskedLM"),
            Some(Arch::ModernBert)
        );
        assert_eq!(arch_from_name("GPT2LMHeadModel"), Some(Arch::Gpt2));
        assert_eq!(arch_from_name("BertModel"), Some(Arch::Bert));
        assert_eq!(arch_from_name("LlamaForCausalLM"), None);
        assert_eq!(arch_from_name("GemmaForCausalLM"), None);
    }

    #[test]
    fn model_config_rejects_invalid_or_unsupported() {
        // 不支持的架构
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "falcon",
            "architectures": ["FalconForCausalLM"],
            "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
            "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("unsupported arch");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("unsupported model architecture"));

        // 非目标架构（llama / gemma / gemma2 / granite decoder）一律启动失败
        for mt in [
            "llama",
            "gemma",
            "gemma2",
            "LlamaForCausalLM",
            "GemmaForCausalLM",
            "granite",
        ] {
            let err = ModelConfig::from_hf_json(&json!({
                "model_type": mt,
                "architectures": [mt],
                "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
                "intermediate_size": 16, "vocab_size": 10
            }))
            .expect_err("non-target architecture must be rejected");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
            assert!(err.message.contains("unsupported model architecture"));
        }

        // 缺 hidden_size（用受支持架构隔离被测校验分支）
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "gpt2", "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("missing hidden_size");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // hidden_size 不能被头数整除
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "gpt2", "hidden_size": 10, "num_hidden_layers": 1,
            "num_attention_heads": 4, "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("not divisible");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // num_kv_heads 不整除 num_heads
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "gpt2", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 3,
            "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("gqa mismatch");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // 不支持的激活函数
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "gpt2", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 16, "vocab_size": 10,
            "hidden_act": "relu6"
        }))
        .expect_err("unsupported activation");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // 非正 eps
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "bert", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 16, "vocab_size": 10,
            "layer_norm_eps": 0.0
        }))
        .expect_err("zero eps");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // ModernBERT 专属配置非法值 fail-closed
        for extra in [
            json!({"norm_eps": 0.0}),
            json!({"global_rope_theta": 0.0}),
            json!({"local_rope_theta": -1.0}),
            json!({"global_attn_every_n_layers": 0}),
            json!({"local_attention": 0}),
            json!({"hidden_activation": "relu6"}),
        ] {
            let mut obj = json!({
                "model_type": "modernbert", "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 2, "intermediate_size": 16, "vocab_size": 10
            });
            for (k, v) in extra.as_object().expect("object") {
                obj[k.as_str()] = v.clone();
            }
            let err = ModelConfig::from_hf_json(&obj)
                .expect_err("invalid modernbert field must be rejected");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
    }

    #[test]
    fn forward_gpt2_tiny_model_is_finite_and_deterministic() {
        let config = gpt2_config();
        let weights = gpt2_weights();
        let tokens = [1u32, 4, 7, 2];
        let backend = backend();
        let h1 = forward(&config, &weights, &tokens, &backend).expect("gpt2 forward");
        assert_eq!(h1.len(), tokens.len() * config.hidden_size);
        assert_finite(&h1, "gpt2 hidden");
        let h2 = forward(&config, &weights, &tokens, &backend).expect("gpt2 forward repeat");
        assert_eq!(h1, h2, "gpt2 forward must be deterministic");
        // 因果性：改变最后一个 token 不影响前面位置（gpt2 无绝对位置时第 0 行必然一致）
        let mut changed = tokens;
        changed[3] = 9;
        let h3 = forward(&config, &weights, &changed, &backend).expect("gpt2 forward changed");
        for i in 0..3 * config.hidden_size {
            assert!(
                (h1[i] - h3[i]).abs() < 1e-5,
                "causal leak at index {i}: {} vs {}",
                h1[i],
                h3[i]
            );
        }
        let tail_changed = (0..config.hidden_size).any(|d| {
            (h1[3 * config.hidden_size + d] - h3[3 * config.hidden_size + d]).abs() > 1e-6
        });
        assert!(tail_changed, "last row should change with last token");
        // pool + project 契约
        let pooled = masked_mean_pool(
            &h1,
            tokens.len(),
            config.hidden_size,
            Some(&[1.0, 1.0, 1.0, 0.0]),
        );
        assert_eq!(pooled.len(), config.hidden_size);
        assert_finite(&pooled, "gpt2 pooled");
        let projected = project_features(&pooled, 12);
        assert_eq!(projected.len(), 12);
        assert_eq!(&projected[8..], &[0.0, 0.0, 0.0, 0.0]);
        let truncated = project_features(&pooled, 4);
        assert_eq!(truncated, pooled[0..4].to_vec());
    }

    #[test]
    fn forward_modernbert_matches_scalar_reference() {
        let backend = backend();
        let tokens = [2u32, 5, 8, 1, 9, 3];
        let mask = [1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0];

        // 配置 A：norm_bias=false、无线性 bias（与 Granite R2 一致），4 层（0/3 全局，1/2 局部滑窗，
        // local_attention=4 → 半窗 2，seq=6 时局部窗口确实裁剪远端 key）。
        let cfg_a = ModelConfig::from_hf_json(&json!({
            "model_type": "modernbert",
            "hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 2,
            "intermediate_size": 6, "vocab_size": 11,
            "norm_eps": 1e-5, "norm_bias": false, "hidden_activation": "gelu",
            "global_rope_theta": 50000.0, "local_rope_theta": 10000.0,
            "global_attn_every_n_layers": 3, "local_attention": 4
        }))
        .expect("config A");
        let w_a = modernbert_weights(&cfg_a, false);
        assert!(!w_a.map.contains_key("layers.0.attn_norm.weight"));

        let out = forward(&cfg_a, &w_a, &tokens, &backend).expect("forward A");
        assert_eq!(out.len(), tokens.len() * cfg_a.hidden_size);
        assert_finite(&out, "modernbert A hidden");
        let expected = ref_modernbert(&cfg_a, &w_a, &tokens, None);
        for (i, (a, b)) in out.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "A mismatch at {i}: {a} vs {b}");
        }

        let masked = forward_with_mask(&cfg_a, &w_a, &tokens, Some(&mask), &backend)
            .expect("masked forward A");
        let expected_masked = ref_modernbert(&cfg_a, &w_a, &tokens, Some(&mask));
        for (i, (a, b)) in masked.iter().zip(expected_masked.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "masked A mismatch at {i}: {a} vs {b}");
        }

        // 配置 B：norm_bias=true 且所有 linear bias 存在，silu(SwiGLU) 分支，model. 前缀权重。
        let cfg_b = ModelConfig::from_hf_json(&json!({
            "model_type": "modernbert",
            "hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 2,
            "intermediate_size": 6, "vocab_size": 11,
            "norm_eps": 1e-5, "norm_bias": true, "hidden_activation": "silu",
            "global_rope_theta": 32000.0, "local_rope_theta": 8000.0,
            "global_attn_every_n_layers": 2, "local_attention": 4
        }))
        .expect("config B");
        let bare_b = modernbert_weights(&cfg_b, true);
        let mut prefixed_b = MapWeights::new();
        for (k, v) in &bare_b.map {
            prefixed_b.map.insert(format!("model.{k}"), v.clone());
        }
        let out_b = forward(&cfg_b, &prefixed_b, &tokens, &backend).expect("forward B");
        assert_finite(&out_b, "modernbert B hidden");
        let expected_b = ref_modernbert(&cfg_b, &bare_b, &tokens, None);
        for (i, (a, b)) in out_b.iter().zip(expected_b.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "B mismatch at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn forward_modernbert_bidirectional_layer0_identity_and_padding_mask() {
        let backend = backend();
        // num_layers=1 → 仅第 0 层（全局层，attn_norm Identity，checkpoint 无 attn_norm.0 权重）。
        let single = ModelConfig::from_hf_json(&json!({
            "model_type": "modernbert",
            "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
            "intermediate_size": 6, "vocab_size": 11,
            "local_attention": 2
        }))
        .expect("single layer config");
        let w_single = modernbert_weights(&single, false);
        let tokens = [2u32, 5, 8];
        let mut changed = tokens;
        changed[2] = 9;
        let h = forward(&single, &w_single, &tokens, &backend).expect("forward single");
        let h_changed = forward(&single, &w_single, &changed, &backend).expect("forward changed");
        assert_finite(&h, "modernbert single hidden");
        let first_row_changed = (0..single.hidden_size).any(|d| (h[d] - h_changed[d]).abs() > 1e-6);
        assert!(
            first_row_changed,
            "modernbert global layer must be bidirectional"
        );
        let h_repeat = forward(&single, &w_single, &tokens, &backend).expect("repeat");
        assert_eq!(h, h_repeat, "modernbert forward must be deterministic");

        // 多层（全局 + 局部滑窗）叠加 key padding mask：真实 token 隐藏态与未 padding 一致。
        for config in [modernbert_config(), single] {
            let weights = modernbert_weights(&config, false);
            let real = [1u32, 3, 6];
            let mut padded = real.to_vec();
            padded.extend_from_slice(&[0, 0, 0]);
            let key_mask = [1.0f32, 1.0, 1.0, 0.0, 0.0, 0.0];
            let solo = forward(&config, &weights, &real, &backend).expect("unpadded");
            let masked = forward_with_mask(&config, &weights, &padded, Some(&key_mask), &backend)
                .expect("masked padded");
            let no_mask = forward(&config, &weights, &padded, &backend).expect("unmasked padded");
            let mut max_mask_diff = 0.0f32;
            for i in 0..solo.len() {
                max_mask_diff = max_mask_diff.max((masked[i] - solo[i]).abs());
            }
            let max_unmasked_diff = solo
                .iter()
                .zip(no_mask.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_mask_diff < 1e-5,
                "{:?}: masked padding must not change real hidden states: diff={max_mask_diff}",
                config.arch
            );
            assert!(
                max_unmasked_diff > 1e-4,
                "{:?}: fixture sanity: unmasked padding must perturb states: {max_unmasked_diff}",
                config.arch
            );
            let err = forward_with_mask(&config, &weights, &padded, Some(&key_mask[..2]), &backend)
                .expect_err("short key mask rejected");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
    }

    #[test]
    fn sliding_window_attention_masks_distant_and_padded_keys() {
        let backend = backend();
        let (seq, heads, head_dim) = (5usize, 2usize, 4usize);
        let stride = heads * head_dim;
        let q: Vec<f32> = (0..seq * stride)
            .map(|i| ((i as f32) * 0.31).sin())
            .collect();
        let k: Vec<f32> = (0..seq * stride)
            .map(|i| ((i as f32) * 0.17).cos())
            .collect();
        let v: Vec<f32> = (0..seq * stride)
            .map(|i| ((i as f32) * 0.23).sin())
            .collect();
        let scale = 1.0 / (head_dim as f32).sqrt();

        // half_window=1：query 0 只能看 key {0,1}；扰动远端 key {3,4} 不影响第 0 行。
        let mut k2 = k.clone();
        let mut v2 = v.clone();
        for j in 3..seq {
            for d in 0..stride {
                k2[j * stride + d] += 5.0;
                v2[j * stride + d] -= 3.0;
            }
        }
        let out1 =
            sliding_window_attention(&backend, &q, &k, &v, seq, heads, head_dim, 1, scale, None)
                .expect("windowed 1");
        let out2 =
            sliding_window_attention(&backend, &q, &k2, &v2, seq, heads, head_dim, 1, scale, None)
                .expect("windowed 2");
        for i in 0..stride {
            assert!((out1[i] - out2[i]).abs() < 1e-6, "window leak at {i}");
        }

        // half_window >= seq 时局部窗口退化为全局双向，应与 attention_masked 一致。
        let key_mask = [1.0f32, 1.0, 0.0, 1.0, 1.0];
        let local_full = sliding_window_attention(
            &backend,
            &q,
            &k,
            &v,
            seq,
            heads,
            head_dim,
            seq,
            scale,
            Some(&key_mask),
        )
        .expect("local full window");
        let global_full = backend
            .attention_masked(
                &q,
                &k,
                &v,
                seq,
                seq,
                heads,
                heads,
                head_dim,
                false,
                scale,
                Some(&key_mask),
            )
            .expect("attention_masked global");
        for (i, (a, b)) in local_full.iter().zip(global_full.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "full-window mismatch at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn forward_modernbert_rejects_bad_config_and_weights() {
        let backend = backend();
        let tokens = [1u32, 2, 3];

        // 奇数 head_dim 在调用 RoPE 前 fail-closed（不 panic）。
        let odd_cfg = ModelConfig::from_hf_json(&json!({
            "model_type": "modernbert",
            "hidden_size": 12, "num_hidden_layers": 1, "num_attention_heads": 4,
            "head_dim": 3, "intermediate_size": 8, "vocab_size": 11
        }))
        .expect("odd head_dim config parses but graph rejects");
        let err = forward(&odd_cfg, &MapWeights::new(), &tokens, &backend)
            .expect_err("odd head_dim rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("head_dim"), "msg={}", err.message);

        // 手工构造 config.global_attn_every_n_layers=0 时返回 Err 而非取模 panic。
        let mut zero_every = modernbert_config();
        zero_every.global_attn_every_n_layers = 0;
        let err = forward(&zero_every, &MapWeights::new(), &tokens, &backend)
            .expect_err("zero global_attn_every_n_layers rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // norm_bias=true 但缺 norm bias 张量 → fail-closed。
        let cfg_bias = ModelConfig::from_hf_json(&json!({
            "model_type": "modernbert",
            "hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 2,
            "intermediate_size": 6, "vocab_size": 11, "norm_bias": true
        }))
        .expect("norm_bias config");
        let no_bias_w = modernbert_weights(&cfg_bias, false);
        let err = forward(&cfg_bias, &no_bias_w, &tokens, &backend)
            .expect_err("missing norm bias rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // 缺失权重与错误形状。
        let cfg = modernbert_config();
        let full_w = modernbert_weights(&cfg, false);

        let mut missing_final = MapWeights {
            map: full_w.map.clone(),
        };
        missing_final.map.remove("final_norm.weight");
        assert_eq!(
            forward(&cfg, &missing_final, &tokens, &backend)
                .expect_err("missing final_norm")
                .code,
            ErrorCode::RequestInvalid
        );

        let mut missing_ln1 = MapWeights {
            map: full_w.map.clone(),
        };
        missing_ln1.map.remove("layers.1.attn_norm.weight");
        assert_eq!(
            forward(&cfg, &missing_ln1, &tokens, &backend)
                .expect_err("layer>0 requires attn_norm")
                .code,
            ErrorCode::RequestInvalid
        );

        let mut bad_wi = MapWeights {
            map: full_w.map.clone(),
        };
        bad_wi
            .map
            .insert("layers.0.mlp.Wi.weight".to_string(), vec![0.1; 6 * 8]);
        assert_eq!(
            forward(&cfg, &bad_wi, &tokens, &backend)
                .expect_err("Wi must be 2*inter rows")
                .code,
            ErrorCode::RequestInvalid
        );

        let mut bad_qkv = MapWeights {
            map: full_w.map.clone(),
        };
        bad_qkv
            .map
            .insert("layers.0.attn.Wqkv.weight".to_string(), vec![0.1; 8 * 8]);
        assert_eq!(
            forward(&cfg, &bad_qkv, &tokens, &backend)
                .expect_err("Wqkv must be 3*hidden rows")
                .code,
            ErrorCode::RequestInvalid
        );
    }

    #[test]
    fn forward_bert_is_bidirectional_and_finite() {
        let config = bert_config();
        let weights = bert_weights();
        let tokens = [1u32, 3, 6];
        let mut changed = tokens;
        changed[2] = 9;
        let backend = backend();
        let h = forward(&config, &weights, &tokens, &backend).expect("bert forward");
        assert_eq!(h.len(), tokens.len() * config.hidden_size);
        assert_finite(&h, "bert hidden");
        let h_changed = forward(&config, &weights, &changed, &backend).expect("bert changed");
        // 双向 attention：最后一个 token 的变化会影响第 0 行。
        let first_row_changed = (0..config.hidden_size).any(|d| (h[d] - h_changed[d]).abs() > 1e-6);
        assert!(first_row_changed, "bert must attend bidirectionally");
        let h_repeat = forward(&config, &weights, &tokens, &backend).expect("repeat");
        assert_eq!(h, h_repeat);
    }

    #[test]
    fn bert_key_padding_mask_isolates_padded_keys() {
        let config = bert_config();
        let weights = bert_weights();
        let backend = backend();
        let real = [1u32, 3, 6];
        let mut padded = real.to_vec();
        padded.extend_from_slice(&[0, 0, 0]);
        let mask = [1.0f32, 1.0, 1.0, 0.0, 0.0, 0.0];
        let solo = forward(&config, &weights, &real, &backend).expect("unpadded");
        let masked = forward_with_mask(&config, &weights, &padded, Some(&mask), &backend)
            .expect("masked padded");
        let no_mask = forward(&config, &weights, &padded, &backend).expect("unmasked padded");
        assert_eq!(masked.len(), padded.len() * config.hidden_size);
        let mask_row = &mask[..];
        let mask_solo_f = [1.0f32, 1.0, 1.0];
        let pooled_masked = masked_mean_pool(&masked, 6, config.hidden_size, Some(mask_row));
        let pooled_solo = masked_mean_pool(&solo, 3, config.hidden_size, Some(&mask_solo_f));
        for i in 0..config.hidden_size {
            assert!(
                (pooled_masked[i] - pooled_solo[i]).abs() < 1e-5,
                "pooled masked feature must equal unpooled feature at {i}"
            );
        }
        let mut max_mask_diff = 0.0f32;
        let mut max_unmasked_diff = 0.0f32;
        for i in 0..solo.len() {
            max_mask_diff = max_mask_diff.max((masked[i] - solo[i]).abs());
            max_unmasked_diff = max_unmasked_diff.max((no_mask[i] - solo[i]).abs());
        }
        assert!(
            max_mask_diff < 1e-5,
            "masked BERT padding must not change real token hidden states: diff={max_mask_diff}"
        );
        assert!(
            max_unmasked_diff > 1e-3,
            "fixture sanity: unmasked padding must demonstrably perturb BERT states: diff={max_unmasked_diff}"
        );
        let err = forward_with_mask(&config, &weights, &padded, Some(&mask[..2]), &backend)
            .expect_err("short key mask rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn forward_rejects_bad_tokens_and_missing_weights() {
        let config = gpt2_config();
        let weights = gpt2_weights();
        let backend = backend();
        let err = forward(&config, &weights, &[], &backend).expect_err("empty tokens");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let err = forward(&config, &weights, &[1, 11], &backend).expect_err("token out of vocab");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("out of range"));
        // 超长序列（max_position_embeddings = 8）
        let long: Vec<u32> = vec![1; 9];
        let err = forward(&config, &weights, &long, &backend).expect_err("too long");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // 缺失权重
        let mut partial = MapWeights::new();
        partial.random("transformer.wte.weight", 11 * 8, 1);
        partial.random("transformer.wpe.weight", 8 * 8, 2);
        let err = forward(&config, &partial, &[1], &backend).expect_err("missing weight");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("ln_1.weight"), "msg={}", err.message);

        // 形状不符
        let mut wrong = gpt2_weights();
        wrong
            .map
            .insert("transformer.h.0.ln_1.weight".to_string(), vec![1.0; 7]);
        let err = forward(&config, &wrong, &[1], &backend).expect_err("bad shape");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(
            err.message.contains("expected 8 elements"),
            "msg={}",
            err.message
        );

        // 内核能力声明
        assert!(backend.supports_device());
        assert!(backend.supports_dtype(DType::F32));
        assert!(backend.supports_dtype(DType::BF16));
        assert!(!backend.supports_dtype(DType::F16));
        assert_eq!(backend.name(), "cpu");
    }

    #[test]
    fn pool_and_project_helpers_follow_spec() {
        let hidden = vec![
            1.0f32, 2.0, 3.0, // token 0
            4.0, 5.0, 6.0, // token 1 (masked out)
            7.0, 8.0, 9.0, // token 2
        ];
        let pooled = masked_mean_pool(&hidden, 3, 3, Some(&[1.0, 0.0, 1.0]));
        assert_eq!(pooled, vec![4.0, 5.0, 6.0]);
        let pooled_all_zero = masked_mean_pool(&hidden, 3, 3, Some(&[0.0, 0.0, 0.0]));
        assert_eq!(pooled_all_zero, vec![0.0, 0.0, 0.0]);
        let pooled_unmasked = masked_mean_pool(&hidden, 3, 3, None);
        assert_eq!(pooled_unmasked, vec![4.0, 5.0, 6.0]);

        assert_eq!(project_features(&[1.0, 2.0], 4), vec![1.0, 2.0, 0.0, 0.0]);
        assert_eq!(project_features(&[1.0, 2.0, 3.0], 2), vec![1.0, 2.0]);
        assert_eq!(project_features(&[1.0, 2.0], 2), vec![1.0, 2.0]);
    }
}
