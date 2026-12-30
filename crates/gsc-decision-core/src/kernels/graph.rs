//! 模型图执行：HF `config.json` 解析、gpt2 / llama / gemma / bert 前向、pool 与投影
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
    /// Llama 类：因果 decoder，RMSNorm + SwiGLU + RoPE + GQA。
    Llama,
    /// Gemma 类：因果 decoder，RMSNorm + GeGLU（tanh 近似）+ RoPE + GQA + embedding 缩放。
    Gemma,
    /// BERT 类：encoder-only，双向 attention，LayerNorm + GELU + 绝对位置/段编码。
    Bert,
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
    /// RoPE theta（仅 llama/gemma 使用）。
    pub rope_theta: f32,
    /// 激活函数名（`gelu` / `gelu_new` / `gelu_pytorch_tanh` / `silu` 等）。
    pub activation: String,
    /// 最大位置数（绝对位置编码上限；llama/gemma 仅记录配置值）。
    pub max_position_embeddings: usize,
    /// 可选显式 head_dim（Gemma / Llama 3.x 等）；缺省为 `hidden_size / num_heads`。
    pub head_dim: Option<usize>,
}

impl ModelConfig {
    /// 解析 HF `config.json`（ALGO-MODEL-GRAPH、REQ-KERNEL-STACK-5-AC04）。
    ///
    /// 读取 `architectures` / `model_type`、`hidden_size`/`n_embd`、
    /// `num_hidden_layers`/`n_layer`、`num_attention_heads`/`n_head`、
    /// `num_key_value_heads`、`intermediate_size`/`n_inner`、
    /// `layer_norm_eps`/`layer_norm_epsilon`/`rms_norm_eps`、`rope_theta`、
    /// `hidden_act`/`activation_function`、`max_position_embeddings`/`n_positions`、
    /// `vocab_size`、`head_dim`。不支持的架构或关键字段非法/缺失报错。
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
            Arch::Llama | Arch::Gemma => 1e-6,
        };
        let layer_norm_eps = get_f32(
            value,
            &["layer_norm_eps", "layer_norm_epsilon", "rms_norm_eps"],
        )
        .unwrap_or(default_eps);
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
            Arch::Bert => "gelu",
            Arch::Llama => "silu",
            Arch::Gemma => "gelu_pytorch_tanh",
        };
        let activation = get_string(value, &["hidden_act", "activation_function"])
            .unwrap_or_else(|| default_activation.to_string());
        parse_activation(&activation)?;

        let default_max_pos = match arch {
            Arch::Gpt2 => 1024,
            Arch::Bert => 512,
            Arch::Llama | Arch::Gemma => 2048,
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
    if lower == "gemma2" || lower.starts_with("gemma2") {
        return None;
    }
    if lower == "gpt2" || lower.starts_with("gpt2") {
        return Some(Arch::Gpt2);
    }
    if lower == "llama" || lower.starts_with("llama") {
        return Some(Arch::Llama);
    }
    if lower == "gemma" || lower.starts_with("gemma") {
        return Some(Arch::Gemma);
    }
    if lower == "bert" || lower.starts_with("bert") {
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
/// 支持 gpt2（因果）、llama/gemma（RoPE + RMSNorm + SwiGLU/GeGLU + GQA，因果）、
/// bert（encoder-only 双向）。权重缺失/形状不符/序列超长/token 越界均报错（fail-closed）。
pub fn forward(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    forward_with_mask(config, weights, tokens, None, backend)
}

/// 带可选 key padding mask 的前向（BERT 双向编码传入 tokenizer `attention_mask`，
/// 使 padding 位置不作为 key 参与真实 token 的注意力，对齐 HF `BertModel` 语义；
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
        Arch::Llama | Arch::Gemma => forward_llama_like(config, weights, tokens, backend),
        Arch::Bert => forward_bert(config, weights, tokens, key_mask, backend),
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

fn forward_llama_like(
    config: &ModelConfig,
    weights: &dyn WeightSource,
    tokens: &[u32],
    backend: &dyn KernelBackend,
) -> Result<Vec<f32>, GscDecisionError> {
    let seq = tokens.len();
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let kv_heads = config.num_kv_heads;
    let head_dim = config.resolved_head_dim()?;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let inter = config.intermediate_size;
    let act = parse_activation(&config.activation)?;
    let prefixes: [&str; 2] = ["model.", ""];

    let embed_name = prefixed(&prefixes, "embed_tokens.weight");
    let embed = fetch(weights, &embed_name, "embed_tokens.weight")?;
    // Gemma 路径的 embedding 缩放：sqrt(hidden_size)（ALGO-MODEL-GRAPH）。
    let embed_scale = if config.arch == Arch::Gemma {
        (hidden as f32).sqrt()
    } else {
        1.0
    };
    let mut h = embed_tokens(
        backend,
        embed,
        config.vocab_size,
        hidden,
        tokens,
        embed_scale,
        "embed_tokens.weight",
    )?;

    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    for layer in 0..config.num_layers {
        let base = format!("layers.{layer}");
        let name = |suffix: &str| prefixed(&prefixes, &format!("{base}.{suffix}"));
        let full = |suffix: &str| format!("{base}.{suffix}");

        // pre-attention RMSNorm
        let input_norm = fetch(
            weights,
            &name("input_layernorm.weight"),
            &full("input_layernorm.weight"),
        )?;
        expect_len("input_layernorm.weight", input_norm.len(), hidden)?;
        let mut normed = h.clone();
        backend.rms_norm(&mut normed, seq, hidden, input_norm, config.layer_norm_eps)?;

        let q_w = fetch(
            weights,
            &name("self_attn.q_proj.weight"),
            &full("self_attn.q_proj.weight"),
        )?;
        let k_w = fetch(
            weights,
            &name("self_attn.k_proj.weight"),
            &full("self_attn.k_proj.weight"),
        )?;
        let v_w = fetch(
            weights,
            &name("self_attn.v_proj.weight"),
            &full("self_attn.v_proj.weight"),
        )?;
        let o_w = fetch(
            weights,
            &name("self_attn.o_proj.weight"),
            &full("self_attn.o_proj.weight"),
        )?;
        let q_b = fetch_opt(weights, &name("self_attn.q_proj.bias"));
        let k_b = fetch_opt(weights, &name("self_attn.k_proj.bias"));
        let v_b = fetch_opt(weights, &name("self_attn.v_proj.bias"));
        let o_b = fetch_opt(weights, &name("self_attn.o_proj.bias"));

        let mut q = linear_w(
            backend,
            &normed,
            seq,
            hidden,
            q_dim,
            q_w,
            q_b,
            &full("self_attn.q_proj.weight"),
        )?;
        let mut k = linear_w(
            backend,
            &normed,
            seq,
            hidden,
            kv_dim,
            k_w,
            k_b,
            &full("self_attn.k_proj.weight"),
        )?;
        let v = linear_w(
            backend,
            &normed,
            seq,
            hidden,
            kv_dim,
            v_w,
            v_b,
            &full("self_attn.v_proj.weight"),
        )?;

        for t in 0..seq {
            let q_row = &mut q[t * q_dim..(t + 1) * q_dim];
            backend.rope(q_row, t, heads, head_dim, config.rope_theta);
            let k_row = &mut k[t * kv_dim..(t + 1) * kv_dim];
            backend.rope(k_row, t, kv_heads, head_dim, config.rope_theta);
        }

        let attn = backend.attention(
            &q, &k, &v, seq, seq, heads, kv_heads, head_dim, true, attn_scale,
        )?;
        let o = linear_w(
            backend,
            &attn,
            seq,
            q_dim,
            hidden,
            o_w,
            o_b,
            &full("self_attn.o_proj.weight"),
        )?;
        backend.residual_add(&mut h, &o)?;

        // pre-MLP RMSNorm + SwiGLU / GeGLU
        let post_norm = fetch(
            weights,
            &name("post_attention_layernorm.weight"),
            &full("post_attention_layernorm.weight"),
        )?;
        expect_len("post_attention_layernorm.weight", post_norm.len(), hidden)?;
        let mut normed2 = h.clone();
        backend.rms_norm(&mut normed2, seq, hidden, post_norm, config.layer_norm_eps)?;

        let gate_w = fetch(
            weights,
            &name("mlp.gate_proj.weight"),
            &full("mlp.gate_proj.weight"),
        )?;
        let up_w = fetch(
            weights,
            &name("mlp.up_proj.weight"),
            &full("mlp.up_proj.weight"),
        )?;
        let down_w = fetch(
            weights,
            &name("mlp.down_proj.weight"),
            &full("mlp.down_proj.weight"),
        )?;
        let gate_b = fetch_opt(weights, &name("mlp.gate_proj.bias"));
        let up_b = fetch_opt(weights, &name("mlp.up_proj.bias"));
        let down_b = fetch_opt(weights, &name("mlp.down_proj.bias"));

        let mut gate = linear_w(
            backend,
            &normed2,
            seq,
            hidden,
            inter,
            gate_w,
            gate_b,
            &full("mlp.gate_proj.weight"),
        )?;
        let up = linear_w(
            backend,
            &normed2,
            seq,
            hidden,
            inter,
            up_w,
            up_b,
            &full("mlp.up_proj.weight"),
        )?;
        match act {
            Activation::Silu => backend.swiglu(&mut gate, &up)?,
            Activation::Gelu => backend.geglu(&mut gate, &up, false)?,
            Activation::GeluTanh => backend.geglu(&mut gate, &up, true)?,
        }
        let down = linear_w(
            backend,
            &gate,
            seq,
            inter,
            hidden,
            down_w,
            down_b,
            &full("mlp.down_proj.weight"),
        )?;
        backend.residual_add(&mut h, &down)?;
    }

    let norm = fetch(weights, &prefixed(&prefixes, "norm.weight"), "norm.weight")?;
    expect_len("norm.weight", norm.len(), hidden)?;
    backend.rms_norm(&mut h, seq, hidden, norm, config.layer_norm_eps)?;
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

    fn llama_config() -> ModelConfig {
        ModelConfig::from_hf_json(&json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 12,
            "vocab_size": 11,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "max_position_embeddings": 16
        }))
        .expect("llama config")
    }

    fn gemma_config() -> ModelConfig {
        ModelConfig::from_hf_json(&json!({
            "architectures": ["GemmaForCausalLM"],
            "model_type": "gemma",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 12,
            "vocab_size": 11,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "gelu_pytorch_tanh",
            "max_position_embeddings": 16
        }))
        .expect("gemma config")
    }

    fn llama_like_weights() -> MapWeights {
        let mut w = MapWeights::new();
        let h = 8usize;
        let q_dim = 8usize;
        let kv_dim = 4usize;
        let inter = 12usize;
        let vocab = 11usize;
        w.random("model.embed_tokens.weight", vocab * h, 11);
        w.ones("model.layers.0.input_layernorm.weight", h);
        w.random("model.layers.0.self_attn.q_proj.weight", q_dim * h, 12);
        w.random("model.layers.0.self_attn.k_proj.weight", kv_dim * h, 13);
        w.random("model.layers.0.self_attn.v_proj.weight", kv_dim * h, 14);
        w.random("model.layers.0.self_attn.o_proj.weight", h * q_dim, 15);
        w.ones("model.layers.0.post_attention_layernorm.weight", h);
        w.random("model.layers.0.mlp.gate_proj.weight", inter * h, 16);
        w.random("model.layers.0.mlp.up_proj.weight", inter * h, 17);
        w.random("model.layers.0.mlp.down_proj.weight", h * inter, 18);
        w.ones("model.norm.weight", h);
        w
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
    fn model_config_parses_llama_and_gemma() {
        let llama = llama_config();
        assert_eq!(llama.arch, Arch::Llama);
        assert_eq!(llama.num_heads, 2);
        assert_eq!(llama.num_kv_heads, 1);
        assert_eq!(llama.intermediate_size, 12);
        assert!((llama.layer_norm_eps - 1e-6).abs() < 1e-12);
        assert_eq!(llama.activation, "silu");
        assert_eq!(llama.resolved_head_dim().expect("head_dim"), 4);

        let gemma = gemma_config();
        assert_eq!(gemma.arch, Arch::Gemma);
        assert_eq!(gemma.head_dim, Some(4));
        assert_eq!(gemma.activation, "gelu_pytorch_tanh");
        assert_eq!(gemma.resolved_head_dim().expect("head_dim"), 4);

        // 架构仅由 architectures 决定（model_type 缺失）
        let by_arch = ModelConfig::from_hf_json(&json!({
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "vocab_size": 50
        }))
        .expect("architectures only");
        assert_eq!(by_arch.arch, Arch::Llama);
        assert_eq!(by_arch.num_kv_heads, 4);
        assert_eq!(by_arch.rope_theta, 10_000.0);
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

        // gemma2 不在支持范围
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "gemma2",
            "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
            "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("gemma2 unsupported");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // 缺 hidden_size
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "llama", "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("missing hidden_size");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // hidden_size 不能被头数整除
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "llama", "hidden_size": 10, "num_hidden_layers": 1,
            "num_attention_heads": 4, "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("not divisible");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // num_kv_heads 不整除 num_heads
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "llama", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 3,
            "intermediate_size": 16, "vocab_size": 10
        }))
        .expect_err("gqa mismatch");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        // 不支持的激活函数
        let err = ModelConfig::from_hf_json(&json!({
            "model_type": "llama", "hidden_size": 8, "num_hidden_layers": 1,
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
    fn forward_llama_and_gemma_are_causal_and_finite() {
        let backend = backend();
        let weights = llama_like_weights();
        let tokens = [2u32, 5, 8, 3];
        let mut changed = tokens;
        changed[3] = 10;

        for config in [llama_config(), gemma_config()] {
            let h = forward(&config, &weights, &tokens, &backend).expect("causal forward");
            assert_eq!(h.len(), tokens.len() * config.hidden_size);
            assert_finite(&h, "llama-like hidden");
            let h_changed =
                forward(&config, &weights, &changed, &backend).expect("causal forward changed");
            for i in 0..3 * config.hidden_size {
                assert!(
                    (h[i] - h_changed[i]).abs() < 1e-5,
                    "{:?}: causal leak at index {i}: {} vs {}",
                    config.arch,
                    h[i],
                    h_changed[i]
                );
            }
            let tail_changed = (0..config.hidden_size).any(|d| {
                (h[3 * config.hidden_size + d] - h_changed[3 * config.hidden_size + d]).abs() > 1e-7
            });
            assert!(
                tail_changed,
                "{:?}: last row must depend on last token",
                config.arch
            );
            let h_repeat = forward(&config, &weights, &tokens, &backend).expect("repeat");
            assert_eq!(h, h_repeat, "{:?}: deterministic", config.arch);
        }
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
