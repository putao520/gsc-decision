//! CLIP 视觉编码器（REQ-MEDIA-FUSION-3、REQ-ENC-TEXT-2、ALGO-POOL-PROJECT）。
//!
//! 行为对齐参考实现 `src/encoder/vision.py::ClipVisionEncoder`：
//! - 图像解码（PNG/JPEG/WebP）→ 校验 `max_bytes` 与 `max_pixels` → RGB8 → resize 到
//!   `image_size` 正方形 → `(pixel/255 - image_mean) / image_std` → NCHW f32；
//! - CLIP 视觉塔（自研前向，基于 [`CpuKernelBackend`]）：patch embedding（Conv2d 等价
//!   线性层）+ class token + position embedding，N 层 pre-LN Transformer encoder，
//!   末层 `post_layernorm` 作用于 class token（无 `post_layernorm` 时取序列 mean），
//!   可选 `visual_projection` 线性投影，最后按 `project_features` 截断/右补零到 `dim`；
//! - 视频特征：逐视频帧特征的 `0.5 * (mean + max)` 再 L2 归一化。

use std::fmt;
use std::path::Path;

use image::imageops::{self, FilterType};
use serde_json::Value;

use crate::error::{ErrorCode, GscDecisionError};
use crate::kernels::graph::project_features;
use crate::kernels::{CpuKernelBackend, KernelBackend, WeightSource};
use crate::media::{decode_image_rgb8, VisionEncoder};

use super::text::{resolve_model_dir, SafetensorsWeights};

const CLIP_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const FEATURE_DIM_MIN: usize = 1;
const FEATURE_DIM_MAX: usize = 8192;
const ENCODE_BATCH: usize = 16;

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn media_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::MediaInvalid, message)
}

/// CLIP 视觉塔与像素预处理配置。
#[derive(Clone, Debug)]
pub struct ClipVisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub projection_dim: Option<usize>,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub layer_norm_eps: f32,
    pub activation: String,
    pub feature_dim: usize,
    pub max_bytes: usize,
    pub max_pixels: u64,
}

impl ClipVisionConfig {
    /// 从 HF 模型目录解析 `config.json`（支持嵌套 `vision_config` 或顶层字段）与可选
    /// `preprocessor_config.json`（`image_mean`/`image_std`/`resample`）。
    pub fn from_model_dir(
        model_dir: &Path,
        feature_dim: usize,
        max_bytes: usize,
        max_pixels: u64,
    ) -> Result<Self, GscDecisionError> {
        Ok(parse_config(model_dir, feature_dim, max_bytes, max_pixels)?.0)
    }
}

fn lookup_value<'a>(
    root: &'a Value,
    vision: Option<&'a Value>,
    keys: &[&str],
) -> Option<&'a Value> {
    if let Some(vision) = vision {
        for key in keys {
            if let Some(value) = vision.get(*key) {
                if !value.is_null() {
                    return Some(value);
                }
            }
        }
    }
    for key in keys {
        if let Some(value) = root.get(*key) {
            if !value.is_null() {
                return Some(value);
            }
        }
    }
    None
}

fn require_usize(
    root: &Value,
    vision: Option<&Value>,
    keys: &[&str],
) -> Result<usize, GscDecisionError> {
    let value = lookup_value(root, vision, keys).ok_or_else(|| {
        request_invalid(format!(
            "vision config missing required field {}",
            keys.join("/")
        ))
    })?;
    if let Some(n) = value.as_u64() {
        return usize::try_from(n)
            .map_err(|_| request_invalid(format!("field {} overflows usize", keys[0])));
    }
    // 兼容 image_size: [h, w]（仅接受正方形）。
    if keys[0] == "image_size" {
        if let Some(pair) = value.as_array() {
            if pair.len() == 2 {
                let h = pair[0].as_u64();
                let w = pair[1].as_u64();
                if let Some(height) = h {
                    if Some(height) == w {
                        return usize::try_from(height)
                            .map_err(|_| request_invalid("image_size overflows usize"));
                    }
                }
            }
        }
    }
    Err(request_invalid(format!(
        "vision config field {} must be a positive integer",
        keys[0]
    )))
}

fn parse_three_floats(value: &Value, name: &str) -> Result<[f32; 3], GscDecisionError> {
    let array = value
        .as_array()
        .filter(|items| items.len() == 3)
        .ok_or_else(|| {
            request_invalid(format!("preprocessor {name} must be an array of 3 numbers"))
        })?;
    let mut out = [0.0f32; 3];
    for (idx, item) in array.iter().enumerate() {
        let number = item.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
            request_invalid(format!("preprocessor {name} must be finite numbers"))
        })?;
        out[idx] = number as f32;
    }
    Ok(out)
}

/// 映射 PIL `Image.Resampling` 枚举值到 `image` crate 的滤波器：
/// 0=NEAREST → Nearest，1=LANCZOS → Lanczos3，2=BILINEAR → Triangle（双线性），
/// 3=BICUBIC → CatmullRom（Catmull–Rom cubic a=-0.5 与 PIL bicubic 核一致）。
/// `image` crate 无 Box/Hamming 核，遇到其它编码 fail-closed 报 `RequestInvalid`；
/// 未显式指定 `resample` 时默认双线性 `Triangle`。
fn parse_resample(preprocessor: Option<&Value>) -> Result<FilterType, GscDecisionError> {
    let Some(raw) = preprocessor.and_then(|p| p.get("resample")) else {
        return Ok(FilterType::Triangle);
    };
    if raw.is_null() {
        return Ok(FilterType::Triangle);
    }
    match raw.as_i64() {
        Some(0) => Ok(FilterType::Nearest),
        Some(1) => Ok(FilterType::Lanczos3),
        Some(2) => Ok(FilterType::Triangle),
        Some(3) => Ok(FilterType::CatmullRom),
        _ => Err(request_invalid(
            "unsupported preprocessor resample filter (supported: 0=nearest, 1=lanczos, 2=bilinear, 3=bicubic)",
        )),
    }
}

fn parse_config(
    model_dir: &Path,
    feature_dim: usize,
    max_bytes: usize,
    max_pixels: u64,
) -> Result<(ClipVisionConfig, FilterType), GscDecisionError> {
    if !(FEATURE_DIM_MIN..=FEATURE_DIM_MAX).contains(&feature_dim) {
        return Err(request_invalid(format!(
            "feature_dim must be in [{FEATURE_DIM_MIN}, {FEATURE_DIM_MAX}], got {feature_dim}"
        )));
    }
    let config_path = model_dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path).map_err(|_| {
        request_invalid(format!(
            "cannot read model config {}",
            config_path.display()
        ))
    })?;
    let root: Value = serde_json::from_str(&config_text)
        .map_err(|_| request_invalid(format!("invalid JSON in {}", config_path.display())))?;
    if !root.is_object() {
        return Err(request_invalid(
            "model config.json root must be a JSON object",
        ));
    }
    let vision = root.get("vision_config").filter(|v| v.is_object());

    let image_size = require_usize(&root, vision, &["image_size"])?;
    let patch_size = require_usize(&root, vision, &["patch_size"])?;
    let hidden_size = require_usize(&root, vision, &["hidden_size", "width"])?;
    let num_layers = require_usize(&root, vision, &["num_hidden_layers", "num_layers"])?;
    let num_heads = require_usize(&root, vision, &["num_attention_heads", "heads"])?;
    let intermediate_size = require_usize(&root, vision, &["intermediate_size"])?;

    if hidden_size == 0 || patch_size == 0 || num_layers == 0 || num_heads == 0 {
        return Err(request_invalid(
            "hidden_size, patch_size, num_layers and num_heads must be > 0",
        ));
    }
    if intermediate_size == 0 {
        return Err(request_invalid("intermediate_size must be > 0"));
    }
    if hidden_size % num_heads != 0 {
        return Err(request_invalid(format!(
            "hidden_size {hidden_size} must be divisible by num_heads {num_heads}"
        )));
    }
    if image_size == 0 || image_size % patch_size != 0 {
        return Err(request_invalid(format!(
            "image_size {image_size} must be positive and divisible by patch_size {patch_size}"
        )));
    }
    u32::try_from(image_size).map_err(|_| request_invalid("image_size exceeds u32 range"))?;

    let projection_dim = match lookup_value(&root, vision, &["projection_dim"]) {
        None => None,
        Some(value) => {
            let n = value.as_u64().filter(|n| *n > 0).ok_or_else(|| {
                request_invalid("projection_dim must be a positive integer or null")
            })?;
            Some(
                usize::try_from(n)
                    .map_err(|_| request_invalid("projection_dim overflows usize"))?,
            )
        }
    };

    let layer_norm_eps = match lookup_value(&root, vision, &["layer_norm_eps"]) {
        None => 1e-5,
        Some(value) => {
            let eps = value
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    request_invalid("layer_norm_eps must be a positive finite number")
                })?;
            eps as f32
        }
    };

    let activation = match lookup_value(&root, vision, &["hidden_act", "activation"]) {
        None => "quick_gelu".to_string(),
        Some(value) => value
            .as_str()
            .ok_or_else(|| request_invalid("hidden_act must be a string"))?
            .to_string(),
    };
    match activation.as_str() {
        "quick_gelu" | "gelu" | "gelu_new" | "gelu_pytorch_tanh" => {}
        other => {
            return Err(request_invalid(format!(
                "unsupported vision hidden_act {other:?}; expected quick_gelu, gelu, gelu_new or gelu_pytorch_tanh"
            )));
        }
    }

    let preprocessor_path = model_dir.join("preprocessor_config.json");
    let preprocessor_value = match std::fs::read_to_string(&preprocessor_path) {
        Ok(text) => {
            let parsed: Value = serde_json::from_str(&text).map_err(|_| {
                request_invalid(format!("invalid JSON in {}", preprocessor_path.display()))
            })?;
            if !parsed.is_object() {
                return Err(request_invalid(
                    "preprocessor_config.json root must be a JSON object",
                ));
            }
            Some(parsed)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => {
            return Err(request_invalid(format!(
                "cannot read {}",
                preprocessor_path.display()
            )));
        }
    };
    let preprocessor_ref = preprocessor_value.as_ref();

    let image_mean = match preprocessor_ref.and_then(|p| p.get("image_mean")) {
        Some(value) => parse_three_floats(value, "image_mean")?,
        None => CLIP_IMAGE_MEAN,
    };
    let image_std = match preprocessor_ref.and_then(|p| p.get("image_std")) {
        Some(value) => parse_three_floats(value, "image_std")?,
        None => CLIP_IMAGE_STD,
    };
    if image_std.iter().any(|std| !std.is_finite() || *std <= 0.0) {
        return Err(request_invalid(
            "preprocessor image_std entries must be positive and finite",
        ));
    }
    if image_mean.iter().any(|mean| !mean.is_finite()) {
        return Err(request_invalid(
            "preprocessor image_mean entries must be finite",
        ));
    }
    let resample = parse_resample(preprocessor_ref)?;

    Ok((
        ClipVisionConfig {
            image_size,
            patch_size,
            hidden_size,
            num_layers,
            num_heads,
            intermediate_size,
            projection_dim,
            image_mean,
            image_std,
            layer_norm_eps,
            activation,
            feature_dim,
            max_bytes,
            max_pixels,
        },
        resample,
    ))
}

struct LinearWeights {
    weight_name: String,
    bias_name: Option<String>,
    in_dim: usize,
    out_dim: usize,
}

struct NormWeights {
    weight_name: String,
    bias_name: String,
}

struct ClipBlockWeights {
    ln1: NormWeights,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    out_proj: LinearWeights,
    ln2: NormWeights,
    fc1: LinearWeights,
    fc2: LinearWeights,
}

/// 自研 CLIP 视觉编码器（CPU f32 计算；不可变权重，天然 `Send + Sync`）。
pub struct ClipVisionEncoder {
    config: ClipVisionConfig,
    weights: SafetensorsWeights,
    resample: FilterType,
    patch_embedding: LinearWeights,
    class_embedding_name: String,
    position_embedding_name: String,
    num_patches: usize,
    pre_layernorm: Option<NormWeights>,
    layers: Vec<ClipBlockWeights>,
    post_layernorm: Option<NormWeights>,
    visual_projection: Option<LinearWeights>,
    backend: CpuKernelBackend,
}

impl fmt::Debug for ClipVisionEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClipVisionEncoder")
            .field("config", &self.config)
            .field("resample", &self.resample)
            .field("num_patches", &self.num_patches)
            .field("has_pre_layernorm", &self.pre_layernorm.is_some())
            .field("has_post_layernorm", &self.post_layernorm.is_some())
            .field("has_visual_projection", &self.visual_projection.is_some())
            .finish()
    }
}

fn check_vector(
    weights: &SafetensorsWeights,
    name: &str,
    expected: usize,
) -> Result<(), GscDecisionError> {
    let data = WeightSource::get(weights, name)
        .ok_or_else(|| request_invalid(format!("missing required vision tensor {name}")))?;
    if data.len() != expected {
        return Err(request_invalid(format!(
            "vision tensor {name} has {} elements, expected {expected}",
            data.len()
        )));
    }
    Ok(())
}

fn require_linear(
    weights: &SafetensorsWeights,
    weight_name: String,
    bias_name: Option<String>,
    in_dim: usize,
    out_dim: usize,
) -> Result<LinearWeights, GscDecisionError> {
    let expected = in_dim
        .checked_mul(out_dim)
        .ok_or_else(|| request_invalid(format!("linear {weight_name} shape overflow")))?;
    check_vector(weights, &weight_name, expected)?;
    if let Some(bias) = &bias_name {
        check_vector(weights, bias, out_dim)?;
    }
    Ok(LinearWeights {
        weight_name,
        bias_name,
        in_dim,
        out_dim,
    })
}

/// 解析 LayerNorm 权重对：候选名中任一 `.weight` 或 `.bias` 存在则两个都必须存在且维度合法；
/// 全部不存在时返回 `Ok(None)`（用于可选 `pre_layrnorm`/`post_layernorm`）。
fn optional_norm(
    weights: &SafetensorsWeights,
    bases: &[String],
    hidden: usize,
) -> Result<Option<NormWeights>, GscDecisionError> {
    for base in bases {
        let w = format!("{base}.weight");
        let b = format!("{base}.bias");
        if WeightSource::get(weights, &w).is_some() || WeightSource::get(weights, &b).is_some() {
            check_vector(weights, &w, hidden)?;
            check_vector(weights, &b, hidden)?;
            return Ok(Some(NormWeights {
                weight_name: w,
                bias_name: b,
            }));
        }
    }
    Ok(None)
}

fn required_norm(
    weights: &SafetensorsWeights,
    bases: &[String],
    hidden: usize,
    label: &str,
) -> Result<NormWeights, GscDecisionError> {
    optional_norm(weights, bases, hidden)?.ok_or_else(|| {
        request_invalid(format!(
            "missing required layer norm {label} (checked {})",
            bases.join(", ")
        ))
    })
}

impl ClipVisionEncoder {
    /// 按模型 ID（HF 缓存名或本地目录）解析目录并加载编码器。
    pub fn new(
        model_id: &str,
        dim: usize,
        max_bytes: usize,
        max_pixels: u64,
    ) -> Result<Self, GscDecisionError> {
        let dir = resolve_model_dir(model_id)?;
        Self::from_model_dir(&dir, dim, max_bytes, max_pixels)
    }

    /// 从本地 HF 模型目录加载 config 与 safetensors 权重，并在启动期完成全部张量存在性
    /// 与形状校验（缺失/形状不符 → `RequestInvalid` fail-closed，不推迟到首次 encode）。
    pub fn from_model_dir(
        model_dir: &Path,
        dim: usize,
        max_bytes: usize,
        max_pixels: u64,
    ) -> Result<Self, GscDecisionError> {
        let (config, resample) = parse_config(model_dir, dim, max_bytes, max_pixels)?;
        let weights = SafetensorsWeights::from_model_dir(model_dir)?;
        if weights.is_empty() {
            return Err(request_invalid(format!(
                "no safetensors weights found in {}",
                model_dir.display()
            )));
        }

        // 权重前缀规则：HF `CLIPModel`/`CLIPVisionModel` 视觉塔位于 `vision_model.` 下；
        // 纯视觉塔导出也可能直接以 `embeddings.` 等无前缀键存储。启动时一次性判定前缀，
        // 后续全部塔内张量统一使用该前缀，不逐张量混用。
        let prefix = if WeightSource::get(
            &weights,
            "vision_model.embeddings.patch_embedding.weight",
        )
        .is_some()
        {
            "vision_model."
        } else if WeightSource::get(&weights, "embeddings.patch_embedding.weight").is_some() {
            ""
        } else {
            return Err(request_invalid(
                "missing embeddings.patch_embedding.weight (checked with and without vision_model. prefix)",
            ));
        };

        let hidden = config.hidden_size;
        let patch_dim = 3usize
            .checked_mul(config.patch_size)
            .and_then(|v| v.checked_mul(config.patch_size))
            .ok_or_else(|| request_invalid("patch size product overflow"))?;

        // patch_embedding.weight 在 HF safetensors 中为 [hidden, 3, P, P]，展平即 [hidden, 3*P*P]；
        // bias 在 Conv2d(bias=False) 下缺省，存在则使用。
        let patch_w_name = format!("{prefix}embeddings.patch_embedding.weight");
        check_vector(&weights, &patch_w_name, hidden * patch_dim)?;
        let patch_b_name = format!("{prefix}embeddings.patch_embedding.bias");
        let patch_bias = if WeightSource::get(&weights, &patch_b_name).is_some() {
            check_vector(&weights, &patch_b_name, hidden)?;
            Some(patch_b_name)
        } else {
            None
        };
        let patch_embedding = LinearWeights {
            weight_name: patch_w_name,
            bias_name: patch_bias,
            in_dim: patch_dim,
            out_dim: hidden,
        };

        let class_embedding_name = format!("{prefix}embeddings.class_embedding");
        check_vector(&weights, &class_embedding_name, hidden)?;

        let num_patches = (config.image_size / config.patch_size)
            .checked_mul(config.image_size / config.patch_size)
            .ok_or_else(|| request_invalid("num_patches overflow"))?;
        let seq = num_patches + 1;
        let position_embedding_name = format!("{prefix}embeddings.position_embedding.weight");
        check_vector(&weights, &position_embedding_name, seq * hidden)?;

        // HF CLIP 命名是 `pre_layrnorm`（原仓库拼写如此），同时兼容 `ln_pre`。
        let pre_layernorm = optional_norm(
            &weights,
            &[format!("{prefix}pre_layrnorm"), format!("{prefix}ln_pre")],
            hidden,
        )?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for index in 0..config.num_layers {
            let base = format!("{prefix}encoder.layers.{index}");
            let ln1 = required_norm(
                &weights,
                &[format!("{base}.layer_norm1"), format!("{base}.ln_1")],
                hidden,
                &format!("layer {index} ln_1"),
            )?;
            let ln2 = required_norm(
                &weights,
                &[format!("{base}.layer_norm2"), format!("{base}.ln_2")],
                hidden,
                &format!("layer {index} ln_2"),
            )?;
            let linear = |suffix: &str, in_dim: usize, out_dim: usize| {
                require_linear(
                    &weights,
                    format!("{base}.{suffix}.weight"),
                    Some(format!("{base}.{suffix}.bias")),
                    in_dim,
                    out_dim,
                )
            };
            layers.push(ClipBlockWeights {
                ln1,
                q_proj: linear("self_attn.q_proj", hidden, hidden)?,
                k_proj: linear("self_attn.k_proj", hidden, hidden)?,
                v_proj: linear("self_attn.v_proj", hidden, hidden)?,
                out_proj: linear("self_attn.out_proj", hidden, hidden)?,
                ln2,
                fc1: linear("mlp.fc1", hidden, config.intermediate_size)?,
                fc2: linear("mlp.fc2", config.intermediate_size, hidden)?,
            });
        }

        let post_layernorm = optional_norm(
            &weights,
            &[
                format!("{prefix}post_layernorm"),
                format!("{prefix}ln_post"),
            ],
            hidden,
        )?;

        // HF `CLIPModel` 的 visual_projection 在顶层（不在 vision_model. 下）；
        // 独立 vision checkpoint 也可能带 `vision_model.` 前缀。
        let mut visual_projection = None;
        for candidate in [
            "visual_projection.weight".to_string(),
            format!("{prefix}visual_projection.weight"),
        ] {
            if let Some(data) = WeightSource::get(&weights, &candidate) {
                if data.is_empty() || data.len() % hidden != 0 {
                    return Err(request_invalid(format!(
                        "visual_projection.weight length {} is not a positive multiple of hidden_size {hidden}",
                        data.len()
                    )));
                }
                let out_dim = data.len() / hidden;
                if let Some(expected) = config.projection_dim {
                    if expected != out_dim {
                        return Err(request_invalid(format!(
                            "visual_projection.weight rows {out_dim} disagree with config projection_dim {expected}"
                        )));
                    }
                }
                visual_projection = Some(LinearWeights {
                    weight_name: candidate,
                    bias_name: None,
                    in_dim: hidden,
                    out_dim,
                });
                break;
            }
        }

        Ok(Self {
            config,
            weights,
            resample,
            patch_embedding,
            class_embedding_name,
            position_embedding_name,
            num_patches,
            pre_layernorm,
            layers,
            post_layernorm,
            visual_projection,
            backend: CpuKernelBackend::default(),
        })
    }

    /// 配置引用。
    pub fn config(&self) -> &ClipVisionConfig {
        &self.config
    }

    pub fn dim(&self) -> usize {
        self.config.feature_dim
    }

    pub fn name(&self) -> &str {
        "ClipVisionEncoder"
    }

    fn tensor(&self, name: &str) -> Result<&[f32], GscDecisionError> {
        WeightSource::get(&self.weights, name)
            .ok_or_else(|| request_invalid(format!("vision tensor {name} unavailable at runtime")))
    }

    fn linear(
        &self,
        layer: &LinearWeights,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let w = self.tensor(&layer.weight_name)?;
        let bias = match &layer.bias_name {
            Some(name) => Some(self.tensor(name)?),
            None => None,
        };
        self.backend
            .linear(x, rows, layer.in_dim, w, layer.out_dim, bias)
    }

    fn norm(&self, norm: &NormWeights, x: &mut [f32], rows: usize) -> Result<(), GscDecisionError> {
        let w = self.tensor(&norm.weight_name)?;
        let b = self.tensor(&norm.bias_name)?;
        self.backend.layer_norm(
            x,
            rows,
            self.config.hidden_size,
            w,
            b,
            self.config.layer_norm_eps,
        )
    }

    /// 单图预处理：字节上限 → 像素上限与解码 → RGB8 → resize → 归一化 NCHW。
    fn preprocess_image(&self, bytes: &[u8]) -> Result<Vec<f32>, GscDecisionError> {
        if bytes.len() > self.config.max_bytes {
            return Err(media_invalid(format!(
                "media image is too large: {} > {} bytes",
                bytes.len(),
                self.config.max_bytes
            )));
        }
        let decoded = decode_image_rgb8(bytes, self.config.max_pixels)?;
        if decoded.width == 0 || decoded.height == 0 {
            return Err(media_invalid("image has zero width or height"));
        }
        let rgb = image::RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb8)
            .ok_or_else(|| media_invalid("image RGB buffer size mismatch"))?;
        let side = u32::try_from(self.config.image_size)
            .map_err(|_| request_invalid("image_size exceeds u32 range"))?;
        let resized = imageops::resize(&rgb, side, side, self.resample);

        let h = self.config.image_size;
        let w = self.config.image_size;
        let plane = h * w;
        let mut nchw = vec![0.0f32; 3 * plane];
        for c in 0..3 {
            let mean = self.config.image_mean[c];
            let std = self.config.image_std[c];
            for y in 0..h {
                let row = &resized.as_raw()[(y * w) * 3..((y + 1) * w) * 3];
                for x in 0..w {
                    let pixel = f32::from(row[x * 3 + c]) / 255.0;
                    nchw[c * plane + y * w + x] = (pixel - mean) / std;
                }
            }
        }
        Ok(nchw)
    }

    /// 把 NCHW 图像批次切成 patch 拉平矩阵 `[batch * num_patches, 3*P*P]`。
    /// 列顺序为 `channel(R,G,B) → patch 内行 dy → patch 内列 dx`，与 Conv2d 权重
    /// `[hidden, 3, P, P]` 行主序展平严格一致。
    fn build_patch_matrix(&self, nchw_images: &[Vec<f32>]) -> Vec<f32> {
        let p = self.config.patch_size;
        let grid = self.config.image_size / p;
        let patch_dim = 3 * p * p;
        let mut matrix = Vec::with_capacity(nchw_images.len() * self.num_patches * patch_dim);
        for nchw in nchw_images {
            let plane = self.config.image_size * self.config.image_size;
            for py in 0..grid {
                for px in 0..grid {
                    for c in 0..3 {
                        for dy in 0..p {
                            let row_start =
                                c * plane + (py * p + dy) * self.config.image_size + px * p;
                            matrix.extend_from_slice(&nchw[row_start..row_start + p]);
                        }
                    }
                }
            }
        }
        matrix
    }

    /// 视觉塔前向：输入 `[batch * num_patches, 3*P*P]`，输出 `[batch, dim]` 行。
    fn forward_patches(
        &self,
        patch_matrix: &[f32],
        batch: usize,
    ) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        let hidden = self.config.hidden_size;
        let seq = self.num_patches + 1;
        let total = batch * seq;

        let embedded = self.linear(
            &self.patch_embedding,
            patch_matrix,
            batch * self.num_patches,
        )?;
        let class_embedding = self.tensor(&self.class_embedding_name)?;
        let pos_embedding = self.tensor(&self.position_embedding_name)?;

        let mut hidden_states = vec![0.0f32; total * hidden];
        for b in 0..batch {
            let seq_base = b * seq * hidden;
            hidden_states[seq_base..seq_base + hidden].copy_from_slice(class_embedding);
            for t in 0..self.num_patches {
                let src = (b * self.num_patches + t) * hidden;
                let dst = seq_base + (t + 1) * hidden;
                hidden_states[dst..dst + hidden].copy_from_slice(&embedded[src..src + hidden]);
            }
        }
        for row in 0..total {
            let pos_row = (row % seq) * hidden;
            let row_slice = &mut hidden_states[row * hidden..(row + 1) * hidden];
            for (value, pos) in row_slice
                .iter_mut()
                .zip(&pos_embedding[pos_row..pos_row + hidden])
            {
                *value += *pos;
            }
        }

        if let Some(pre_ln) = &self.pre_layernorm {
            self.norm(pre_ln, &mut hidden_states, total)?;
        }

        let head_dim = hidden / self.config.num_heads;
        let scale = (head_dim as f32).powf(-0.5);

        for block in &self.layers {
            let mut normed = hidden_states.clone();
            self.norm(&block.ln1, &mut normed, total)?;
            let q = self.linear(&block.q_proj, &normed, total)?;
            let k = self.linear(&block.k_proj, &normed, total)?;
            let v = self.linear(&block.v_proj, &normed, total)?;

            let mut attn = vec![0.0f32; total * hidden];
            for b in 0..batch {
                let start = b * seq * hidden;
                let end = start + seq * hidden;
                let out = self.backend.attention(
                    &q[start..end],
                    &k[start..end],
                    &v[start..end],
                    seq,
                    seq,
                    self.config.num_heads,
                    self.config.num_heads,
                    head_dim,
                    false,
                    scale,
                )?;
                attn[start..end].copy_from_slice(&out);
            }
            let projected = self.linear(&block.out_proj, &attn, total)?;
            for (dst, delta) in hidden_states.iter_mut().zip(projected.iter()) {
                *dst += *delta;
            }

            let mut normed2 = hidden_states.clone();
            self.norm(&block.ln2, &mut normed2, total)?;
            let mut fc1 = self.linear(&block.fc1, &normed2, total)?;
            match self.config.activation.as_str() {
                "quick_gelu" => {
                    for value in fc1.iter_mut() {
                        let x = *value;
                        let z = 1.702 * x;
                        // 数值稳定 sigmoid(1.702*x) * x（quick_gelu 定义）。
                        let sigmoid = if z >= 0.0 {
                            1.0 / (1.0 + (-z).exp())
                        } else {
                            let e = z.exp();
                            e / (1.0 + e)
                        };
                        *value = x * sigmoid;
                    }
                }
                "gelu" => self.backend.gelu(&mut fc1),
                "gelu_new" | "gelu_pytorch_tanh" => self.backend.gelu_tanh(&mut fc1),
                other => {
                    return Err(request_invalid(format!("unsupported activation {other:?}")));
                }
            }
            let mlp_out = self.linear(&block.fc2, &fc1, total)?;
            for (dst, delta) in hidden_states.iter_mut().zip(mlp_out.iter()) {
                *dst += *delta;
            }
        }

        let mut pooled = if let Some(post_ln) = &self.post_layernorm {
            let mut cls = Vec::with_capacity(batch * hidden);
            for b in 0..batch {
                let start = b * seq * hidden;
                cls.extend_from_slice(&hidden_states[start..start + hidden]);
            }
            self.norm(post_ln, &mut cls, batch)?;
            cls
        } else {
            let mut mean = vec![0.0f32; batch * hidden];
            for b in 0..batch {
                for t in 0..seq {
                    let src = (b * seq + t) * hidden;
                    for d in 0..hidden {
                        mean[b * hidden + d] += hidden_states[src + d] / seq as f32;
                    }
                }
            }
            mean
        };

        let mut raw_width = hidden;
        if let Some(vp) = &self.visual_projection {
            pooled = self.linear(vp, &pooled, batch)?;
            raw_width = vp.out_dim;
        }

        let mut output = Vec::with_capacity(batch);
        for row in pooled.chunks_exact(raw_width) {
            let projected = project_features(row, self.config.feature_dim);
            if projected.len() != self.config.feature_dim
                || !projected.iter().all(|v| v.is_finite())
            {
                return Err(request_invalid(
                    "vision encoder produced non-finite or malformed feature row",
                ));
            }
            output.push(projected);
        }
        if output.len() != batch {
            return Err(request_invalid("vision encoder output batch size mismatch"));
        }
        Ok(output)
    }

    /// 批量编码图片字节为 `dim` 维特征（每批最多 16 张）；空输入返回空向量。
    pub fn encode_images(&self, images: &[Vec<u8>]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let mut output = Vec::with_capacity(images.len());
        for chunk in images.chunks(ENCODE_BATCH) {
            let mut preprocessed = Vec::with_capacity(chunk.len());
            for bytes in chunk {
                preprocessed.push(self.preprocess_image(bytes)?);
            }
            let patch_matrix = self.build_patch_matrix(&preprocessed);
            let rows = self.forward_patches(&patch_matrix, chunk.len())?;
            output.extend(rows);
        }
        Ok(output)
    }

    /// 编码逐视频帧字节列表：每视频帧特征 `0.5 * (mean + max)` 后 L2 归一化。
    pub fn encode_videos(
        &self,
        videos: &[Vec<Vec<u8>>],
    ) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if videos.is_empty() {
            return Ok(Vec::new());
        }
        let dim = self.config.feature_dim;
        let mut rows = Vec::with_capacity(videos.len());
        for frames in videos {
            if frames.is_empty() {
                return Err(media_invalid("video must contain at least one frame"));
            }
            let features = self.encode_images(frames)?;
            let mut mean = vec![0.0f64; dim];
            let mut max = vec![f64::NEG_INFINITY; dim];
            for row in &features {
                for (d, value) in row.iter().enumerate() {
                    let v = f64::from(*value);
                    mean[d] += v;
                    if v > max[d] {
                        max[d] = v;
                    }
                }
            }
            let inv_n = 1.0 / features.len() as f64;
            let mut vector = vec![0.0f32; dim];
            for d in 0..dim {
                vector[d] = (0.5 * (mean[d] * inv_n + max[d])) as f32;
            }
            let norm = vector
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                .sqrt();
            if norm > 0.0 {
                for value in &mut vector {
                    *value = (f64::from(*value) / norm) as f32;
                }
            }
            rows.push(vector);
        }
        Ok(rows)
    }
}

impl VisionEncoder for ClipVisionEncoder {
    fn encode_images(&self, images: &[Vec<u8>]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        ClipVisionEncoder::encode_images(self, images)
    }

    fn encode_videos(&self, videos: &[Vec<Vec<u8>>]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        ClipVisionEncoder::encode_videos(self, videos)
    }

    fn dim(&self) -> usize {
        self.config.feature_dim
    }

    fn name(&self) -> &str {
        "ClipVisionEncoder"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Cursor;

    use image::{ImageBuffer, ImageFormat, Rgb};
    use safetensors::tensor::{serialize_to_file, TensorView};
    use safetensors::Dtype;
    use serde_json::json;

    const HIDDEN: usize = 16;
    const HEADS: usize = 2;
    const PATCH: usize = 4;
    const IMAGE: usize = 8;
    const INTERMEDIATE: usize = 32;
    const PROJECTION: usize = 8;
    const LAYERS: usize = 1;

    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((self.0 >> 32) as u32) as f32 / u32::MAX as f32;
            (unit - 0.5) * 0.2
        }

        fn fill(&mut self, len: usize) -> Vec<f32> {
            (0..len).map(|_| self.next_f32()).collect()
        }
    }

    fn push_tensor(
        tensors: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        values: Vec<f32>,
    ) {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name, shape, bytes));
    }

    fn push_norm(tensors: &mut Vec<(String, Vec<usize>, Vec<u8>)>, rng: &mut Lcg, base: &str) {
        push_tensor(tensors, format!("{base}.weight"), vec![HIDDEN], {
            rng.fill(HIDDEN).into_iter().map(|v| 1.0 + v).collect()
        });
        push_tensor(
            tensors,
            format!("{base}.bias"),
            vec![HIDDEN],
            rng.fill(HIDDEN),
        );
    }

    fn minimal_tensor_specs(
        prefix: &str,
        include_projection: bool,
        skip: &[&str],
    ) -> Vec<(String, Vec<usize>, Vec<u8>)> {
        let mut tensors = Vec::new();
        let mut rng = Lcg(42);
        let p = format!("{prefix}embeddings");
        push_tensor(
            &mut tensors,
            format!("{p}.patch_embedding.weight"),
            vec![HIDDEN, 3, PATCH, PATCH],
            rng.fill(HIDDEN * 3 * PATCH * PATCH),
        );
        push_tensor(
            &mut tensors,
            format!("{p}.patch_embedding.bias"),
            vec![HIDDEN],
            rng.fill(HIDDEN),
        );
        push_tensor(
            &mut tensors,
            format!("{p}.class_embedding"),
            vec![HIDDEN],
            rng.fill(HIDDEN),
        );
        let seq = (IMAGE / PATCH) * (IMAGE / PATCH) + 1;
        push_tensor(
            &mut tensors,
            format!("{p}.position_embedding.weight"),
            vec![seq, HIDDEN],
            rng.fill(seq * HIDDEN),
        );
        push_norm(&mut tensors, &mut rng, &format!("{prefix}pre_layrnorm"));
        for i in 0..LAYERS {
            let b = format!("{prefix}encoder.layers.{i}");
            push_norm(&mut tensors, &mut rng, &format!("{b}.layer_norm1"));
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push_tensor(
                    &mut tensors,
                    format!("{b}.self_attn.{proj}.weight"),
                    vec![HIDDEN, HIDDEN],
                    rng.fill(HIDDEN * HIDDEN),
                );
                push_tensor(
                    &mut tensors,
                    format!("{b}.self_attn.{proj}.bias"),
                    vec![HIDDEN],
                    rng.fill(HIDDEN),
                );
            }
            push_norm(&mut tensors, &mut rng, &format!("{b}.layer_norm2"));
            push_tensor(
                &mut tensors,
                format!("{b}.mlp.fc1.weight"),
                vec![INTERMEDIATE, HIDDEN],
                rng.fill(INTERMEDIATE * HIDDEN),
            );
            push_tensor(
                &mut tensors,
                format!("{b}.mlp.fc1.bias"),
                vec![INTERMEDIATE],
                rng.fill(INTERMEDIATE),
            );
            push_tensor(
                &mut tensors,
                format!("{b}.mlp.fc2.weight"),
                vec![HIDDEN, INTERMEDIATE],
                rng.fill(HIDDEN * INTERMEDIATE),
            );
            push_tensor(
                &mut tensors,
                format!("{b}.mlp.fc2.bias"),
                vec![HIDDEN],
                rng.fill(HIDDEN),
            );
        }
        push_norm(&mut tensors, &mut rng, &format!("{prefix}post_layernorm"));
        if include_projection {
            push_tensor(
                &mut tensors,
                "visual_projection.weight".to_string(),
                vec![PROJECTION, HIDDEN],
                rng.fill(PROJECTION * HIDDEN),
            );
        }
        tensors.retain(|(name, _, _)| !skip.contains(&name.as_str()));
        tensors
    }

    fn write_model_dir(
        prefix: &str,
        include_projection: bool,
        skip: &[&str],
        activation: &str,
    ) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = json!({
            "model_type": "clip",
            "projection_dim": PROJECTION,
            "vision_config": {
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": HEADS,
                "intermediate_size": INTERMEDIATE,
                "patch_size": PATCH,
                "image_size": IMAGE,
                "projection_dim": PROJECTION,
                "hidden_act": activation,
                "layer_norm_eps": 1e-5
            }
        });
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec_pretty(&config).expect("config json"),
        )
        .expect("write config");
        let preprocessor = json!({
            "size": IMAGE,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "resample": 2,
            "do_resize": true,
            "do_normalize": true
        });
        fs::write(
            dir.path().join("preprocessor_config.json"),
            serde_json::to_vec_pretty(&preprocessor).expect("preprocessor json"),
        )
        .expect("write preprocessor");

        let specs = minimal_tensor_specs(prefix, include_projection, skip);
        let names: Vec<String> = specs.iter().map(|(name, _, _)| name.clone()).collect();
        let shapes: Vec<Vec<usize>> = specs.iter().map(|(_, shape, _)| shape.clone()).collect();
        let buffers: Vec<Vec<u8>> = specs.into_iter().map(|(_, _, bytes)| bytes).collect();
        let views: Vec<(String, TensorView<'_>)> = names
            .into_iter()
            .zip(shapes.into_iter().zip(buffers.iter()))
            .map(|(name, (shape, bytes))| {
                let view =
                    TensorView::new(Dtype::F32, shape, bytes.as_slice()).expect("tensor view");
                (name, view)
            })
            .collect();
        serialize_to_file(views, None, &dir.path().join("model.safetensors"))
            .expect("serialize safetensors");
        dir
    }

    fn png_bytes(width: u32, height: u32, seed: u8) -> Vec<u8> {
        let mut img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::new(width, height);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            let r = ((x * 7 + y * 3 + u32::from(seed)) % 256) as u8;
            let g = ((x * 5 + y * 11 + u32::from(seed) * 3) % 256) as u8;
            let b = ((x * 13 + y * 2 + u32::from(seed) * 7) % 256) as u8;
            *pixel = Rgb([r, g, b]);
        }
        let mut cursor = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cursor, ImageFormat::Png)
            .expect("encode png");
        cursor.into_inner()
    }

    #[test]
    fn minimal_clip_dir_loads_and_encodes_deterministically() {
        let dir = write_model_dir("vision_model.", true, &[], "quick_gelu");
        let encoder = ClipVisionEncoder::from_model_dir(dir.path(), 8, 1 << 20, 4096)
            .expect("load minimal clip model");
        assert_eq!(encoder.dim(), 8);
        assert_eq!(encoder.name(), "ClipVisionEncoder");
        assert_eq!(encoder.config().image_size, 8);
        assert_eq!(encoder.config().hidden_size, 16);
        assert_eq!(encoder.config().projection_dim, Some(8));

        let images = vec![png_bytes(20, 12, 1), png_bytes(16, 24, 2)];
        let first = encoder.encode_images(&images).expect("encode images");
        let second = encoder.encode_images(&images).expect("encode again");
        assert_eq!(first.len(), 2);
        assert_eq!(first, second, "encoding must be deterministic");
        for row in &first {
            assert_eq!(row.len(), 8);
            assert!(row.iter().all(|v| v.is_finite()));
        }
        assert_ne!(
            first[0], first[1],
            "different images give different features"
        );

        // 经 trait 动态分派调用与直接调用一致。
        let as_trait: &dyn VisionEncoder = &encoder;
        assert_eq!(as_trait.encode_images(&images).unwrap(), first);
        assert_eq!(as_trait.dim(), 8);
        assert_eq!(as_trait.name(), "ClipVisionEncoder");
    }

    #[test]
    fn unprefixed_weights_and_projection_absent_pooling() {
        // 无前缀 checkpoint、无 visual_projection（post_layernorm class token 直接池化）、gelu 激活。
        let dir = write_model_dir("", false, &[], "gelu");
        let encoder = ClipVisionEncoder::from_model_dir(dir.path(), 16, 1 << 20, 4096)
            .expect("load unprefixed model");
        let rows = encoder
            .encode_images(&[png_bytes(12, 12, 9)])
            .expect("encode");
        assert_eq!(rows[0].len(), 16);
        assert!(rows[0].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn project_features_truncation_and_zero_padding() {
        let dir = write_model_dir("vision_model.", true, &[], "quick_gelu");
        let base = ClipVisionEncoder::from_model_dir(dir.path(), 8, 1 << 20, 4096).unwrap();
        let trunc = ClipVisionEncoder::from_model_dir(dir.path(), 4, 1 << 20, 4096).unwrap();
        let padded = ClipVisionEncoder::from_model_dir(dir.path(), 20, 1 << 20, 4096).unwrap();

        let image = png_bytes(10, 10, 5);
        let base_row = base
            .encode_images(std::slice::from_ref(&image))
            .unwrap()
            .pop()
            .unwrap();
        let trunc_row = trunc
            .encode_images(std::slice::from_ref(&image))
            .unwrap()
            .pop()
            .unwrap();
        let padded_row = padded
            .encode_images(std::slice::from_ref(&image))
            .unwrap()
            .pop()
            .unwrap();

        assert_eq!(trunc_row.len(), 4);
        assert_eq!(&base_row[..4], &trunc_row[..]);
        assert_eq!(padded_row.len(), 20);
        assert_eq!(&padded_row[..8], &base_row[..]);
        assert_eq!(&padded_row[8..], &[0.0f32; 12][..]);
    }

    #[test]
    fn invalid_and_oversized_images_fail_with_media_invalid() {
        let dir = write_model_dir("vision_model.", true, &[], "quick_gelu");
        let encoder = ClipVisionEncoder::from_model_dir(dir.path(), 8, 1 << 20, 64).unwrap();

        let garbage = vec![0xff, 0xd8, 0xff, 0x00, 1, 2, 3];
        let err = encoder.encode_images(&[garbage]).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);

        // 32x32 = 1024 像素 > max_pixels=64。
        let big = png_bytes(32, 32, 3);
        let err = encoder.encode_images(&[big]).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);

        // 字节上限低于图片字节数 → MediaInvalid。
        let small = png_bytes(4, 4, 7);
        assert!(small.len() > 16);
        let tight = ClipVisionEncoder::from_model_dir(dir.path(), 8, 16, 4096).unwrap();
        let err = tight.encode_images(&[small]).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
    }

    #[test]
    fn empty_inputs_return_empty_and_empty_video_rejected() {
        let dir = write_model_dir("vision_model.", true, &[], "quick_gelu");
        let encoder = ClipVisionEncoder::from_model_dir(dir.path(), 8, 1 << 20, 4096).unwrap();
        assert_eq!(encoder.encode_images(&[]).unwrap(), Vec::<Vec<f32>>::new());
        assert_eq!(encoder.encode_videos(&[]).unwrap(), Vec::<Vec<f32>>::new());
        let err = encoder.encode_videos(&[Vec::new()]).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
    }

    #[test]
    fn video_features_are_l2_normalized_and_dim_length() {
        let dir = write_model_dir("vision_model.", true, &[], "quick_gelu");
        let encoder = ClipVisionEncoder::from_model_dir(dir.path(), 8, 1 << 20, 4096).unwrap();
        let videos = vec![
            vec![png_bytes(8, 8, 1), png_bytes(8, 8, 2)],
            vec![
                png_bytes(12, 10, 3),
                png_bytes(9, 11, 4),
                png_bytes(8, 8, 5),
            ],
        ];
        let rows = encoder.encode_videos(&videos).expect("encode videos");
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert_eq!(row.len(), 8);
            assert!(row.iter().all(|v| v.is_finite()));
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "video vector norm {norm} not 1");
        }
    }

    #[test]
    fn missing_required_tensor_fails_at_startup() {
        let dir = write_model_dir(
            "vision_model.",
            true,
            &["vision_model.encoder.layers.0.mlp.fc2.weight"],
            "quick_gelu",
        );
        let err = ClipVisionEncoder::from_model_dir(dir.path(), 8, 1 << 20, 4096)
            .expect_err("missing tensor must fail at startup");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn feature_dim_and_unknown_activation_validation() {
        let dir = write_model_dir("vision_model.", true, &[], "quick_gelu");
        for bad_dim in [0usize, 8193] {
            let err = ClipVisionConfig::from_model_dir(dir.path(), bad_dim, 1024, 1024)
                .expect_err("bad feature_dim");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
        let err = ClipVisionConfig::from_model_dir(dir.path(), 1, 1024, 1024);
        assert!(err.is_ok());

        let bad_act = write_model_dir("vision_model.", true, &[], "silu_unknown");
        let err = ClipVisionConfig::from_model_dir(bad_act.path(), 8, 1024, 1024)
            .expect_err("unknown activation");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let err = ClipVisionEncoder::from_model_dir(bad_act.path(), 8, 1024, 1024)
            .expect_err("unknown activation fails at load");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn encoder_type_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ClipVisionEncoder>();
    }
}
