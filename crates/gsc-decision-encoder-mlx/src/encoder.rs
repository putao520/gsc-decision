//! `MlxStateEncoder`：HF 文本模型在 MLX Metal 上的 `StateEncoder` 实现。
//!
//! 权重/分词器/前向契约复用 core `encoder::text`（`config.json` + `tokenizer.json` +
//! `*.safetensors`，经 `encode_tokens_with_backend` 在 [`MlxEncoderBackend`] 上跑 `graph::forward`），
//! 输出恒为 CPU f32 `[batch, feature_dim]`。非 Apple 平台在设备初始化阶段立即 fail-closed。

use std::path::Path;
use std::sync::Arc;

use gsc_decision_core::encoder::text::{
    encode_tokens_with_backend, load_tokenizer_and_config, MAX_BATCH_SIZE, MAX_FEATURE_DIM,
};
use gsc_decision_core::encoder::{resolve_model_dir, SafetensorsWeights, StateEncoder};
use gsc_decision_core::error::GscDecisionError;
use gsc_decision_core::kernels::{DType, ModelConfig};
use tokenizers::Tokenizer;

use crate::backend::MlxEncoderBackend;
use crate::util::request_invalid;

/// Apple Silicon MLX Metal 文本状态编码器（线程安全经独占 worker 串行驱动）。
pub struct MlxStateEncoder {
    backend: Arc<MlxEncoderBackend>,
    config: ModelConfig,
    weights: SafetensorsWeights,
    tokenizer: Tokenizer,
    feature_dim: usize,
    max_length: Option<usize>,
    batch_size: usize,
    dtype: DType,
}

impl std::fmt::Debug for MlxStateEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxStateEncoder")
            .field("arch", &self.config.arch)
            .field("feature_dim", &self.feature_dim)
            .field("max_length", &self.max_length)
            .field("batch_size", &self.batch_size)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

pub(crate) fn parse_mlx_dtype(raw: &str) -> Result<DType, GscDecisionError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "float32" => Ok(DType::F32),
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        other => Err(request_invalid(format!(
            "unsupported dtype {other:?} for mlx backend; expected float32, float16 or bfloat16"
        ))),
    }
}

impl MlxStateEncoder {
    /// 从本地 HF 模型目录构造 MLX 编码器。
    ///
    /// 参数/dtype 校验后先初始化 `MlxEncoderBackend`（非 Apple 立即返回
    /// `BackendUnavailable`，不依赖模型文件是否完整），再加载分词器/配置与权重。
    pub fn from_model_dir(
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
    ) -> Result<Self, GscDecisionError> {
        if !(1..=MAX_FEATURE_DIM).contains(&feature_dim) {
            return Err(request_invalid(format!(
                "feature_dim must be in 1..={MAX_FEATURE_DIM}, got {feature_dim}"
            )));
        }
        if !(1..=MAX_BATCH_SIZE).contains(&batch_size) {
            return Err(request_invalid(format!(
                "batch_size must be in 1..={MAX_BATCH_SIZE}, got {batch_size}"
            )));
        }
        let dtype_val = parse_mlx_dtype(dtype)?;
        let backend = Arc::new(MlxEncoderBackend::new(0, dtype_val)?);
        Self::from_model_dir_with_backend(
            backend,
            model_dir,
            feature_dim,
            encoder_kind,
            max_length,
            batch_size,
            dtype_val,
        )
    }

    fn from_model_dir_with_backend(
        backend: Arc<MlxEncoderBackend>,
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype_val: DType,
    ) -> Result<Self, GscDecisionError> {
        let (config, tokenizer) = load_tokenizer_and_config(model_dir, encoder_kind, max_length)?;
        let weights = SafetensorsWeights::from_model_dir(model_dir)?;
        if weights.is_empty() {
            return Err(request_invalid(format!(
                "model directory {} has no safetensors tensors",
                model_dir.display()
            )));
        }

        Ok(Self {
            backend,
            config,
            weights,
            tokenizer,
            feature_dim,
            max_length: max_length.filter(|limit| *limit > 0),
            batch_size,
            dtype: dtype_val,
        })
    }

    /// 按 `model_id`（本地目录或 HF repo id/缓存）构造 MLX 编码器。
    pub fn new(
        model_id: &str,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
    ) -> Result<Self, GscDecisionError> {
        if !(1..=MAX_FEATURE_DIM).contains(&feature_dim)
            || !(1..=MAX_BATCH_SIZE).contains(&batch_size)
        {
            return Err(request_invalid(format!(
                "invalid mlx encoder shape parameters: feature_dim={feature_dim}, batch_size={batch_size}"
            )));
        }
        let dtype_val = parse_mlx_dtype(dtype)?;
        // 非 Apple 在设备初始化阶段立即 BackendUnavailable（无需模型目录存在）。
        let backend = Arc::new(MlxEncoderBackend::new(0, dtype_val)?);
        let dir = resolve_model_dir(model_id)?;
        Self::from_model_dir_with_backend(
            backend,
            &dir,
            feature_dim,
            encoder_kind,
            max_length,
            batch_size,
            dtype_val,
        )
    }

    /// 内核后端句柄。
    pub fn backend(&self) -> &Arc<MlxEncoderBackend> {
        &self.backend
    }

    /// 解析后的模型配置。
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// 批大小。
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
}

impl StateEncoder for MlxStateEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(states.len());
        for chunk in states.chunks(self.batch_size) {
            let inputs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let encodings = self
                .tokenizer
                .encode_batch(inputs, true)
                .map_err(|err| request_invalid(format!("mlx tokenizer failed: {err}")))?;
            let mut rows = encode_tokens_with_backend(
                self.backend.as_ref(),
                &self.config,
                &self.weights,
                &encodings,
                self.feature_dim,
            )?;
            out.append(&mut rows);
        }
        Ok(out)
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn name(&self) -> &str {
        "MlxStateEncoder"
    }
}
