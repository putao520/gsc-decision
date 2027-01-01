//! CUDA 文本状态编码器（`CudaStateEncoder`，REQ-ENC-BACKENDS-4-AC03、
//! REQ-ENC-TEXT-2-AC01、REQ-KERNEL-STACK-5-AC02、REQ-GPU-DEVICE-1-AC02）。
//!
//! 加载 HF 模型目录（`config.json` + `tokenizer.json` + `*.safetensors` 或分片
//! `model.safetensors.index.json`），在 [`CudaEncoderBackend`]（自研 NVRTC 内核）上
//! 经 core `encode_tokens_with_backend` 执行 Transformer 图、masked mean pooling 与
//! 固定投影，输出恒为 CPU f32 `[batch, feature_dim]`。
//!
//! fail-closed（REQ-GPU-DEVICE-1-AC02）：显式 `cuda` 后端在驱动缺失、NVRTC 缺失、
//! 设备越界或 compute capability < 5.0（sm_50 门）时返回
//! [`ErrorCode::BackendUnavailable`]，绝不回退 CPU；参数/架构/权重缺失错误返回
//! [`ErrorCode::RequestInvalid`]。

use std::path::Path;
use std::sync::Arc;

use gsc_decision_core::encoder::text::{encode_tokens_with_backend, load_tokenizer_and_config};
use gsc_decision_core::encoder::{resolve_model_dir, SafetensorsWeights, StateEncoder};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::{Arch, DType, KernelBackend, ModelConfig};
use tokenizers::Tokenizer;

use crate::backend::CudaEncoderBackend;
use crate::probe::MIN_CUDA_COMPUTE_MAJOR;

/// `feature_dim` 下界（含）。
pub const MIN_CUDA_FEATURE_DIM: usize = 1;

/// `feature_dim` 上界（含）。
pub const MAX_CUDA_FEATURE_DIM: usize = 8192;

/// `encode_batch` 下界（含）。
pub const MIN_CUDA_BATCH_SIZE: usize = 1;

/// `encode_batch` 上界（含）。
pub const MAX_CUDA_BATCH_SIZE: usize = 4096;

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn backend_unavailable(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

fn parse_dtype(raw: &str) -> Result<DType, GscDecisionError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "float32" => Ok(DType::F32),
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        other => Err(request_invalid(format!(
            "DECISION_DTYPE must be one of ('float32', 'float16', 'bfloat16'), got '{other}'"
        ))),
    }
}

fn validate_encoder_kind(encoder_kind: &str) -> Result<String, GscDecisionError> {
    let kind = encoder_kind.trim().to_ascii_lowercase();
    match kind.as_str() {
        "causal" | "encoder" => Ok(kind),
        other => Err(request_invalid(format!(
            "DECISION_ENCODER_KIND must be one of ('causal', 'encoder'), got '{other}'"
        ))),
    }
}

fn has_safetensors_weights(model_dir: &Path) -> Result<bool, GscDecisionError> {
    if model_dir.join("model.safetensors.index.json").is_file() {
        return Ok(true);
    }
    let entries = std::fs::read_dir(model_dir).map_err(|err| {
        request_invalid(format!(
            "cannot read model directory {}: {err}",
            model_dir.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            request_invalid(format!(
                "cannot read entry in model directory {}: {err}",
                model_dir.display()
            ))
        })?;
        if entry
            .path()
            .extension()
            .map(|ext| ext == "safetensors")
            .unwrap_or(false)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// CUDA 文本状态编码器：持有 CUDA 内核后端、模型配置、safetensors 权重与 tokenizer。
///
/// 精度说明（REQ-GPU-PRECISION-2）：`float32` / `float16` / `bfloat16` 权重统一以 f32
/// 载入并在 CUDA 内核中以 f32 累加执行（`CudaEncoderBackend::supports_dtype` 对三者
/// 均返回 true），编码输出恒为 CPU f32。
pub struct CudaStateEncoder {
    backend: Arc<CudaEncoderBackend>,
    config: ModelConfig,
    weights: SafetensorsWeights,
    tokenizer: Tokenizer,
    feature_dim: usize,
    max_length: Option<usize>,
    batch_size: usize,
    dtype: DType,
    pad_token_id: Option<u32>,
}

impl std::fmt::Debug for CudaStateEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaStateEncoder")
            .field("device_index", &self.backend.device_index())
            .field("device_name", &self.backend.device_name())
            .field("compute_capability", &self.backend.compute_capability())
            .field("gemm_impl", &self.backend.gemm_impl())
            .field("config", &self.config)
            .field("feature_dim", &self.feature_dim)
            .field("max_length", &self.max_length)
            .field("batch_size", &self.batch_size)
            .field("dtype", &self.dtype)
            .field("pad_token_id", &self.pad_token_id)
            .finish_non_exhaustive()
    }
}

impl CudaStateEncoder {
    /// 从本地 HF 模型目录构造 CUDA 编码器（fail-closed，不回退 CPU）。
    ///
    /// - `feature_dim` 必须在 `1..=8192`；`batch_size` 必须在 `1..=4096`；
    /// - `dtype` 必须为 `"float32"` / `"float16"` / `"bfloat16"`；
    /// - `encoder_kind` 必须为 `"causal"`（GPT-2/Llama/Gemma）或 `"encoder"`（BERT 类）；
    /// - 显式设备必须满足驱动/NVRTC 可用且 compute capability >= 8.0。
    pub fn from_model_dir(
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
        device_index: usize,
    ) -> Result<Self, GscDecisionError> {
        let (parsed_dtype, kind) =
            Self::check_params(feature_dim, batch_size, dtype, encoder_kind)?;
        let backend = Self::init_backend(device_index, parsed_dtype)?;
        Self::assemble(
            backend,
            model_dir,
            feature_dim,
            kind,
            max_length,
            batch_size,
            parsed_dtype,
        )
    }

    /// 按模型 ID / HF 缓存 / 目录路径解析模型目录后构造（`resolve_model_dir`）。
    /// 先校验参数与 CUDA 设备（显式设备不可用返回 `BackendUnavailable`），再解析模型目录。
    pub fn new(
        model_id: &str,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
        device_index: usize,
    ) -> Result<Self, GscDecisionError> {
        let (parsed_dtype, kind) =
            Self::check_params(feature_dim, batch_size, dtype, encoder_kind)?;
        let backend = Self::init_backend(device_index, parsed_dtype)?;
        let model_dir = resolve_model_dir(model_id)?;
        Self::assemble(
            backend,
            &model_dir,
            feature_dim,
            kind,
            max_length,
            batch_size,
            parsed_dtype,
        )
    }

    fn check_params(
        feature_dim: usize,
        batch_size: usize,
        dtype: &str,
        encoder_kind: &str,
    ) -> Result<(DType, String), GscDecisionError> {
        if !(MIN_CUDA_FEATURE_DIM..=MAX_CUDA_FEATURE_DIM).contains(&feature_dim) {
            return Err(request_invalid(format!(
                "CUDA feature_dim must be in {MIN_CUDA_FEATURE_DIM}..={MAX_CUDA_FEATURE_DIM}, got {feature_dim}"
            )));
        }
        if !(MIN_CUDA_BATCH_SIZE..=MAX_CUDA_BATCH_SIZE).contains(&batch_size) {
            return Err(request_invalid(format!(
                "CUDA encode_batch must be in {MIN_CUDA_BATCH_SIZE}..={MAX_CUDA_BATCH_SIZE}, got {batch_size}"
            )));
        }
        let parsed_dtype = parse_dtype(dtype)?;
        let kind = validate_encoder_kind(encoder_kind)?;
        Ok((parsed_dtype, kind))
    }

    fn init_backend(
        device_index: usize,
        parsed_dtype: DType,
    ) -> Result<Arc<CudaEncoderBackend>, GscDecisionError> {
        let backend = Arc::new(CudaEncoderBackend::new(device_index)?);
        let (major, minor) = backend.compute_capability();
        if major < MIN_CUDA_COMPUTE_MAJOR {
            return Err(backend_unavailable(format!(
                "CUDA device {device_index} compute capability {major}.{minor} is below sm_80 (8.0) \
                 required by CUDA/cuTile Tensor Core kernels; choose an SM80+ GPU or another backend"
            )));
        }
        if !backend.supports_dtype(parsed_dtype) {
            return Err(backend_unavailable(format!(
                "CUDA device {device_index} does not support requested dtype {parsed_dtype:?}"
            )));
        }
        Ok(backend)
    }

    fn assemble(
        backend: Arc<CudaEncoderBackend>,
        model_dir: &Path,
        feature_dim: usize,
        kind: String,
        max_length: Option<usize>,
        batch_size: usize,
        parsed_dtype: DType,
    ) -> Result<Self, GscDecisionError> {
        let (config, tokenizer) = load_tokenizer_and_config(model_dir, &kind, max_length)?;
        let is_bert = config.arch == Arch::Bert;
        if (kind == "encoder") != is_bert {
            return Err(request_invalid(format!(
                "DECISION_ENCODER_KIND='{kind}' does not match model architecture {:?}: \
                 'encoder' requires bert-like encoder-only architecture, 'causal' requires \
                 gpt2/llama/gemma causal architecture",
                config.arch
            )));
        }

        if !has_safetensors_weights(model_dir)? {
            return Err(request_invalid(format!(
                "model directory {} contains no *.safetensors files or model.safetensors.index.json",
                model_dir.display()
            )));
        }
        let weights = SafetensorsWeights::from_model_dir(model_dir)?;
        let pad_token_id = tokenizer
            .get_padding()
            .map(|params| params.pad_id)
            .or_else(|| tokenizer.token_to_id("[PAD]"));

        Ok(Self {
            backend,
            config,
            weights,
            tokenizer,
            feature_dim,
            max_length,
            batch_size,
            dtype: parsed_dtype,
            pad_token_id,
        })
    }

    /// 底层 CUDA 内核后端。
    pub fn backend(&self) -> &Arc<CudaEncoderBackend> {
        &self.backend
    }

    /// 解析后的模型结构配置。
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// 截断长度（`None` 表示不配置额外截断）。
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// tokenizer 的 pad token id（无显式 pad 配置时尝试 `[PAD]`）。
    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    /// 配置的权重精度标签。
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// 编码分块大小。
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// 加载的 safetensors 权重表。
    pub fn weights(&self) -> &SafetensorsWeights {
        &self.weights
    }
}

impl StateEncoder for CudaStateEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let mut rows = Vec::with_capacity(states.len());
        for chunk in states.chunks(self.batch_size) {
            let inputs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let encodings = self
                .tokenizer
                .encode_batch(inputs, true)
                .map_err(|err| request_invalid(format!("tokenizer encode_batch failed: {err}")))?;
            if encodings.len() != chunk.len() {
                return Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    format!(
                        "CUDA tokenizer returned {} encodings for {} inputs",
                        encodings.len(),
                        chunk.len()
                    ),
                ));
            }
            let chunk_rows = encode_tokens_with_backend(
                self.backend.as_ref(),
                &self.config,
                &self.weights,
                &encodings,
                self.feature_dim,
            )?;
            if chunk_rows.len() != chunk.len()
                || chunk_rows.iter().any(|row| row.len() != self.feature_dim)
            {
                return Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    format!(
                        "CUDA encoder produced invalid shape: expected [{}, {}]",
                        chunk.len(),
                        self.feature_dim
                    ),
                ));
            }
            rows.extend(chunk_rows);
        }
        if rows.len() != states.len() {
            return Err(GscDecisionError::new(
                ErrorCode::Internal,
                format!(
                    "CUDA encoder row count mismatch: expected {}, got {}",
                    states.len(),
                    rows.len()
                ),
            ));
        }
        Ok(rows)
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn name(&self) -> &str {
        "CudaStateEncoder"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::cuda_backend_available;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn cuda_state_encoder_is_send_and_sync() {
        assert_send_sync::<CudaStateEncoder>();
    }

    #[test]
    fn invalid_feature_dim_rejected_as_request_invalid_before_device() {
        for dim in [0usize, 8193] {
            let err = CudaStateEncoder::from_model_dir(
                Path::new("/nonexistent-cuda-model"),
                dim,
                "encoder",
                Some(256),
                16,
                "float32",
                0,
            )
            .expect_err("invalid feature_dim must fail");
            assert_eq!(err.code, ErrorCode::RequestInvalid, "{err}");
        }
    }

    #[test]
    fn invalid_batch_size_rejected_as_request_invalid_before_device() {
        for batch in [0usize, 4097] {
            let err = CudaStateEncoder::from_model_dir(
                Path::new("/nonexistent-cuda-model"),
                64,
                "encoder",
                Some(256),
                batch,
                "float32",
                0,
            )
            .expect_err("invalid batch_size must fail");
            assert_eq!(err.code, ErrorCode::RequestInvalid, "{err}");
        }
    }

    #[test]
    fn invalid_dtype_and_encoder_kind_rejected_as_request_invalid() {
        for dtype in ["float64", "fp32", "bf16", ""] {
            let err = CudaStateEncoder::from_model_dir(
                Path::new("/nonexistent-cuda-model"),
                64,
                "encoder",
                Some(256),
                16,
                dtype,
                0,
            )
            .expect_err("invalid dtype must fail");
            assert_eq!(err.code, ErrorCode::RequestInvalid, "{err}");
        }
        let err = CudaStateEncoder::from_model_dir(
            Path::new("/nonexistent-cuda-model"),
            64,
            "auto",
            Some(256),
            16,
            "float32",
            0,
        )
        .expect_err("invalid encoder_kind must fail");
        assert_eq!(err.code, ErrorCode::RequestInvalid, "{err}");
    }

    #[test]
    fn explicit_unavailable_or_out_of_range_device_is_backend_unavailable() {
        // 设备索引 9999 不可能是真实可用卡（驱动缺失/越界/SM<80 均映射为 BackendUnavailable）。
        let err = CudaStateEncoder::from_model_dir(
            Path::new("/nonexistent-cuda-model"),
            64,
            "encoder",
            Some(256),
            16,
            "float32",
            9999,
        )
        .expect_err("device_index=9999 must fail");
        assert_eq!(err.code, ErrorCode::BackendUnavailable, "{err}");
    }

    #[test]
    fn without_sm80_cuda_backend_construction_fails_closed() {
        if !cuda_backend_available() {
            let err = CudaStateEncoder::from_model_dir(
                Path::new("/nonexistent-cuda-model"),
                64,
                "causal",
                Some(128),
                4,
                "float32",
                0,
            )
            .expect_err("cuda must fail closed when no sm_50+ GPU is available");
            assert_eq!(err.code, ErrorCode::BackendUnavailable, "{err}");
            assert!(!err.message.is_empty());
        }
        // `new` 对不存在的模型 ID 永不 panic，只返回显式错误。
        let missing = CudaStateEncoder::new(
            "/nonexistent/local/model/path",
            64,
            "causal",
            Some(128),
            4,
            "float32",
            0,
        );
        assert!(missing.is_err());
    }
}
