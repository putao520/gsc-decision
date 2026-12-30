//! Intel Level Zero `StateEncoder` 实现（REQ-ENC-BACKENDS-4-AC09、REQ-ENC-TEXT-2）。

use std::path::Path;
use std::sync::Arc;

use gsc_decision_core::encoder::text::{encode_tokens_with_backend, load_tokenizer_and_config};
use gsc_decision_core::encoder::{resolve_model_dir, SafetensorsWeights, StateEncoder};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::{DType, ModelConfig};
use tokenizers::Tokenizer;

use crate::backend::IntelLevelZeroBackend;

/// `feature_dim` 下界（含）。
pub const MIN_INTEL_FEATURE_DIM: usize = 1;
/// `feature_dim` 上界（含）。
pub const MAX_INTEL_FEATURE_DIM: usize = 8192;
/// `encode_batch` 下界（含）。
pub const MIN_INTEL_BATCH_SIZE: usize = 1;
/// `encode_batch` 上界（含）。
pub const MAX_INTEL_BATCH_SIZE: usize = 4096;

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn internal_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::Internal, message)
}

pub(crate) fn parse_dtype(raw: &str) -> Result<DType, GscDecisionError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "float32" => Ok(DType::F32),
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        other => Err(request_invalid(format!(
            "DECISION_DTYPE must be one of ('float32', 'float16', 'bfloat16'), got '{other}'"
        ))),
    }
}

fn validate_common(
    feature_dim: usize,
    batch_size: usize,
    dtype: &str,
    encoder_kind: &str,
) -> Result<(DType, String), GscDecisionError> {
    if !(MIN_INTEL_FEATURE_DIM..=MAX_INTEL_FEATURE_DIM).contains(&feature_dim) {
        return Err(request_invalid(format!(
            "Intel feature_dim must be in {MIN_INTEL_FEATURE_DIM}..={MAX_INTEL_FEATURE_DIM}, got {feature_dim}"
        )));
    }
    if !(MIN_INTEL_BATCH_SIZE..=MAX_INTEL_BATCH_SIZE).contains(&batch_size) {
        return Err(request_invalid(format!(
            "Intel encode_batch must be in {MIN_INTEL_BATCH_SIZE}..={MAX_INTEL_BATCH_SIZE}, got {batch_size}"
        )));
    }
    // float16 / bfloat16 在 Intel 后端均合法（SafetensorsWeights 转为 f32，Level Zero 算子以 f32 计算）。
    let parsed_dtype = parse_dtype(dtype)?;
    let kind = encoder_kind.trim().to_ascii_lowercase();
    if kind != "causal" && kind != "encoder" {
        return Err(request_invalid(format!(
            "DECISION_ENCODER_KIND must be one of ('causal', 'encoder'), got '{encoder_kind}'"
        )));
    }
    Ok((parsed_dtype, kind))
}

/// Intel Level Zero Transformer 状态编码器（输出恒为 CPU f32 `[batch, feature_dim]`）。
///
/// 初始化顺序：先校验显式配置参数，再初始化 [`IntelLevelZeroBackend`]（无 Intel 驱动/设备
/// 立即 `BackendUnavailable`），最后加载模型 `config.json`/`tokenizer.json`/`*.safetensors`。
/// 推理全程经 `encode_tokens_with_backend` 在 Level Zero `KernelBackend` 上执行，不回退 CPU。
pub struct IntelStateEncoder {
    backend: Arc<IntelLevelZeroBackend>,
    config: ModelConfig,
    weights: SafetensorsWeights,
    tokenizer: Tokenizer,
    feature_dim: usize,
    max_length: Option<usize>,
    batch_size: usize,
    dtype: DType,
}

impl IntelStateEncoder {
    /// 从本地 HF 模型目录构造 Intel 编码器。
    pub fn from_model_dir(
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
        device_index: usize,
    ) -> Result<Self, GscDecisionError> {
        let (parsed_dtype, kind) = validate_common(feature_dim, batch_size, dtype, encoder_kind)?;
        let backend = Arc::new(IntelLevelZeroBackend::new(device_index)?);
        Self::finish_load(
            model_dir,
            feature_dim,
            &kind,
            max_length,
            batch_size,
            parsed_dtype,
            backend,
        )
    }

    /// 按模型 ID / HF 缓存 / 本地路径解析模型目录并构造（设备初始化先于模型目录 IO）。
    pub fn new(
        model_id: &str,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
        device_index: usize,
    ) -> Result<Self, GscDecisionError> {
        let (parsed_dtype, kind) = validate_common(feature_dim, batch_size, dtype, encoder_kind)?;
        let backend = Arc::new(IntelLevelZeroBackend::new(device_index)?);
        let model_dir = resolve_model_dir(model_id)?;
        Self::finish_load(
            &model_dir,
            feature_dim,
            &kind,
            max_length,
            batch_size,
            parsed_dtype,
            backend,
        )
    }

    fn finish_load(
        model_dir: &Path,
        feature_dim: usize,
        kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: DType,
        backend: Arc<IntelLevelZeroBackend>,
    ) -> Result<Self, GscDecisionError> {
        let (config, tokenizer) = load_tokenizer_and_config(model_dir, kind, max_length)?;
        let weights = SafetensorsWeights::from_model_dir(model_dir)?;
        Ok(Self {
            backend,
            config,
            weights,
            tokenizer,
            feature_dim,
            max_length,
            batch_size,
            dtype,
        })
    }

    /// 底层 Intel Level Zero 内核后端。
    pub fn backend(&self) -> &Arc<IntelLevelZeroBackend> {
        &self.backend
    }

    /// 解析后的模型结构配置。
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// 截断长度配置。
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// 编码批大小。
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// 配置的权重 dtype（推理算子统一 f32）。
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// 已加载的 f32 权重表。
    pub fn weights(&self) -> &SafetensorsWeights {
        &self.weights
    }
}

impl StateEncoder for IntelStateEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let mut rows = Vec::with_capacity(states.len());
        for chunk in states.chunks(self.batch_size) {
            let inputs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            // 隐私约束：错误消息只描述错误类型，不拼接输入 `state` 文本或可能回显文本的串。
            let encodings = self
                .tokenizer
                .encode_batch(inputs, true)
                .map_err(|_| request_invalid("tokenizer encode_batch failed"))?;
            if encodings.len() != chunk.len() {
                return Err(internal_error(format!(
                    "Intel tokenizer returned {} encodings for {} inputs",
                    encodings.len(),
                    chunk.len()
                )));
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
                return Err(internal_error(format!(
                    "Intel encoder produced invalid shape: expected [{}, {}]",
                    chunk.len(),
                    self.feature_dim
                )));
            }
            rows.extend(chunk_rows);
        }
        Ok(rows)
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn name(&self) -> &str {
        "IntelStateEncoder"
    }
}

impl std::fmt::Debug for IntelStateEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntelStateEncoder")
            .field("feature_dim", &self.feature_dim)
            .field("max_length", &self.max_length)
            .field("batch_size", &self.batch_size)
            .field("dtype", &self.dtype)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_validation_happens_before_device_or_fs() {
        for bad_dim in [0usize, 8193] {
            let err = IntelStateEncoder::from_model_dir(
                Path::new("/nonexistent-intel-model"),
                bad_dim,
                "encoder",
                Some(128),
                8,
                "float32",
                0,
            )
            .expect_err("bad feature_dim");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
        for bad_batch in [0usize, 4097] {
            let err = IntelStateEncoder::from_model_dir(
                Path::new("/nonexistent-intel-model"),
                64,
                "encoder",
                Some(128),
                bad_batch,
                "float32",
                0,
            )
            .expect_err("bad batch");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
        for bad_dtype in ["float64", "bf16", ""] {
            let err = IntelStateEncoder::from_model_dir(
                Path::new("/nonexistent-intel-model"),
                64,
                "encoder",
                Some(128),
                8,
                bad_dtype,
                0,
            )
            .expect_err("bad dtype");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
        for bad_kind in ["auto", "gpt2", ""] {
            let err = IntelStateEncoder::from_model_dir(
                Path::new("/nonexistent-intel-model"),
                64,
                bad_kind,
                Some(128),
                8,
                "float32",
                0,
            )
            .expect_err("bad kind");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
    }

    #[test]
    fn float16_and_bfloat16_configs_reach_device_init_and_fail_closed_without_intel() {
        if crate::availability().is_ok() {
            return;
        }
        for dtype in ["float32", "float16", "bfloat16"] {
            let err = IntelStateEncoder::from_model_dir(
                Path::new("/nonexistent-intel-model"),
                64,
                "encoder",
                Some(128),
                4,
                dtype,
                0,
            )
            .expect_err("no Intel GPU must fail at device init before model dir IO");
            assert_eq!(err.code, ErrorCode::BackendUnavailable, "{}", err.message);
            assert_eq!(
                IntelStateEncoder::new(
                    "/nonexistent-intel-model",
                    64,
                    "encoder",
                    Some(128),
                    4,
                    dtype,
                    0,
                )
                .expect_err("new also fails at device init")
                .code,
                ErrorCode::BackendUnavailable
            );
        }
    }
}
