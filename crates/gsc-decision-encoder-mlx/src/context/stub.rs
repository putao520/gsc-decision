//! 非 Apple Silicon 平台的 MLX 上下文桩：不链接 mlx-rs，全部请求显式 fail-closed
//! （REQ-ENC-BACKENDS-4-AC04、REQ-GPU-DEVICE-1-AC02）。

use gsc_decision_core::error::GscDecisionError;
use gsc_decision_core::kernels::DType;

use crate::platform_unsupported_message;
use crate::util::backend_unavailable;

/// 非 Apple 平台的占位上下文（不含任何 MLX 类型）。
pub(super) struct PlatformContext {
    _dtype: DType,
}

impl PlatformContext {
    pub(super) fn create(dtype: DType) -> Self {
        Self { _dtype: dtype }
    }
}

pub(super) fn require_available(_ctx: &PlatformContext) -> Result<(), GscDecisionError> {
    Err(unavailable())
}

pub(super) fn is_available(_ctx: &PlatformContext) -> bool {
    false
}

pub(super) fn unavailable_reason(_ctx: &PlatformContext) -> Option<String> {
    Some(unavailable().message)
}

pub(super) fn device_name(_ctx: &PlatformContext) -> String {
    "unavailable".to_string()
}

fn unavailable() -> GscDecisionError {
    backend_unavailable(platform_unsupported_message())
}

pub(super) fn matmul(
    _ctx: &PlatformContext,
    _a: &[f32],
    _m: usize,
    _k: usize,
    _b: &[f32],
    _n: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear(
    _ctx: &PlatformContext,
    _x: &[f32],
    _rows: usize,
    _in_dim: usize,
    _weight: &[f32],
    _out_dim: usize,
    _bias: Option<&[f32]>,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn bilinear(
    _ctx: &PlatformContext,
    _a: &[f32],
    _b: &[f32],
    _k: usize,
    _dim: usize,
    _scale: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn embedding(
    _ctx: &PlatformContext,
    _table: &[f32],
    _dim: usize,
    _index: u32,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn softmax_rows(
    _ctx: &PlatformContext,
    _x: &[f32],
    _rows: usize,
    _cols: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn sigmoid(_ctx: &PlatformContext, _x: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn layer_norm(
    _ctx: &PlatformContext,
    _x: &[f32],
    _rows: usize,
    _dim: usize,
    _weight: &[f32],
    _bias: &[f32],
    _eps: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn rms_norm(
    _ctx: &PlatformContext,
    _x: &[f32],
    _rows: usize,
    _dim: usize,
    _weight: &[f32],
    _eps: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn gelu(
    _ctx: &PlatformContext,
    _x: &[f32],
    _tanh_approximate: bool,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn silu(_ctx: &PlatformContext, _x: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn swiglu(
    _ctx: &PlatformContext,
    _gate: &[f32],
    _up: &[f32],
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn geglu(
    _ctx: &PlatformContext,
    _gate: &[f32],
    _up: &[f32],
    _tanh_approximate: bool,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rope(
    _ctx: &PlatformContext,
    _x: &[f32],
    _position: usize,
    _num_heads: usize,
    _head_dim: usize,
    _theta: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    _ctx: &PlatformContext,
    _q: &[f32],
    _k: &[f32],
    _v: &[f32],
    _seq_q: usize,
    _seq_k: usize,
    _num_heads: usize,
    _num_kv_heads: usize,
    _head_dim: usize,
    _causal: bool,
    _scale: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn masked_mean_pool(
    _ctx: &PlatformContext,
    _hidden: &[f32],
    _seq: usize,
    _hidden_size: usize,
    _mask: Option<&[f32]>,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn project_features(
    _ctx: &PlatformContext,
    _hidden: &[f32],
    _hidden_dim: usize,
    _feature_dim: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}

pub(super) fn residual_add(
    _ctx: &PlatformContext,
    _x: &[f32],
    _residual: &[f32],
) -> Result<Vec<f32>, GscDecisionError> {
    Err(unavailable())
}
