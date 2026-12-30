//! MLX 执行上下文（必须在其所属独占 worker 线程内创建与使用）。
//!
//! - Apple Silicon（macOS aarch64）：[`apple`] 模块持有 `mlx_rs::Device`/`Stream`
//!   并执行全部 MLX 原语；
//! - 其他平台：[`stub`] 模块不链接 MLX，全部原语返回显式
//!   `ErrorCode::BackendUnavailable`（REQ-ENC-BACKENDS-4-AC04）。

use gsc_decision_core::kernels::DType;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod stub;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
use stub as platform;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use apple as platform;

/// MLX 独占上下文（`!Send` / `!Sync`，只能由专用 worker 线程持有）。
///
/// 构造由 worker 线程完成；Apple 平台上的 Metal 初始化失败会记录在上下文里，
/// 通过 [`MlxContext::require_available`] 显式暴露，worker 本身仍可执行不触碰 MLX
/// 的纯 Rust job（便于隔离测试）。
pub struct MlxContext {
    inner: platform::PlatformContext,
}

// 部分非 Result 的 KernelBackend 标量/后处理在 backend 层走确定性 host 实现，
// 此处保留完整 MlxContext 原语面（Apple 上仍提供对应 MLX 算子）。
#[allow(dead_code)]
impl MlxContext {
    /// 在调用线程创建上下文（只能由 worker 线程调用）。
    pub(crate) fn create(dtype: DType) -> Self {
        Self {
            inner: platform::PlatformContext::create(dtype),
        }
    }

    /// 校验 MLX/Metal 是否可用；不可用时返回明确 `BACKEND_UNAVAILABLE`。
    pub(crate) fn require_available(&self) -> Result<(), gsc_decision_core::GscDecisionError> {
        platform::require_available(&self.inner)
    }

    /// 当前线程的 MLX 上下文是否可以执行 MLX 原语。
    pub(crate) fn is_available(&self) -> bool {
        platform::is_available(&self.inner)
    }

    /// 不可用原因（可用时 `None`）。
    pub(crate) fn unavailable_reason(&self) -> Option<String> {
        platform::unavailable_reason(&self.inner)
    }

    /// 设备描述（用于 fingerprint；不可用时返回 `"unavailable"`）。
    pub(crate) fn device_name(&self) -> String {
        platform::device_name(&self.inner)
    }

    // 以下原语仅在 worker 线程内被调用；Apple 实现在 context/apple.rs，
    // 非 Apple 实现在 context/stub.rs（返回 BackendUnavailable）。

    pub(crate) fn matmul(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::matmul(&self.inner, a, m, k, b, n)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        weight: &[f32],
        out_dim: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::linear(&self.inner, x, rows, in_dim, weight, out_dim, bias)
    }

    pub(crate) fn bilinear(
        &self,
        a: &[f32],
        b: &[f32],
        k: usize,
        dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::bilinear(&self.inner, a, b, k, dim, scale)
    }

    pub(crate) fn embedding(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::embedding(&self.inner, table, dim, index)
    }

    pub(crate) fn softmax_rows(
        &self,
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::softmax_rows(&self.inner, x, rows, cols)
    }

    pub(crate) fn sigmoid(
        &self,
        x: &[f32],
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::sigmoid(&self.inner, x)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::layer_norm(&self.inner, x, rows, dim, weight, bias, eps)
    }

    pub(crate) fn rms_norm(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::rms_norm(&self.inner, x, rows, dim, weight, eps)
    }

    pub(crate) fn gelu(&self, x: &[f32]) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::gelu(&self.inner, x, false)
    }

    pub(crate) fn gelu_tanh(
        &self,
        x: &[f32],
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::gelu(&self.inner, x, true)
    }

    pub(crate) fn silu(&self, x: &[f32]) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::silu(&self.inner, x)
    }

    pub(crate) fn swiglu(
        &self,
        gate: &[f32],
        up: &[f32],
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::swiglu(&self.inner, gate, up)
    }

    pub(crate) fn geglu(
        &self,
        gate: &[f32],
        up: &[f32],
        tanh_approximate: bool,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::geglu(&self.inner, gate, up, tanh_approximate)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope(
        &self,
        x: &[f32],
        position: usize,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::rope(&self.inner, x, position, num_heads, head_dim, theta)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::attention(
            &self.inner,
            q,
            k,
            v,
            seq_q,
            seq_k,
            num_heads,
            num_kv_heads,
            head_dim,
            causal,
            scale,
        )
    }

    pub(crate) fn masked_mean_pool(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::masked_mean_pool(&self.inner, hidden, seq, hidden_size, mask)
    }

    pub(crate) fn project_features(
        &self,
        hidden: &[f32],
        hidden_dim: usize,
        feature_dim: usize,
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::project_features(&self.inner, hidden, hidden_dim, feature_dim)
    }

    pub(crate) fn residual_add(
        &self,
        x: &[f32],
        residual: &[f32],
    ) -> Result<Vec<f32>, gsc_decision_core::GscDecisionError> {
        platform::residual_add(&self.inner, x, residual)
    }
}
