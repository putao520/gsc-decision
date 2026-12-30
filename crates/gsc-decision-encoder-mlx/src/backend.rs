//! `MlxEncoderBackend`：在独占 [`MlxWorker`] 上执行 MLX 原语的 `KernelBackend` 适配。
//!
//! `KernelBackend` 为 `Send + Sync`，而 `MlxContext`（含 `mlx_rs::Array`/`Stream`）只能在
//! worker 线程使用，因此重算子全部把所有权 `Vec` 送入 worker 执行并取回 f32 结果；
//! 纯标量/后处理的非 Result 原地方法在 host 确定性执行（不做任何 CPU GEMM/attention 回退）。

use std::sync::Arc;

use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::ops;
use gsc_decision_core::kernels::{DType, KernelBackend};

use crate::context::MlxContext;
use crate::util::{
    backend_unavailable, check_2d, check_eps, check_vector, dim_i32, request_invalid,
};
use crate::worker::MlxWorker;

/// MLX 内核后端（`name() = "mlx"`），支持 F32 / BF16 / F16，设备恒为 Apple Silicon Metal。
pub struct MlxEncoderBackend {
    worker: Arc<MlxWorker>,
    dtype: DType,
}

impl std::fmt::Debug for MlxEncoderBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxEncoderBackend")
            .field("dtype", &self.dtype)
            .field("device", &self.worker.device_name())
            .field("available", &self.worker.is_available())
            .finish_non_exhaustive()
    }
}

fn copy_into(dst: &mut [f32], src: Vec<f32>) -> Result<(), GscDecisionError> {
    if dst.len() != src.len() {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "MLX kernel output length mismatch: expected {}, got {}",
                dst.len(),
                src.len()
            ),
        ));
    }
    dst.copy_from_slice(&src);
    Ok(())
}

impl MlxEncoderBackend {
    /// 在指定 Metal 设备（Apple Silicon 仅索引 0）与计算 dtype 上构造后端。
    ///
    /// 非 Apple 平台立即返回 `ErrorCode::BackendUnavailable`，不链接 MLX、不回退 CPU。
    pub fn new(device_index: usize, dtype: DType) -> Result<Self, GscDecisionError> {
        if device_index != 0 {
            return Err(backend_unavailable(format!(
                "MLX Metal device index {device_index} is unavailable: Apple Silicon exposes \
                 a single Metal GPU device at index 0"
            )));
        }
        let worker = MlxWorker::spawn(dtype)?;
        Ok(Self { worker, dtype })
    }

    /// 默认设备 0 + `float32`。
    pub fn new_default() -> Result<Self, GscDecisionError> {
        Self::new(0, DType::F32)
    }

    /// 默认设备 0 + 指定 dtype。
    pub fn try_new(dtype: DType) -> Result<Self, GscDecisionError> {
        Self::new(0, dtype)
    }

    #[allow(dead_code)]
    pub(crate) fn from_worker_for_test(worker: Arc<MlxWorker>, dtype: DType) -> Self {
        Self { worker, dtype }
    }

    /// 当前计算精度。
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// 底层独占 worker 句柄。
    pub fn worker(&self) -> &Arc<MlxWorker> {
        &self.worker
    }
}

impl KernelBackend for MlxEncoderBackend {
    fn name(&self) -> &str {
        "mlx"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
    }

    fn supports_device(&self) -> bool {
        self.worker.is_available()
    }

    fn matmul(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_2d("matmul A", m, k, a.len())?;
        check_2d("matmul B", k, n, b.len())?;
        dim_i32("matmul m", m)?;
        dim_i32("matmul k", k)?;
        dim_i32("matmul n", n)?;
        let a = a.to_vec();
        let b = b.to_vec();
        self.worker
            .execute(move |ctx: &MlxContext| ctx.matmul(&a, m, k, &b, n))
    }

    fn linear(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        weight: &[f32],
        out_dim: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_2d("linear x", rows, in_dim, x.len())?;
        check_2d("linear weight", out_dim, in_dim, weight.len())?;
        if let Some(b) = bias {
            check_vector("linear bias", out_dim, b.len())?;
        }
        let x = x.to_vec();
        let weight = weight.to_vec();
        let bias = bias.map(<[f32]>::to_vec);
        self.worker
            .execute(move |ctx| ctx.linear(&x, rows, in_dim, &weight, out_dim, bias.as_deref()))
    }

    fn bilinear(
        &self,
        a: &[f32],
        b: &[f32],
        k: usize,
        dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let a = a.to_vec();
        let b = b.to_vec();
        self.worker
            .execute(move |ctx| ctx.bilinear(&a, &b, k, dim, scale))
    }

    fn embedding(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        // 单行切片拷贝是确定性 host 索引，避免每 token 一次 worker/Metal 往返。
        ops::embedding(table, dim, index)
    }

    fn softmax_rows(&self, x: &mut [f32], rows: usize, cols: usize) {
        let expected = rows
            .checked_mul(cols)
            .expect("softmax_rows: dimension overflow");
        assert_eq!(
            x.len(),
            expected,
            "softmax_rows: x length must equal rows * cols"
        );
        if cols == 0 {
            return;
        }
        for row in x.chunks_mut(cols) {
            ops::softmax_f32(row);
        }
    }

    fn sigmoid_inplace(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = ops::sigmoid(*v);
        }
    }

    fn layer_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError> {
        check_2d("layer_norm x", rows, dim, x.len())?;
        check_vector("layer_norm weight", dim, weight.len())?;
        check_vector("layer_norm bias", dim, bias.len())?;
        check_eps("layer_norm", eps)?;
        let x_in = x.to_vec();
        let w = weight.to_vec();
        let b = bias.to_vec();
        let out = self
            .worker
            .execute(move |ctx| ctx.layer_norm(&x_in, rows, dim, &w, &b, eps))?;
        copy_into(x, out)
    }

    fn rms_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError> {
        check_2d("rms_norm x", rows, dim, x.len())?;
        check_vector("rms_norm weight", dim, weight.len())?;
        check_eps("rms_norm", eps)?;
        let x_in = x.to_vec();
        let w = weight.to_vec();
        let out = self
            .worker
            .execute(move |ctx| ctx.rms_norm(&x_in, rows, dim, &w, eps))?;
        copy_into(x, out)
    }

    fn gelu(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = ops::gelu(*v);
        }
    }

    fn gelu_tanh(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = ops::gelu_tanh(*v);
        }
    }

    fn silu(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = ops::silu(*v);
        }
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError> {
        if gate.len() != up.len() {
            return Err(request_invalid(format!(
                "swiglu length mismatch: gate {} vs up {}",
                gate.len(),
                up.len()
            )));
        }
        let g = gate.to_vec();
        let u = up.to_vec();
        let out = self.worker.execute(move |ctx| ctx.swiglu(&g, &u))?;
        copy_into(gate, out)
    }

    fn geglu(
        &self,
        gate: &mut [f32],
        up: &[f32],
        tanh_approximate: bool,
    ) -> Result<(), GscDecisionError> {
        if gate.len() != up.len() {
            return Err(request_invalid(format!(
                "geglu length mismatch: gate {} vs up {}",
                gate.len(),
                up.len()
            )));
        }
        let g = gate.to_vec();
        let u = up.to_vec();
        let out = self
            .worker
            .execute(move |ctx| ctx.geglu(&g, &u, tanh_approximate))?;
        copy_into(gate, out)
    }

    fn rope(&self, x: &mut [f32], position: usize, num_heads: usize, head_dim: usize, theta: f32) {
        ops::rope(x, position, num_heads, head_dim, theta);
    }

    fn attention(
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
    ) -> Result<Vec<f32>, GscDecisionError> {
        let q = q.to_vec();
        let k = k.to_vec();
        let v = v.to_vec();
        self.worker.execute(move |ctx| {
            ctx.attention(
                &q,
                &k,
                &v,
                seq_q,
                seq_k,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            )
        })
    }

    fn masked_mean_pool(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Vec<f32> {
        ops::masked_mean_pool(hidden, seq, hidden_size, mask)
    }

    fn project_features(&self, hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
        ops::project_features(hidden, hidden_dim, feature_dim)
    }

    fn residual_add(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
        if x.len() != residual.len() {
            return Err(request_invalid(format!(
                "residual_add length mismatch: x {} vs residual {}",
                x.len(),
                residual.len()
            )));
        }
        let x_in = x.to_vec();
        let r_in = residual.to_vec();
        let out = self
            .worker
            .execute(move |ctx| ctx.residual_add(&x_in, &r_in))?;
        copy_into(x, out)
    }
}
