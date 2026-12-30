//! CPU 自研 SIMD 内核与显式线程池（REQ-KERNEL-STACK-5-AC03）。
//!
//! ISA 分派说明：x86_64 运行期检测 `avx512f` / `avx2`+`fma` 后分派到对应的
//! `#[target_feature]` 内联微内核；aarch64 使用基线 NEON；其余架构或特性缺失时走
//! 标量累加路径。标量路径是 ISA 分派的一环（硬件能力选择），不是业务语义回退。
//!
//! GEMM 采用分块（MB/NB）+ k 内层广播累加；softmax/norm 采用 f64 累加保证数值稳定。

use crate::error::{ErrorCode, GscDecisionError};

use super::{DType, KernelBackend};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// 并行 map_rows 的触发阈值：元素数低于该值走单线程，避免小任务线程创建开销。
const PARALLEL_MIN_ELEMENTS: usize = 16_384;
const GEMM_BLOCK_M: usize = 32;
const GEMM_BLOCK_N: usize = 64;

/// 返回操作系统报告的并行度；无法获取时按单线程（系统查询，不是业务语义回退）。
pub fn default_threads() -> usize {
    match std::thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(_) => 1,
    }
}

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn check_2d(
    name: &str,
    rows: usize,
    cols: usize,
    actual_len: usize,
) -> Result<usize, GscDecisionError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| request_invalid(format!("{name}: dimension overflow ({rows} x {cols})")))?;
    if actual_len != expected {
        return Err(request_invalid(format!(
            "{name}: expected {expected} elements ({rows} x {cols}), got {actual_len}"
        )));
    }
    Ok(expected)
}

fn check_vector(name: &str, expected: usize, actual: usize) -> Result<(), GscDecisionError> {
    if expected != actual {
        return Err(request_invalid(format!(
            "{name}: expected {expected} elements, got {actual}"
        )));
    }
    Ok(())
}

fn check_eps(name: &str, eps: f32) -> Result<(), GscDecisionError> {
    if !(eps.is_finite() && eps > 0.0) {
        return Err(request_invalid(format!(
            "{name}: eps must be positive finite, got {eps}"
        )));
    }
    Ok(())
}

/// CPU 内核后端。`threads` 为显式线程数，`0` 表示取操作系统默认并行度。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuKernelBackend {
    /// 解析后的并行度（`>= 1`）。
    pub threads: usize,
}

impl CpuKernelBackend {
    /// 构造 CPU 后端；`threads == 0` 使用 [`default_threads`]。
    pub fn new(threads: usize) -> Self {
        let resolved = if threads == 0 {
            default_threads()
        } else {
            threads
        };
        Self { threads: resolved }
    }
}

impl Default for CpuKernelBackend {
    fn default() -> Self {
        Self::new(0)
    }
}

impl KernelBackend for CpuKernelBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::BF16)
    }

    fn supports_device(&self) -> bool {
        true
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
        let c_len = m
            .checked_mul(n)
            .ok_or_else(|| request_invalid("matmul C: dimension overflow"))?;
        let mut c = vec![0.0f32; c_len];
        gemm_dispatch(a, m, k, b, n, &mut c);
        Ok(c)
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
        let wt_len = check_2d("linear weight", out_dim, in_dim, weight.len())?;
        if let Some(b) = bias {
            check_vector("linear bias", out_dim, b.len())?;
        }
        if out_dim == 0 {
            return Ok(Vec::new());
        }
        // weight 是 [out, in]；转置为 [in, out] 后走 SIMD GEMM。
        let mut wt = vec![0.0f32; wt_len];
        for o in 0..out_dim {
            let wrow = &weight[o * in_dim..(o + 1) * in_dim];
            for (p, wv) in wrow.iter().enumerate() {
                wt[p * out_dim + o] = *wv;
            }
        }
        let mut out = self.matmul(x, rows, in_dim, &wt, out_dim)?;
        if let Some(b) = bias {
            for row in out.chunks_mut(out_dim) {
                for (o, v) in row.iter_mut().enumerate() {
                    *v += b[o];
                }
            }
        }
        Ok(out)
    }

    fn bilinear(
        &self,
        a: &[f32],
        b: &[f32],
        k: usize,
        dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_vector("bilinear a", dim, a.len())?;
        check_2d("bilinear b", k, dim, b.len())?;
        if !scale.is_finite() {
            return Err(request_invalid(format!(
                "bilinear scale must be finite, got {scale}"
            )));
        }
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let row = &b[i * dim..(i + 1) * dim];
            out.push((dot_f64(a, row) * scale as f64) as f32);
        }
        Ok(out)
    }

    fn embedding(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        if dim == 0 {
            return Err(request_invalid("embedding: dim must be > 0"));
        }
        if !table.len().is_multiple_of(dim) {
            return Err(request_invalid(format!(
                "embedding table length {} is not divisible by dim {dim}",
                table.len()
            )));
        }
        let vocab = table.len() / dim;
        let idx = index as usize;
        if idx >= vocab {
            return Err(request_invalid(format!(
                "embedding index {index} out of range for vocab size {vocab}"
            )));
        }
        Ok(table[idx * dim..(idx + 1) * dim].to_vec())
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
            softmax_row_inplace(row);
        }
    }

    fn sigmoid_inplace(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = sigmoid_scalar(*v);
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
        if dim == 0 {
            return Ok(());
        }
        let eps64 = eps as f64;
        for row in x.chunks_mut(dim) {
            let mean = row.iter().map(|v| *v as f64).sum::<f64>() / dim as f64;
            let var = row
                .iter()
                .map(|v| {
                    let d = *v as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / dim as f64;
            let inv_std = 1.0 / (var + eps64).sqrt();
            for j in 0..dim {
                let norm = (row[j] as f64 - mean) * inv_std;
                row[j] = (norm * weight[j] as f64 + bias[j] as f64) as f32;
            }
        }
        Ok(())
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
        if dim == 0 {
            return Ok(());
        }
        let eps64 = eps as f64;
        for row in x.chunks_mut(dim) {
            let mean_square = row
                .iter()
                .map(|v| {
                    let xf = *v as f64;
                    xf * xf
                })
                .sum::<f64>()
                / dim as f64;
            let inv = 1.0 / (mean_square + eps64).sqrt();
            for j in 0..dim {
                row[j] = (row[j] as f64 * inv * weight[j] as f64) as f32;
            }
        }
        Ok(())
    }

    fn gelu(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = gelu_scalar(*v);
        }
    }

    fn gelu_tanh(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = gelu_tanh_scalar(*v);
        }
    }

    fn silu(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = silu_scalar(*v);
        }
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("swiglu up", gate.len(), up.len())?;
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            *g = silu_scalar(*g) * *u;
        }
        Ok(())
    }

    fn geglu(
        &self,
        gate: &mut [f32],
        up: &[f32],
        tanh_approximate: bool,
    ) -> Result<(), GscDecisionError> {
        check_vector("geglu up", gate.len(), up.len())?;
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            let act = if tanh_approximate {
                gelu_tanh_scalar(*g)
            } else {
                gelu_scalar(*g)
            };
            *g = act * *u;
        }
        Ok(())
    }

    fn rope(&self, x: &mut [f32], position: usize, num_heads: usize, head_dim: usize, theta: f32) {
        rope_inplace(x, position, num_heads, head_dim, theta);
    }

    #[allow(clippy::too_many_arguments)]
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
        if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(request_invalid(
                "attention: num_heads, num_kv_heads and head_dim must be > 0",
            ));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(request_invalid(format!(
                "attention: num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
            )));
        }
        if causal && seq_q > seq_k {
            return Err(request_invalid(format!(
                "attention: causal mask requires seq_q <= seq_k, got {seq_q} > {seq_k}"
            )));
        }
        let q_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| request_invalid("attention: q stride overflow"))?;
        let kv_stride = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| request_invalid("attention: kv stride overflow"))?;
        // seq_q == 0 或 seq_k == 0 时先校验长度再返回
        check_2d("attention q", seq_q, q_stride, q.len())?;
        check_2d("attention k", seq_k, kv_stride, k.len())?;
        check_2d("attention v", seq_k, kv_stride, v.len())?;
        if !scale.is_finite() {
            return Err(request_invalid(format!(
                "attention: scale must be finite, got {scale}"
            )));
        }
        if seq_q == 0 || seq_k == 0 {
            return Ok(Vec::new());
        }

        let group = num_heads / num_kv_heads;
        let scale64 = scale as f64;
        let offset = if causal { seq_k - seq_q } else { 0 };
        let mut out = vec![0.0f32; seq_q * q_stride];
        let mut acc = vec![0.0f64; head_dim];
        for i in 0..seq_q {
            for h in 0..num_heads {
                let kvh = h / group;
                let q_off = i * q_stride + h * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];
                let key_end = if causal { i + offset + 1 } else { seq_k };
                // 在线 softmax：维护 running max (m) 与 running sum (l)，O(tile) 内存。
                let mut m = f64::NEG_INFINITY;
                let mut l = 0.0f64;
                for d in acc.iter_mut() {
                    *d = 0.0;
                }
                for p in 0..key_end {
                    let k_off = p * kv_stride + kvh * head_dim;
                    let k_vec = &k[k_off..k_off + head_dim];
                    let v_vec = &v[k_off..k_off + head_dim];
                    let score = dot_f64(q_vec, k_vec) * scale64;
                    let new_m = if score > m { score } else { m };
                    let alpha = if m == f64::NEG_INFINITY {
                        0.0
                    } else {
                        (m - new_m).exp()
                    };
                    let weight = (score - new_m).exp();
                    l = l * alpha + weight;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + weight * v_vec[d] as f64;
                    }
                    m = new_m;
                }
                let inv_l = 1.0 / l;
                for d in 0..head_dim {
                    out[q_off + d] = (acc[d] * inv_l) as f32;
                }
            }
        }
        Ok(out)
    }

    fn masked_mean_pool(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Vec<f32> {
        let expected = seq
            .checked_mul(hidden_size)
            .expect("masked_mean_pool: dimension overflow");
        assert_eq!(
            hidden.len(),
            expected,
            "masked_mean_pool: hidden length must equal seq * hidden_size"
        );
        if let Some(m) = mask {
            assert_eq!(m.len(), seq, "masked_mean_pool: mask length must equal seq");
        }
        if hidden_size == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; hidden_size];
        if seq == 0 {
            return out;
        }
        let mut acc = vec![0.0f64; hidden_size];
        match mask {
            Some(m) => {
                let mut count = 0.0f64;
                for t in 0..seq {
                    let weight = m[t] as f64;
                    count += weight;
                    let row = &hidden[t * hidden_size..(t + 1) * hidden_size];
                    for j in 0..hidden_size {
                        acc[j] += row[j] as f64 * weight;
                    }
                }
                let denom = count.max(1.0);
                for j in 0..hidden_size {
                    out[j] = (acc[j] / denom) as f32;
                }
            }
            None => {
                for t in 0..seq {
                    let row = &hidden[t * hidden_size..(t + 1) * hidden_size];
                    for j in 0..hidden_size {
                        acc[j] += row[j] as f64;
                    }
                }
                let denom = seq as f64;
                for j in 0..hidden_size {
                    out[j] = (acc[j] / denom) as f32;
                }
            }
        }
        out
    }

    fn project_features(&self, hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
        assert_eq!(
            hidden.len(),
            hidden_dim,
            "project_features: hidden length must equal hidden_dim"
        );
        let mut out = vec![0.0f32; feature_dim];
        let copy_len = hidden_dim.min(feature_dim);
        out[..copy_len].copy_from_slice(&hidden[..copy_len]);
        out
    }

    fn residual_add(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("residual_add residual", x.len(), residual.len())?;
        for (xv, rv) in x.iter_mut().zip(residual.iter()) {
            *xv += *rv;
        }
        Ok(())
    }
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        acc += *x as f64 * *y as f64;
    }
    acc
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// 标量 sigmoid（f64 中间计算，避免大值溢出）。
pub fn sigmoid_scalar(x: f32) -> f32 {
    sigmoid_f64(x as f64) as f32
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26（|误差| < 1.5e-7）
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// 精确 GELU（erf 形式，与 PyTorch `nn.GELU()` 默认一致）。
pub fn gelu_scalar(x: f32) -> f32 {
    let xf = x as f64;
    (0.5 * xf * (1.0 + erf_approx(xf / std::f64::consts::SQRT_2))) as f32
}

/// tanh 近似 GELU（`gelu_new` / `gelu_pytorch_tanh`）。
pub fn gelu_tanh_scalar(x: f32) -> f32 {
    let xf = x as f64;
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let inner = c * (xf + 0.044715 * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

/// SiLU。
pub fn silu_scalar(x: f32) -> f32 {
    let xf = x as f64;
    (xf * sigmoid_f64(xf)) as f32
}

/// 就地 softmax（单行，f64 累加，减最大值稳定）。
pub fn softmax_row_inplace(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    let max = row
        .iter()
        .map(|v| *v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0f64;
    for v in row.iter() {
        sum += (*v as f64 - max).exp();
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v = (((*v as f64) - max).exp() * inv) as f32;
    }
}

/// 就地 RoPE（Llama/Gemma rotate-half 配对）。
///
/// 对每个 head 的 `j` 与 `j + head_dim/2` 配对，旋转角为 `position * theta^(-2j/head_dim)`。
/// 前置条件（违反即 panic）：`head_dim` 为正偶数、`num_heads > 0`、
/// `theta` 为正有限值、`x.len() == num_heads * head_dim`。
pub fn rope_inplace(x: &mut [f32], position: usize, num_heads: usize, head_dim: usize, theta: f32) {
    assert!(num_heads > 0, "rope: num_heads must be > 0");
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(2),
        "rope: head_dim must be positive and even"
    );
    assert!(
        theta.is_finite() && theta > 0.0,
        "rope: theta must be positive finite"
    );
    assert_eq!(
        x.len(),
        num_heads * head_dim,
        "rope: input length must equal num_heads * head_dim"
    );
    let half = head_dim / 2;
    let pos = position as f64;
    let theta64 = theta as f64;
    for h in 0..num_heads {
        let base = h * head_dim;
        for j in 0..half {
            let inv_freq = theta64.powf(-(2.0 * j as f64) / head_dim as f64);
            let angle = pos * inv_freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = x[base + j] as f64;
            let x1 = x[base + j + half] as f64;
            x[base + j] = (x0 * cos - x1 * sin) as f32;
            x[base + j + half] = (x1 * cos + x0 * sin) as f32;
        }
    }
}

fn gemm_dispatch(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
            // SAFETY: 运行期检测确认 CPU 支持 avx512f + fma；切片边界已由调用方校验。
            unsafe {
                gemm_avx512(a, m, k, b, n, c);
            }
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: 运行期检测确认 CPU 支持 avx2 + fma；切片边界已由调用方校验。
            unsafe {
                gemm_avx2_fma(a, m, k, b, n, c);
            }
            return;
        }
        gemm_scalar(a, m, k, b, n, c);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON 是 aarch64 基线；切片边界已由调用方校验。
        unsafe {
            gemm_neon(a, m, k, b, n, c);
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        gemm_scalar(a, m, k, b, n, c);
    }
}

/// 标量分块 GEMM（无 SIMD 架构与 x86_64 特性缺失时使用，属 ISA 分派）。
#[allow(dead_code)]
fn gemm_scalar(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, c: &mut [f32]) {
    let mut i0 = 0usize;
    while i0 < m {
        let i_end = (i0 + GEMM_BLOCK_M).min(m);
        let mut j0 = 0usize;
        while j0 < n {
            let j_end = (j0 + GEMM_BLOCK_N).min(n);
            let len = j_end - j0;
            for i in i0..i_end {
                let crow = &mut c[i * n + j0..i * n + j_end];
                for v in crow.iter_mut() {
                    *v = 0.0;
                }
                for p in 0..k {
                    let av = a[i * k + p];
                    let brow = &b[p * n + j0..p * n + j_end];
                    for jj in 0..len {
                        crow[jj] += av * brow[jj];
                    }
                }
            }
            j0 = j_end;
        }
        i0 = i_end;
    }
}

/// AVX2 + FMA 微内核：按列块 8 宽广播累加（fp32 累加）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_avx2_fma(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, c: &mut [f32]) {
    let mut i0 = 0usize;
    while i0 < m {
        let i_end = (i0 + GEMM_BLOCK_M).min(m);
        let mut j0 = 0usize;
        while j0 < n {
            let j_end = (j0 + GEMM_BLOCK_N).min(n);
            let len = j_end - j0;
            for i in i0..i_end {
                let crow = &mut c[i * n + j0..i * n + j_end];
                for v in crow.iter_mut() {
                    *v = 0.0;
                }
                for p in 0..k {
                    let avs = a[i * k + p];
                    let brow = &b[p * n + j0..p * n + j_end];
                    let mut jj = 0usize;
                    // SAFETY: `jj + 8 <= len`，loadu/storeu 指针均落在 crow/brow 有效范围内。
                    unsafe {
                        let av = _mm256_set1_ps(avs);
                        while jj + 8 <= len {
                            let cptr = crow.as_mut_ptr().add(jj);
                            let bptr = brow.as_ptr().add(jj);
                            let cv = _mm256_loadu_ps(cptr);
                            let bv = _mm256_loadu_ps(bptr);
                            _mm256_storeu_ps(cptr, _mm256_fmadd_ps(av, bv, cv));
                            jj += 8;
                        }
                    }
                    while jj < len {
                        crow[jj] += avs * brow[jj];
                        jj += 1;
                    }
                }
            }
            j0 = j_end;
        }
        i0 = i_end;
    }
}

/// AVX-512F + FMA 微内核：按列块 16 宽广播累加（fp32 累加）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn gemm_avx512(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, c: &mut [f32]) {
    let mut i0 = 0usize;
    while i0 < m {
        let i_end = (i0 + GEMM_BLOCK_M).min(m);
        let mut j0 = 0usize;
        while j0 < n {
            let j_end = (j0 + GEMM_BLOCK_N).min(n);
            let len = j_end - j0;
            for i in i0..i_end {
                let crow = &mut c[i * n + j0..i * n + j_end];
                for v in crow.iter_mut() {
                    *v = 0.0;
                }
                for p in 0..k {
                    let avs = a[i * k + p];
                    let brow = &b[p * n + j0..p * n + j_end];
                    let mut jj = 0usize;
                    // SAFETY: `jj + 16 <= len`，loadu/storeu 指针均落在 crow/brow 有效范围内。
                    unsafe {
                        let av = _mm512_set1_ps(avs);
                        while jj + 16 <= len {
                            let cptr = crow.as_mut_ptr().add(jj);
                            let bptr = brow.as_ptr().add(jj);
                            let cv = _mm512_loadu_ps(cptr);
                            let bv = _mm512_loadu_ps(bptr);
                            _mm512_storeu_ps(cptr, _mm512_fmadd_ps(av, bv, cv));
                            jj += 16;
                        }
                    }
                    while jj < len {
                        crow[jj] += avs * brow[jj];
                        jj += 1;
                    }
                }
            }
            j0 = j_end;
        }
        i0 = i_end;
    }
}

/// NEON 微内核：按列块 4 宽广播累加（aarch64 基线）。
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_neon(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, c: &mut [f32]) {
    let mut i0 = 0usize;
    while i0 < m {
        let i_end = (i0 + GEMM_BLOCK_M).min(m);
        let mut j0 = 0usize;
        while j0 < n {
            let j_end = (j0 + GEMM_BLOCK_N).min(n);
            let len = j_end - j0;
            for i in i0..i_end {
                let crow = &mut c[i * n + j0..i * n + j_end];
                for v in crow.iter_mut() {
                    *v = 0.0;
                }
                for p in 0..k {
                    let avs = a[i * k + p];
                    let brow = &b[p * n + j0..p * n + j_end];
                    let av = vdupq_n_f32(avs);
                    let mut jj = 0usize;
                    while jj + 4 <= len {
                        let cptr = crow.as_mut_ptr().add(jj);
                        let bptr = brow.as_ptr().add(jj);
                        // SAFETY: `jj + 4 <= len`，指针落在 crow/brow 有效范围内。
                        unsafe {
                            let cv = vld1q_f32(cptr);
                            let bv = vld1q_f32(bptr);
                            vst1q_f32(cptr, vaddq_f32(cv, vmulq_f32(av, bv)));
                        }
                        jj += 4;
                    }
                    while jj < len {
                        crow[jj] += avs * brow[jj];
                        jj += 1;
                    }
                }
            }
            j0 = j_end;
        }
        i0 = i_end;
    }
}

/// 显式 CPU 线程池（REQ-KERNEL-STACK-5-AC03、REQ-LIB-EMBED-1-AC01）。
///
/// 不在后台常驻线程：`map_rows` 用 `std::thread::scope` 启动临时 worker 并在返回前 join
/// （作用域结束即完成 Drop 语义的线程回收），库不强制 spawn 全局线程。小尺寸走单线程。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuThreadPool {
    workers: usize,
}

impl CpuThreadPool {
    /// 构造显式线程池；`workers == 0` 使用 [`default_threads`]。
    pub fn new(workers: usize) -> Self {
        let resolved = if workers == 0 {
            default_threads()
        } else {
            workers
        };
        Self { workers: resolved }
    }

    /// 解析后的 worker 数。
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// 按行（每行 `row_len` 个 f32）并行应用 `f(row_index, row_slice)`。
    ///
    /// 前置条件（违反即 panic）：`row_len > 0` 且 `data.len() % row_len == 0`。
    /// 元素总数低于 [`PARALLEL_MIN_ELEMENTS`] 或 `workers == 1` 时单线程执行。
    pub fn map_rows<F>(&self, data: &mut [f32], row_len: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        assert!(row_len > 0, "map_rows: row_len must be > 0");
        assert!(
            data.len().is_multiple_of(row_len),
            "map_rows: data length must be divisible by row_len"
        );
        let rows = data.len() / row_len;
        if rows == 0 {
            return;
        }
        let use_parallel = self.workers > 1 && rows > 1 && data.len() >= PARALLEL_MIN_ELEMENTS;
        if !use_parallel {
            for (row_idx, row) in data.chunks_mut(row_len).enumerate() {
                f(row_idx, row);
            }
            return;
        }
        let workers = self.workers.min(rows);
        let chunk_rows = rows.div_ceil(workers).max(1);
        std::thread::scope(|scope| {
            let mut start_row = 0usize;
            for chunk in data.chunks_mut(chunk_rows * row_len) {
                let first_row = start_row;
                start_row += chunk.len() / row_len;
                let f_ref = &f;
                scope.spawn(move || {
                    for (offset, row) in chunk.chunks_mut(row_len).enumerate() {
                        f_ref(first_row + offset, row);
                    }
                });
            }
        });
    }
}

impl Default for CpuThreadPool {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn matmul_matches_scalar_reference() {
        let backend = CpuKernelBackend::new(1);
        let (m, k, n) = (3usize, 5usize, 4usize);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.37 - 1.3).sin())
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.11 + 0.7).cos())
            .collect();
        let c = backend.matmul(&a, m, k, &b, n).expect("matmul");
        assert_eq!(c.len(), m * n);
        for i in 0..m {
            for j in 0..n {
                let mut expected = 0.0f64;
                for p in 0..k {
                    expected += a[i * k + p] as f64 * b[p * n + j] as f64;
                }
                assert!(
                    approx(c[i * n + j], expected as f32, 1e-4),
                    "mismatch at ({i},{j}): {} vs {expected}",
                    c[i * n + j]
                );
            }
        }
        // 非 SIMD 宽度倍数（含标量尾部）的窄矩阵
        let c2 = backend
            .matmul(&[1.0, 2.0, 3.0], 1, 3, &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0], 2)
            .expect("matmul narrow");
        assert_eq!(c2, vec![1.0, 5.0]);
        // 宽矩阵（超过 16/8 列块与分块阈值）
        let wide_n = 70usize;
        let wide_k = 9usize;
        let a_wide: Vec<f32> = (0..wide_k).map(|i| (i as f32) * 0.1 + 0.05).collect();
        let b_wide: Vec<f32> = (0..wide_k * wide_n)
            .map(|i| ((i % 7) as f32) * 0.2 - 0.5)
            .collect();
        let c_wide = backend
            .matmul(&a_wide, 1, wide_k, &b_wide, wide_n)
            .expect("matmul wide");
        for j in 0..wide_n {
            let mut expected = 0.0f64;
            for p in 0..wide_k {
                expected += a_wide[p] as f64 * b_wide[p * wide_n + j] as f64;
            }
            assert!(approx(c_wide[j], expected as f32, 1e-4), "wide col {j}");
        }
    }

    #[test]
    fn matmul_rejects_bad_shapes() {
        let backend = CpuKernelBackend::new(1);
        let err = backend
            .matmul(&[1.0, 2.0], 2, 2, &[1.0; 4], 2)
            .expect_err("A length mismatch");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let err2 = backend
            .matmul(&[1.0; 4], 2, 2, &[1.0; 3], 2)
            .expect_err("B length mismatch");
        assert_eq!(err2.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn softmax_rows_numerically_stable() {
        let backend = CpuKernelBackend::new(1);
        let mut x = vec![1000.0f32, 1001.0, 999.0, -50.0, 0.0, 50.0];
        backend.softmax_rows(&mut x, 2, 3);
        let row0 = &x[0..3];
        assert!(row0.iter().all(|v| v.is_finite()));
        let sum0: f32 = row0.iter().sum();
        assert!(approx(sum0, 1.0, 1e-5), "sum0={sum0}");
        assert!(row0[1] > row0[0] && row0[0] > row0[2]);
        let e = |v: f64| v.exp();
        let expected0 = e(-1.0) / (e(-1.0) + e(0.0) + e(-2.0));
        assert!(approx(row0[0], expected0 as f32, 1e-6));
        let sum1: f32 = x[3..6].iter().sum();
        assert!(approx(sum1, 1.0, 1e-5), "sum1={sum1}");
        assert!(x[5] > x[4] && x[4] > x[3]);
    }

    #[test]
    fn layer_norm_matches_manual() {
        let backend = CpuKernelBackend::new(1);
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        let weight = vec![1.0f32; 4];
        let bias = vec![0.1f32; 4];
        backend
            .layer_norm(&mut x, 1, 4, &weight, &bias, 1e-5)
            .expect("layer_norm");
        let mean = 2.5f64;
        let var = 1.25f64;
        let inv = 1.0 / (var + 1e-5f64).sqrt();
        let src = [1.0f64, 2.0, 3.0, 4.0];
        for (j, v) in x.iter().enumerate() {
            let expected = ((src[j] - mean) * inv + 0.1) as f32;
            assert!(approx(*v, expected, 1e-5), "j={j}: {v} vs {expected}");
        }
        let err = backend
            .layer_norm(&mut x, 1, 4, &weight, &[0.0; 3], 1e-5)
            .expect_err("bias length");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let err2 = backend
            .layer_norm(&mut x, 1, 4, &weight, &bias, 0.0)
            .expect_err("invalid eps");
        assert_eq!(err2.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn rms_norm_matches_manual() {
        let backend = CpuKernelBackend::new(1);
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        let weight = vec![1.0f32, 0.5, 1.5, 2.0];
        backend
            .rms_norm(&mut x, 1, 4, &weight, 1e-6)
            .expect("rms_norm");
        let ms = (1.0 + 4.0 + 9.0 + 16.0) / 4.0f64;
        let inv = 1.0 / (ms + 1e-6f64).sqrt();
        let src = [1.0f64, 2.0, 3.0, 4.0];
        let w = [1.0f64, 0.5, 1.5, 2.0];
        for j in 0..4 {
            let expected = (src[j] * inv * w[j]) as f32;
            assert!(
                approx(x[j], expected, 1e-5),
                "j={j}: {} vs {expected}",
                x[j]
            );
        }
    }

    #[test]
    fn activations_match_reference_values() {
        let backend = CpuKernelBackend::new(1);
        let mut x = vec![0.0f32, 1.0, -1.0, 2.5];
        backend.gelu(&mut x);
        assert!(approx(x[0], 0.0, 1e-6));
        assert!(approx(x[1], 0.8413447, 1e-5), "gelu(1)={}", x[1]);
        assert!(approx(x[3], 2.4845, 1e-3), "gelu(2.5)={}", x[3]);

        let mut y = vec![0.0f32, 1.0, -1.0, 2.5];
        backend.gelu_tanh(&mut y);
        assert!(approx(y[1], 0.8411920, 2e-5), "gelu_tanh(1)={}", y[1]);

        let mut z = vec![0.0f32, 1.0, -1.0];
        backend.silu(&mut z);
        assert!(approx(z[0], 0.0, 1e-6));
        let s1 = 1.0 / (1.0 + (-1.0f32).exp());
        assert!(approx(z[1], s1, 1e-6));
        let s_neg = 1.0 / (1.0 + (1.0f32).exp());
        assert!(approx(z[2], -s_neg, 1e-6));

        let mut gate = vec![1.0f32, 2.0];
        let up = vec![0.5f32, -1.0];
        backend.swiglu(&mut gate, &up).expect("swiglu");
        assert!(approx(gate[0], s1 * 0.5, 1e-6));

        let mut gate2 = vec![1.0f32];
        backend.geglu(&mut gate2, &[2.0], true).expect("geglu");
        assert!(approx(gate2[0], 0.8411920 * 2.0, 4e-5));

        let err = backend
            .swiglu(&mut [1.0f32; 2], &[1.0f32; 1])
            .expect_err("len mismatch");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn attention_causal_hides_future_tokens() {
        let backend = CpuKernelBackend::new(1);
        let (seq, heads, kv_heads, hd) = (3usize, 1usize, 1usize, 2usize);
        let q: Vec<f32> = (0..seq * heads * hd).map(|i| (i as f32) * 0.1).collect();
        let k_a: Vec<f32> = (0..seq * kv_heads * hd).map(|i| (i as f32) * 0.2).collect();
        let v_a: Vec<f32> = (0..seq * kv_heads * hd).map(|i| (i as f32) * 0.3).collect();
        let mut k_b = k_a.clone();
        let mut v_b = v_a.clone();
        k_b[2 * hd] = 7.0;
        k_b[2 * hd + 1] = -5.0;
        v_b[2 * hd] = 9.0;
        v_b[2 * hd + 1] = 8.0;
        let out_a = backend
            .attention(&q, &k_a, &v_a, seq, seq, heads, kv_heads, hd, true, 1.0)
            .expect("causal a");
        let out_b = backend
            .attention(&q, &k_b, &v_b, seq, seq, heads, kv_heads, hd, true, 1.0)
            .expect("causal b");
        // 行 0/1 只能看到 <= 自己的 key，未来 key/value 改变不影响。
        for i in 0..2 * hd {
            assert!(
                approx(out_a[i], out_b[i], 1e-6),
                "index {i}: {} vs {}",
                out_a[i],
                out_b[i]
            );
        }
        // 最后一行看到全部 key，结果必须变化。
        let changed = (0..hd).any(|d| !approx(out_a[2 * hd + d], out_b[2 * hd + d], 1e-6));
        assert!(changed, "last query row should depend on last token");
        // 非因果时首行也能看到未来 key。
        let nc_a = backend
            .attention(&q, &k_a, &v_a, seq, seq, heads, kv_heads, hd, false, 1.0)
            .expect("non causal a");
        let nc_b = backend
            .attention(&q, &k_b, &v_b, seq, seq, heads, kv_heads, hd, false, 1.0)
            .expect("non causal b");
        let nc_changed = (0..hd).any(|d| !approx(nc_a[d], nc_b[d], 1e-6));
        assert!(nc_changed, "non-causal row 0 should attend to future keys");
    }

    fn naive_attention(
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
    ) -> Vec<f32> {
        let group = num_heads / num_kv_heads;
        let q_stride = num_heads * head_dim;
        let kv_stride = num_kv_heads * head_dim;
        let mut out = vec![0.0f32; seq_q * q_stride];
        for i in 0..seq_q {
            for h in 0..num_heads {
                let kvh = h / group;
                let key_end = if causal {
                    i + (seq_k - seq_q) + 1
                } else {
                    seq_k
                };
                let mut scores = Vec::with_capacity(key_end);
                let mut max_s = f64::NEG_INFINITY;
                for p in 0..key_end {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q[i * q_stride + h * head_dim + d] as f64
                            * k[p * kv_stride + kvh * head_dim + d] as f64;
                    }
                    let s = dot * scale as f64;
                    scores.push(s);
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0f64;
                let weights: Vec<f64> = scores
                    .iter()
                    .map(|s| {
                        let w = (*s - max_s).exp();
                        sum += w;
                        w
                    })
                    .collect();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (p, w) in weights.iter().enumerate() {
                        acc += w * v[p * kv_stride + kvh * head_dim + d] as f64;
                    }
                    out[i * q_stride + h * head_dim + d] = (acc / sum) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn gqa_attention_matches_naive_reference() {
        let backend = CpuKernelBackend::new(1);
        let (seq_q, seq_k, heads, kv_heads, hd) = (3usize, 3usize, 4usize, 2usize, 3usize);
        let q: Vec<f32> = (0..seq_q * heads * hd)
            .map(|i| ((i as f32) * 0.23).sin())
            .collect();
        let k: Vec<f32> = (0..seq_k * kv_heads * hd)
            .map(|i| ((i as f32) * 0.31).cos())
            .collect();
        let v: Vec<f32> = (0..seq_k * kv_heads * hd)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let got = backend
            .attention(&q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, true, scale)
            .expect("gqa attention");
        let expected = naive_attention(&q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, true, scale);
        assert_eq!(got.len(), expected.len());
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(approx(*g, *e, 1e-5), "index {i}: {g} vs {e}");
        }
        let err = backend
            .attention(&q, &k, &v, seq_q, seq_k, heads, 3, hd, true, scale)
            .expect_err("num_heads not divisible by num_kv_heads");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let err2 = backend
            .attention(&q, &k, &v, 4, 3, heads, kv_heads, hd, true, scale)
            .expect_err("causal seq_q > seq_k");
        assert_eq!(err2.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn masked_mean_pool_respects_mask() {
        let backend = CpuKernelBackend::new(1);
        let hidden = vec![1.0f32, 2.0, 4.0, 8.0];
        let pooled = backend.masked_mean_pool(&hidden, 2, 2, Some(&[1.0, 0.0]));
        assert_eq!(pooled, vec![1.0, 2.0]);
        let pooled_none = backend.masked_mean_pool(&hidden, 2, 2, None);
        assert_eq!(pooled_none, vec![2.5, 5.0]);
        let pooled_zero = backend.masked_mean_pool(&hidden, 2, 2, Some(&[0.0, 0.0]));
        assert_eq!(pooled_zero, vec![0.0, 0.0]);
        let pooled_weighted = backend.masked_mean_pool(&hidden, 2, 2, Some(&[2.0, 1.0]));
        assert_eq!(pooled_weighted, vec![2.0, 4.0]);
        let empty = backend.masked_mean_pool(&[], 0, 2, None);
        assert_eq!(empty, vec![0.0, 0.0]);
    }

    #[test]
    fn project_features_truncates_and_pads() {
        let backend = CpuKernelBackend::new(1);
        assert_eq!(
            backend.project_features(&[1.0, 2.0, 3.0], 3, 5),
            vec![1.0, 2.0, 3.0, 0.0, 0.0]
        );
        assert_eq!(
            backend.project_features(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 3),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(backend.project_features(&[1.0, 2.0], 2, 2), vec![1.0, 2.0]);
    }

    #[test]
    fn thread_pool_map_rows_processes_all_rows() {
        assert_eq!(CpuThreadPool::new(0).workers(), default_threads());
        let pool = CpuThreadPool::new(4);
        assert_eq!(pool.workers(), 4);
        // 小尺寸走单线程路径。
        let mut small = vec![0.0f32; 6];
        pool.map_rows(&mut small, 2, |row_idx, row| {
            row[0] = row_idx as f32;
            row[1] = row_idx as f32 + 0.5;
        });
        assert_eq!(small, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]);
        // 超过并行阈值的大尺寸走多线程分块。
        let rows = 128usize;
        let row_len = 512usize;
        let mut big = vec![0.0f32; rows * row_len];
        pool.map_rows(&mut big, row_len, |row_idx, row| {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (row_idx * row_len + j) as f32;
            }
        });
        for r in 0..rows {
            for j in 0..row_len {
                assert_eq!(big[r * row_len + j], (r * row_len + j) as f32);
            }
        }
    }
}
