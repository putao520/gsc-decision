//! 纯函数算子 API（REQ-KERNEL-STACK-5-AC01/AC07）。
//!
//! 所有函数无全局状态，内部委托 [`super::cpu::CpuKernelBackend`] 的 SIMD/标量实现，
//! 便于图执行与单测直接调用。形状/参数契约错误返回 [`GscDecisionError`]。

use crate::error::GscDecisionError;

use super::cpu::{gelu_scalar, gelu_tanh_scalar, sigmoid_scalar, silu_scalar, CpuKernelBackend};
use super::KernelBackend;

fn backend() -> CpuKernelBackend {
    CpuKernelBackend::new(1)
}

/// GEMM：`C[m, n] = A[m, k] * B[k, n]`（行主序，ALGO-KERNEL-GEMM-ATTN）。
pub fn matmul(
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    backend().matmul(a, m, k, b, n)
}

/// 线性层：`y[rows, out_dim] = x[rows, in_dim] * weight[out_dim, in_dim]^T + bias`。
pub fn linear(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, GscDecisionError> {
    backend().linear(x, rows, in_dim, weight, out_dim, bias)
}

/// 双线性决策头打分：`logits[i] = dot(a, B_i) * scale`，`b` 形状 `[k, dim]`。
pub fn bilinear(
    a: &[f32],
    b: &[f32],
    k: usize,
    dim: usize,
    scale: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    backend().bilinear(a, b, k, dim, scale)
}

/// embedding lookup：返回 `table` 第 `index` 行（长度 `dim`）；越界报错。
pub fn embedding(table: &[f32], dim: usize, index: u32) -> Result<Vec<f32>, GscDecisionError> {
    backend().embedding(table, dim, index)
}

/// 单行就地 softmax（f32，减最大值稳定）。
pub fn softmax_f32(x: &mut [f32]) {
    super::cpu::softmax_row_inplace(x);
}

/// 稳定 softmax（f64 输出）：减最大值后取指数并归一化；空输入返回空向量。
pub fn softmax_f64(x: &[f32]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let max = x
        .iter()
        .map(|v| *v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = x.iter().map(|v| (*v as f64 - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// 标量 sigmoid（f64 中间计算，避免大值溢出）。
pub fn sigmoid(x: f32) -> f32 {
    sigmoid_scalar(x)
}

/// 精确 GELU（erf 形式）。
pub fn gelu(x: f32) -> f32 {
    gelu_scalar(x)
}

/// tanh 近似 GELU。
pub fn gelu_tanh(x: f32) -> f32 {
    gelu_tanh_scalar(x)
}

/// SiLU。
pub fn silu(x: f32) -> f32 {
    silu_scalar(x)
}

/// 按行 LayerNorm（总体方差）。
pub fn layer_norm(
    x: &mut [f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<(), GscDecisionError> {
    backend().layer_norm(x, rows, dim, weight, bias, eps)
}

/// 按行 RMSNorm。
pub fn rms_norm(
    x: &mut [f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), GscDecisionError> {
    backend().rms_norm(x, rows, dim, weight, eps)
}

/// 就地精确 GELU（向量）。
pub fn gelu_inplace(x: &mut [f32]) {
    backend().gelu(x);
}

/// 就地 tanh 近似 GELU（向量）。
pub fn gelu_tanh_inplace(x: &mut [f32]) {
    backend().gelu_tanh(x);
}

/// 就地 SiLU（向量）。
pub fn silu_inplace(x: &mut [f32]) {
    backend().silu(x);
}

/// SwiGLU：`gate[i] = silu(gate[i]) * up[i]`。
pub fn swiglu(gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError> {
    backend().swiglu(gate, up)
}

/// GeGLU：`gate[i] = gelu(gate[i]) * up[i]`；`tanh_approximate` 选择 tanh 近似。
pub fn geglu(gate: &mut [f32], up: &[f32], tanh_approximate: bool) -> Result<(), GscDecisionError> {
    backend().geglu(gate, up, tanh_approximate)
}

/// 就地 RoPE：`x` 形状 `[num_heads * head_dim]`，rotate-half 配对。
pub fn rope(x: &mut [f32], pos: usize, num_heads: usize, head_dim: usize, theta: f32) {
    backend().rope(x, pos, num_heads, head_dim, theta);
}

/// 多头/GQA attention（在线 softmax，因果/非因果，ALGO-KERNEL-GEMM-ATTN）。
///
/// `q`: `[seq_q, num_heads * head_dim]`；`k`/`v`: `[seq_k, num_kv_heads * head_dim]`；
/// 输出 `[seq_q, num_heads * head_dim]`。
#[allow(clippy::too_many_arguments)]
pub fn attention(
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
    backend().attention(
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

/// 单头 attention 便捷入口（`num_heads = num_kv_heads = 1`，`q/k/v` 形状 `[seq, dim]`）。
pub fn attention_single_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_k: usize,
    dim: usize,
    causal: bool,
    scale: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    attention(q, k, v, seq_q, seq_k, 1, 1, dim, causal, scale)
}

/// masked mean pool（ALGO-POOL-PROJECT）。
pub fn masked_mean_pool(
    hidden: &[f32],
    seq: usize,
    hidden_size: usize,
    mask: Option<&[f32]>,
) -> Vec<f32> {
    backend().masked_mean_pool(hidden, seq, hidden_size, mask)
}

/// 固定投影到 `feature_dim`（截断/右补零，ALGO-POOL-PROJECT）。
pub fn project_features(hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
    backend().project_features(hidden, hidden_dim, feature_dim)
}

/// 残差相加：`x[i] += residual[i]`。
pub fn residual_add(x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
    backend().residual_add(x, residual)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn matmul_and_linear_produce_expected_values() {
        // A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]] -> C = [[19, 22], [43, 50]]
        let c = matmul(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[5.0, 6.0, 7.0, 8.0], 2).expect("matmul");
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);

        // linear: x = [[1, 2]], weight = [[1, 0], [0, 1], [1, 1]], bias = [0.5, -0.5, 1.0]
        let y = linear(
            &[1.0, 2.0],
            1,
            2,
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            3,
            Some(&[0.5, -0.5, 1.0]),
        )
        .expect("linear");
        assert_eq!(y, vec![1.5, 1.5, 4.0]);
        let y_no_bias = linear(&[1.0, 2.0], 1, 2, &[1.0, 0.0, 0.0, 1.0], 2, None).expect("linear");
        assert_eq!(y_no_bias, vec![1.0, 2.0]);
    }

    #[test]
    fn softmax_f64_is_stable_and_normalized() {
        let probs = softmax_f64(&[1000.0, 1001.0, 999.0]);
        assert_eq!(probs.len(), 3);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "sum={sum}");
        assert!(probs[1] > probs[0] && probs[0] > probs[2]);
        let e = |v: f64| v.exp();
        let expected = e(-1.0) / (e(-1.0) + e(0.0) + e(-2.0));
        assert!((probs[0] - expected).abs() < 1e-12);

        let ties = softmax_f64(&[0.0, 0.0, 0.0, 0.0]);
        for p in &ties {
            assert!((p - 0.25).abs() < 1e-15);
        }
        assert!(softmax_f64(&[]).is_empty());

        let mut x = vec![2.0f32, 0.0, -2.0];
        softmax_f32(&mut x);
        let sum32: f32 = x.iter().sum();
        assert!(approx(sum32, 1.0, 1e-6));
    }

    #[test]
    fn rope_at_zero_is_identity_and_preserves_norm() {
        let original = vec![0.3f32, -0.7, 1.1, 0.5, -0.2, 0.9, 0.4, -1.3];
        let mut zero_pos = original.clone();
        rope(&mut zero_pos, 0, 2, 4, 10000.0);
        for (a, b) in original.iter().zip(zero_pos.iter()) {
            assert!(approx(*a, *b, 1e-7), "{a} vs {b}");
        }
        let mut rotated = original.clone();
        rope(&mut rotated, 3, 2, 4, 10000.0);
        let norm_before: f32 = original.iter().map(|v| v * v).sum();
        let norm_after: f32 = rotated.iter().map(|v| v * v).sum();
        assert!(
            approx(norm_before, norm_after, 1e-5),
            "rotation preserves L2 norm"
        );
        // j=0 的逆频率为 theta^0 = 1，pos=1 时旋转角为 1 弧度：
        // (1, 0) -> (cos 1, sin 1)。
        let mut single = vec![1.0f32, 0.0];
        rope(&mut single, 1, 1, 2, 10000.0);
        assert!(approx(single[0], 1.0f32.cos(), 1e-6));
        assert!(approx(single[1], 1.0f32.sin(), 1e-6));
    }

    #[test]
    fn single_head_attention_matches_manual_softmax() {
        // seq_q = 1, seq_k = 2, dim = 2, 非因果
        let q = vec![1.0f32, 0.0];
        let k = vec![1.0f32, 0.0, 0.0, 1.0];
        let v = vec![2.0f32, 4.0, 6.0, 8.0];
        let out = attention_single_head(&q, &k, &v, 1, 2, 2, false, 1.0).expect("attention");
        // scores = [1.0, 0.0] -> softmax = [e/(e+1), 1/(e+1)]
        let w0 = 1.0 / (1.0 + (-1.0f64).exp());
        let w1 = 1.0 - w0;
        assert!(approx(out[0], (w0 * 2.0 + w1 * 6.0) as f32, 1e-5));
        assert!(approx(out[1], (w0 * 4.0 + w1 * 8.0) as f32, 1e-5));

        // 因果：seq_q = 2 时第二行等价于单行看到两键，第一行只看第一键
        let q2 = vec![1.0f32, 0.0, 1.0, 0.0];
        let out_causal =
            attention_single_head(&q2, &k, &v, 2, 2, 2, true, 1.0).expect("causal attention");
        assert!(approx(out_causal[0], 2.0, 1e-6));
        assert!(approx(out_causal[1], 4.0, 1e-6));
        assert!(approx(out_causal[2], out[0], 1e-6));
        assert!(approx(out_causal[3], out[1], 1e-6));
    }

    #[test]
    fn helpers_embedding_bilinear_pool_project_sigmoid() {
        let table = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            embedding(&table, 3, 1).expect("embedding"),
            vec![4.0, 5.0, 6.0]
        );
        let err = embedding(&table, 3, 2).expect_err("out of range");
        assert_eq!(err.code, crate::error::ErrorCode::RequestInvalid);

        let logits =
            bilinear(&[1.0, 2.0], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2, 2.0).expect("bilinear");
        assert_eq!(logits, vec![2.0, 4.0, 6.0]);

        let hidden = vec![1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(
            masked_mean_pool(&hidden, 2, 2, Some(&[1.0, 0.0])),
            vec![1.0, 2.0]
        );
        assert_eq!(
            project_features(&[1.0, 2.0], 2, 4),
            vec![1.0, 2.0, 0.0, 0.0]
        );
        assert_eq!(project_features(&[1.0, 2.0, 3.0], 3, 2), vec![1.0, 2.0]);

        assert!(approx(sigmoid(0.0), 0.5, 1e-7));
        assert!(sigmoid(50.0) > 0.999);
        assert!(sigmoid(-50.0) < 0.001);
        assert!(approx(gelu(1.0), 0.8413447, 1e-5));
        assert!(approx(gelu_tanh(1.0), 0.8411920, 2e-5));
        assert!(approx(silu(1.0), 0.7310586, 1e-6));
    }
}
