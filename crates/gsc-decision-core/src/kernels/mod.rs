//! 自研算子内核与模型图执行（M03）。
//!
//! 模块划分：
//! - [`cpu`]：CPU SIMD 内核（AVX2/AVX-512/NEON 运行期分派）与显式线程池；
//! - [`ops`]：纯函数算子（matmul/linear/softmax/attention/RoPE/embedding/bilinear 等）；
//! - [`graph`]：HF `config.json` 解析与 gpt2/llama/gemma/bert 前向、pooling 与固定投影。
//!
//! REQ 锚：REQ-KERNEL-STACK-5（AC01/AC03/AC07）、REQ-PERF-BATCH-1、ALGO-POOL-PROJECT、
//! ALGO-KERNEL-GEMM-ATTN、ALGO-MODEL-GRAPH。

pub mod cpu;
pub mod graph;
pub mod ops;

use serde::{Deserialize, Serialize};

use crate::error::{ErrorCode, GscDecisionError};

pub use cpu::{CpuKernelBackend, CpuThreadPool};
pub use graph::{
    forward, forward_with_mask, masked_mean_pool, project_features, Arch, ModelConfig, WeightSource,
};

/// 内核张量数据类型（REQ-KERNEL-STACK-5-AC03）。
///
/// CPU 后端以 f32 存储并支持 bf16 输入语义；f16 仅由具备对应硬件能力的后端支持。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    /// IEEE-754 binary32。
    F32,
    /// bfloat16（CPU 内核以 fp32 累加，REQ-KERNEL-STACK-5-AC03）。
    BF16,
    /// IEEE-754 binary16。
    F16,
}

/// 行主序二维 f32 张量视图（`data[r * cols + c]`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tensor2D {
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// 行主序数据，长度必须等于 `rows * cols`。
    pub data: Vec<f32>,
}

impl Tensor2D {
    /// 构造并校验形状：`data.len()` 必须等于 `rows * cols`（REQ-KERNEL-STACK-5-AC04）。
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, GscDecisionError> {
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            GscDecisionError::new(ErrorCode::RequestInvalid, "tensor shape overflow")
        })?;
        if data.len() != expected {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "tensor shape [{rows}, {cols}] requires {expected} elements, got {}",
                    data.len()
                ),
            ));
        }
        Ok(Self { rows, cols, data })
    }

    /// 构造零初始化张量。
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, GscDecisionError> {
        let len = rows.checked_mul(cols).ok_or_else(|| {
            GscDecisionError::new(ErrorCode::RequestInvalid, "tensor shape overflow")
        })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// 返回第 `row` 行的只读切片；越界返回 `None`。
    pub fn row(&self, row: usize) -> Option<&[f32]> {
        if row >= self.rows {
            return None;
        }
        Some(&self.data[row * self.cols..(row + 1) * self.cols])
    }

    /// 返回第 `row` 行的可变切片；越界返回 `None`。
    pub fn row_mut(&mut self, row: usize) -> Option<&mut [f32]> {
        if row >= self.rows {
            return None;
        }
        Some(&mut self.data[row * self.cols..(row + 1) * self.cols])
    }

    /// 读取 `(row, col)` 元素；越界返回 `None`。
    pub fn get(&self, row: usize, col: usize) -> Option<f32> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        Some(self.data[row * self.cols + col])
    }
}

/// 自研算子内核后端抽象（REQ-KERNEL-STACK-5-AC01/AC07）。
///
/// 所有后端实现统一输出 CPU f32；形状不匹配等契约错误返回 [`GscDecisionError`]
/// （`RequestInvalid`），不做静默截断或回退。
pub trait KernelBackend: Send + Sync {
    /// 后端名称（如 `"cpu"`）。
    fn name(&self) -> &str;

    /// 是否支持给定数据类型（REQ-KERNEL-STACK-5-AC03）。
    fn supports_dtype(&self, dtype: DType) -> bool;

    /// 设备/后端是否可用（构造完成即可用，失败在启动期显式报错）。
    fn supports_device(&self) -> bool;

    /// 通用 GEMM：`C[m, n] = A[m, k] * B[k, n]`（全部行主序，ALGO-KERNEL-GEMM-ATTN）。
    fn matmul(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, GscDecisionError>;

    /// 线性层：`y[rows, out_dim] = x[rows, in_dim] * weight[out_dim, in_dim]^T + bias`。
    fn linear(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        weight: &[f32],
        out_dim: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>, GscDecisionError>;

    /// 双线性决策头打分：`logits[i] = dot(a, B_i) * scale`，`b` 形状 `[k, dim]`。
    fn bilinear(
        &self,
        a: &[f32],
        b: &[f32],
        k: usize,
        dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError>;

    /// embedding lookup：`table[index, 0..dim]`（REQ-KERNEL-STACK-5-AC01）。
    fn embedding(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, GscDecisionError>;

    /// 按行 softmax（数值稳定：减最大值的 f64 累加实现）。
    fn softmax_rows(&self, x: &mut [f32], rows: usize, cols: usize);

    /// 逐元素 sigmoid。
    fn sigmoid_inplace(&self, x: &mut [f32]);

    /// 按行 LayerNorm：`y = (x - mean) / sqrt(var + eps) * weight + bias`（总体方差）。
    fn layer_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError>;

    /// 按行 RMSNorm：`y = x / sqrt(mean(x^2) + eps) * weight`（Llama/Gemma 路径）。
    fn rms_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError>;

    /// 精确 GELU（erf 形式）。
    fn gelu(&self, x: &mut [f32]);

    /// tanh 近似 GELU（`gelu_new` / `gelu_pytorch_tanh`）。
    fn gelu_tanh(&self, x: &mut [f32]);

    /// SiLU（`x * sigmoid(x)`）。
    fn silu(&self, x: &mut [f32]);

    /// SwiGLU 门控：`gate[i] = silu(gate[i]) * up[i]`。
    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError>;

    /// GeGLU 门控：`gate[i] = gelu(gate[i]) * up[i]`；
    /// `tanh_approximate=true` 时使用 tanh 近似 GELU（Gemma 的 `gelu_pytorch_tanh`）。
    fn geglu(
        &self,
        gate: &mut [f32],
        up: &[f32],
        tanh_approximate: bool,
    ) -> Result<(), GscDecisionError>;

    /// 就地 RoPE（Llama/Gemma rotate-half 配对），`x` 形状 `[num_heads * head_dim]`。
    fn rope(&self, x: &mut [f32], position: usize, num_heads: usize, head_dim: usize, theta: f32);

    /// 多头/GQA attention（在线 softmax，不物化 N×N 分数矩阵，ALGO-KERNEL-GEMM-ATTN）。
    ///
    /// `q`: `[seq_q, num_heads * head_dim]`；`k`/`v`: `[seq_k, num_kv_heads * head_dim]`；
    /// 返回 `[seq_q, num_heads * head_dim]`。`causal=true` 时要求 `seq_q <= seq_k`。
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
    ) -> Result<Vec<f32>, GscDecisionError>;

    /// 带可选 key padding mask 的 attention（REQ-ENC-TEXT-2、ALGO-MODEL-GRAPH）。
    ///
    /// `key_mask` 为 `None` 时直接调用 `attention`（保留融合内核快路径）；
    /// `Some(mask)`（`mask[p] <= 0` 表示第 `p` 个 key 为 padding）时，通过后端
    /// `matmul` + `softmax_rows` 施加精确 key mask（padding key 概率为 0），避免
    /// BERT 双向编码中右 padding 污染真实 token 的隐藏态。mask 长度不符返回
    /// `ErrorCode::RequestInvalid`。
    #[allow(clippy::too_many_arguments)]
    fn attention_masked(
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
        key_mask: Option<&[f32]>,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let Some(mask) = key_mask else {
            return self.attention(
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
            );
        };
        if mask.len() != seq_k {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "attention_masked: key_mask length {} must equal seq_k {seq_k}",
                    mask.len()
                ),
            ));
        }
        if num_heads == 0
            || num_kv_heads == 0
            || head_dim == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "attention_masked: invalid head configuration",
            ));
        }
        if causal && seq_q > seq_k {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("attention_masked: causal requires seq_q <= seq_k, got {seq_q} > {seq_k}"),
            ));
        }
        let q_stride = num_heads * head_dim;
        let kv_stride = num_kv_heads * head_dim;
        if q.len() != seq_q * q_stride
            || k.len() != seq_k * kv_stride
            || v.len() != seq_k * kv_stride
        {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "attention_masked: q/k/v buffer length mismatch",
            ));
        }
        if seq_q == 0 || seq_k == 0 {
            return Ok(Vec::new());
        }
        let group = num_heads / num_kv_heads;
        let offset = if causal { seq_k - seq_q } else { 0 };
        let mut out = vec![0.0f32; seq_q * q_stride];
        for h in 0..num_heads {
            let kvh = h / group;
            let mut qh = vec![0.0f32; seq_q * head_dim];
            let mut kh_t = vec![0.0f32; head_dim * seq_k];
            let mut vh = vec![0.0f32; seq_k * head_dim];
            for i in 0..seq_q {
                let src = i * q_stride + h * head_dim;
                qh[i * head_dim..(i + 1) * head_dim].copy_from_slice(&q[src..src + head_dim]);
            }
            for p in 0..seq_k {
                let src = p * kv_stride + kvh * head_dim;
                for d in 0..head_dim {
                    kh_t[d * seq_k + p] = k[src + d];
                }
                vh[p * head_dim..(p + 1) * head_dim].copy_from_slice(&v[src..src + head_dim]);
            }
            let mut scores = self.matmul(&qh, seq_q, head_dim, &kh_t, seq_k)?;
            for i in 0..seq_q {
                let last_allowed = if causal { i + offset } else { seq_k - 1 };
                for p in 0..seq_k {
                    if (!causal || p <= last_allowed) && mask[p] > 0.0 {
                        scores[i * seq_k + p] *= scale;
                    } else {
                        scores[i * seq_k + p] = -1.0e30f32;
                    }
                }
            }
            self.softmax_rows(&mut scores, seq_q, seq_k);
            let ctx = self.matmul(&scores, seq_q, seq_k, &vh, head_dim)?;
            for i in 0..seq_q {
                let dst = i * q_stride + h * head_dim;
                out[dst..dst + head_dim].copy_from_slice(&ctx[i * head_dim..(i + 1) * head_dim]);
            }
        }
        Ok(out)
    }

    /// masked mean pool：`pooled = Σ(hidden * mask) / max(Σmask, 1)`，全 padding 得零向量
    /// （ALGO-POOL-PROJECT）。
    fn masked_mean_pool(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Vec<f32>;

    /// 固定投影到 `feature_dim`：超长取前 `feature_dim` 列，不足右补零（ALGO-POOL-PROJECT）。
    fn project_features(&self, hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32>;

    /// 残差相加：`x[i] += residual[i]`。
    fn residual_add(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorCode;

    #[test]
    fn tensor2d_construction_and_rows() {
        let t = Tensor2D::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("tensor");
        assert_eq!(t.rows, 2);
        assert_eq!(t.cols, 3);
        assert_eq!(t.row(1), Some(&[4.0, 5.0, 6.0][..]));
        assert_eq!(t.get(0, 2), Some(3.0));
        assert_eq!(t.get(2, 0), None);
        let err = Tensor2D::new(2, 2, vec![1.0, 2.0]).expect_err("shape mismatch");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let z = Tensor2D::zeros(2, 2).expect("zeros");
        assert_eq!(z.data, vec![0.0; 4]);
    }
}
