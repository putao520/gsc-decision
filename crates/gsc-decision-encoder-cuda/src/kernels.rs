//! 内嵌自研 CUDA C 内核源码（REQ-ENC-BACKENDS-4-AC03、REQ-KERNEL-STACK-5-AC02/AC07）。
//!
//! 源码通过 `cudarc::nvrtc::compile_ptx_with_opts` 在运行期编译为 PTX，再由
//! CUDA Driver API 加载执行；不依赖 nvcc/外部头文件，不引入 torch/Python/
//! ONNX Runtime/Candle/wgpu。全部内核按行主序 f32 张量约定实现，数值累加与
//! `gsc-decision-core` 的 CPU 内核契约一致（norm/softmax/pool 用 f64 累加）。

/// 全部自研 CUDA 内核源码（NVRTC 编译单元）。
///
/// 内核列表（`extern "C" __global__`）：
/// `gemm_f32`（16x16 shared-memory tiled GEMM）、`linear_f32`、`add_bias_f32`、
/// `bilinear_f32`、`embedding_f32`、`softmax_rows_f32`、`sigmoid_f32`、
/// `layer_norm_f32`、`rms_norm_f32`、`gelu_f32`、`gelu_tanh_f32`、`silu_f32`、
/// `swiglu_f32`、`geglu_f32`、`rope_f32`、`attention_f32`（在线 softmax、
/// 因果/非因果、GQA）、`masked_mean_pool_f32`、`project_features_f32`、
/// `residual_add_f32`。
pub const CUDA_KERNEL_SOURCE: &str = r##"
// gsc-decision 自研融合算子内核（NVRTC 编译；无外部头文件依赖）。
// 约定：全部张量为行主序 f32；索引使用 long long 避免 32-bit 溢出。

__device__ __forceinline__ float erf_approx_device(float x) {
    // Abramowitz & Stegun 7.1.26（|误差| < 1.5e-7），与 CPU 内核的 erf_approx 对齐。
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                   - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * expf(-ax * ax));
}

__device__ __forceinline__ float gelu_exact_device(float x) {
    return 0.5f * x * (1.0f + erf_approx_device(x * 0.7071067811865476f));
}

__device__ __forceinline__ float gelu_tanh_device(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float silu_device(float x) {
    return x / (1.0f + expf(-x));
}

// C[m, n] = A[m, k] * B[k, n]（A/B/C 行主序）；16x16 shared-memory tiled。
extern "C" __global__ void gemm_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m, int k, int n)
{
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < k; t += 16) {
        int a_col = t + threadIdx.x;
        int b_row = t + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[(long long)row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[(long long)b_row * n + col] : 0.0f;
        __syncthreads();
        for (int p = 0; p < 16; ++p) {
            acc += tile_a[threadIdx.y][p] * tile_b[p][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[(long long)row * n + col] = acc;
    }
}

// y[rows, out_dim] = x[rows, in_dim] * weight[out_dim, in_dim]^T + bias[out_dim]。
extern "C" __global__ void linear_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int rows, int in_dim, int out_dim, int has_bias)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= out_dim) return;
    const float* wrow = weight + (long long)col * in_dim;
    const float* xrow = x + (long long)row * in_dim;
    float acc = has_bias ? bias[col] : 0.0f;
    for (int p = 0; p < in_dim; ++p) {
        acc += xrow[p] * wrow[p];
    }
    y[(long long)row * out_dim + col] = acc;
}

// 逐列加 bias：y[rows, out_dim] += bias[out_dim]。
extern "C" __global__ void add_bias_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int rows, int out_dim)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < out_dim) {
        y[(long long)row * out_dim + col] += bias[col];
    }
}

// 双线性打分：out[i] = dot(a[dim], b[i, dim]) * scale。
extern "C" __global__ void bilinear_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int k, int dim, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const float* brow = b + (long long)i * dim;
    float acc = 0.0f;
    for (int j = 0; j < dim; ++j) {
        acc += a[j] * brow[j];
    }
    out[i] = acc * scale;
}

// embedding lookup：out[dim] = table[index, 0..dim]。
extern "C" __global__ void embedding_f32(
    const float* __restrict__ table,
    float* __restrict__ out,
    int dim, int index)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    out[j] = table[(long long)index * dim + j];
}

// 按行 softmax（减最大值稳定，f64 部分和）。
extern "C" __global__ void softmax_rows_f32(
    float* __restrict__ x,
    int rows, int cols)
{
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float* rowp = x + (long long)row * cols;
    double local_max = -3.4028234663852886e38;
    for (int j = tid; j < cols; j += nthreads) {
        double v = (double)rowp[j];
        if (v > local_max) local_max = v;
    }
    smem[tid] = (float)local_max;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (smem[tid + stride] > smem[tid]) smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float maxv = smem[0];
    double local_sum = 0.0;
    for (int j = tid; j < cols; j += nthreads) {
        float e = expf(rowp[j] - maxv);
        rowp[j] = e;
        local_sum += (double)e;
    }
    smem[tid] = (float)local_sum;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv = 1.0f / smem[0];
    for (int j = tid; j < cols; j += nthreads) {
        rowp[j] *= inv;
    }
}

// 逐元素 sigmoid。
extern "C" __global__ void sigmoid_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

// 按行 LayerNorm（总体方差）：y = (x - mean) / sqrt(var + eps) * weight + bias。
extern "C" __global__ void layer_norm_f32(
    float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int rows, int dim, float eps)
{
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float* rowp = x + (long long)row * dim;
    double psum = 0.0;
    for (int j = tid; j < dim; j += nthreads) psum += (double)rowp[j];
    smem[tid] = (float)psum;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    double mean = (double)smem[0] / (double)dim;
    double pvar = 0.0;
    for (int j = tid; j < dim; j += nthreads) {
        double d = (double)rowp[j] - mean;
        pvar += d * d;
    }
    smem[tid] = (float)pvar;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    double var = (double)smem[0] / (double)dim;
    float inv = 1.0f / sqrtf((float)var + eps);
    for (int j = tid; j < dim; j += nthreads) {
        rowp[j] = (float)(((double)rowp[j] - mean) * (double)inv * (double)weight[j]
                          + (double)bias[j]);
    }
}

// 按行 RMSNorm：y = x / sqrt(mean(x^2) + eps) * weight。
extern "C" __global__ void rms_norm_f32(
    float* __restrict__ x,
    const float* __restrict__ weight,
    int rows, int dim, float eps)
{
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float* rowp = x + (long long)row * dim;
    double psum = 0.0;
    for (int j = tid; j < dim; j += nthreads) {
        double v = (double)rowp[j];
        psum += v * v;
    }
    smem[tid] = (float)psum;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    double ms = (double)smem[0] / (double)dim;
    float inv = 1.0f / sqrtf((float)ms + eps);
    for (int j = tid; j < dim; j += nthreads) {
        rowp[j] = (float)((double)rowp[j] * (double)inv * (double)weight[j]);
    }
}

// 精确 GELU（erf 近似）。
extern "C" __global__ void gelu_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = gelu_exact_device(x[i]);
}

// tanh 近似 GELU（gelu_new / gelu_pytorch_tanh）。
extern "C" __global__ void gelu_tanh_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = gelu_tanh_device(x[i]);
}

// SiLU：x * sigmoid(x)。
extern "C" __global__ void silu_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_device(x[i]);
}

// SwiGLU 门控：gate[i] = silu(gate[i]) * up[i]。
extern "C" __global__ void swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = silu_device(g) * up[i];
    }
}

// GeGLU 门控：gate[i] = gelu(gate[i]) * up[i]。
extern "C" __global__ void geglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n, int tanh_approx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float act = tanh_approx ? gelu_tanh_device(g) : gelu_exact_device(g);
        gate[i] = act * up[i];
    }
}

// 就地 RoPE（Llama/Gemma rotate-half 配对）：x 形状 [num_heads * head_dim]。
extern "C" __global__ void rope_f32(
    float* __restrict__ x,
    int position, int num_heads, int head_dim, float theta)
{
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int h = idx / half_dim;
    int j = idx - h * half_dim;
    float inv_freq = powf(theta, -(2.0f * (float)j) / (float)head_dim);
    float angle = (float)position * inv_freq;
    float s = sinf(angle);
    float c = cosf(angle);
    int base = h * head_dim;
    float x0 = x[base + j];
    float x1 = x[base + j + half_dim];
    x[base + j] = x0 * c - x1 * s;
    x[base + j + half_dim] = x1 * c + x0 * s;
}

// 多头/GQA attention（在线 softmax，不物化 N×N 分数矩阵；因果/非因果）。
// 每 block 处理一个 (query 位置, head)；output 形状 [seq_q, num_heads * head_dim]。
extern "C" __global__ void attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_q, int seq_k, int num_heads, int num_kv_heads, int head_dim,
    int causal, float scale)
{
    extern __shared__ float smem[];
    int nthreads = blockDim.x;
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;
    if (block_idx >= seq_q * num_heads) return;
    int i = block_idx / num_heads;
    int h = block_idx - i * num_heads;
    int group = num_heads / num_kv_heads;
    int kvh = h / group;
    int q_stride = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    const float* q_vec = q + (long long)i * q_stride + h * head_dim;
    float* out_vec = out + (long long)i * q_stride + h * head_dim;
    float* s_red = smem;
    float* s_out = smem + nthreads;
    for (int d = tid; d < head_dim; d += nthreads) s_out[d] = 0.0f;
    __syncthreads();
    int offset = causal ? (seq_k - seq_q) : 0;
    int key_end = causal ? (i + offset + 1) : seq_k;
    float m = -3.4028234663852886e38f;
    float l = 0.0f;
    for (int p = 0; p < key_end; ++p) {
        const float* k_vec = k + (long long)p * kv_stride + kvh * head_dim;
        const float* v_vec = v + (long long)p * kv_stride + kvh * head_dim;
        float partial = 0.0f;
        for (int d = tid; d < head_dim; d += nthreads) {
            partial += q_vec[d] * k_vec[d];
        }
        s_red[tid] = partial;
        __syncthreads();
        for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float score = s_red[0] * scale;
        __syncthreads();
        float new_m = score > m ? score : m;
        float alpha = expf(m - new_m);
        float w = expf(score - new_m);
        l = l * alpha + w;
        for (int d = tid; d < head_dim; d += nthreads) {
            s_out[d] = s_out[d] * alpha + w * v_vec[d];
        }
        m = new_m;
        __syncthreads();
    }
    float inv = l > 0.0f ? (1.0f / l) : 0.0f;
    for (int d = tid; d < head_dim; d += nthreads) {
        out_vec[d] = s_out[d] * inv;
    }
}

// masked mean pool：out[j] = sum_t hidden[t, j] * mask[t] / max(sum_t mask[t], 1)。
extern "C" __global__ void masked_mean_pool_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ mask,
    float* __restrict__ out,
    int seq, int hidden_size, int has_mask)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden_size) return;
    if (seq <= 0) {
        out[j] = 0.0f;
        return;
    }
    if (has_mask) {
        double acc = 0.0;
        double count = 0.0;
        for (int t = 0; t < seq; ++t) {
            double w = (double)mask[t];
            count += w;
            acc += (double)hidden[(long long)t * hidden_size + j] * w;
        }
        double denom = count > 1.0 ? count : 1.0;
        out[j] = (float)(acc / denom);
    } else {
        double acc = 0.0;
        for (int t = 0; t < seq; ++t) {
            acc += (double)hidden[(long long)t * hidden_size + j];
        }
        out[j] = (float)(acc / (double)seq);
    }
}

// 固定投影：超长取前 feature_dim 列，不足右补零。
extern "C" __global__ void project_features_f32(
    const float* __restrict__ hidden,
    float* __restrict__ out,
    int copy_len, int feature_dim)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= feature_dim) return;
    out[j] = (j < copy_len) ? hidden[j] : 0.0f;
}

// 残差相加：x[i] += residual[i]。
extern "C" __global__ void residual_add_f32(
    float* __restrict__ x,
    const float* __restrict__ residual,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += residual[i];
}
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_kernel_source_is_nonempty_and_declares_all_kernels() {
        assert!(CUDA_KERNEL_SOURCE.contains("extern \"C\" __global__ void gemm_f32"));
        for name in crate::backend::KERNEL_NAMES {
            let needle = format!("void {name}(");
            assert!(
                CUDA_KERNEL_SOURCE.contains(&needle),
                "missing kernel declaration for {name}"
            );
        }
        assert!(CUDA_KERNEL_SOURCE.contains("__shared__ float tile_a"));
    }
}
