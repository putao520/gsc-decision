//! 自研 HIP C++ 算子内核源码（hipRTC 运行期编译为 hsaco，经 HIP Driver API
//! 加载执行；REQ-ENC-BACKENDS-4-AC07、REQ-KERNEL-STACK-5-AC06/AC07）。
//!
//! 内核全部为项目专用固定签名算子（GEMM、Linear+Bias、Bilinear、Embedding、
//! Softmax、Sigmoid、LayerNorm、RMSNorm、GELU/GeGLU/SwiGLU、RoPE、GQA/MHA
//! attention 在线 softmax、masked mean pool、固定投影、残差）。GEMM 默认走自研
//! 16x16 shared-memory tiled kernel；hipBLASLt 仅在显式开关下启用。
//!
//! 说明：源码只使用 HIP 设备内建符号与 float 数学内建（`expf`/`tanhf`/`powf`/
//! `sinf`/`cosf`/`rsqrtf`），不 `#include` 任何头文件（对齐 hiprc 自带示例与测试
//! 的 hiprtc 用法）；精度目标为 GPU f32 对参考实现 1e-5 容差（REQ-GPU-PRECISION-2）。

/// 内嵌 HIP 内核源码（单个模块，全部 `extern "C" __global__` 符号）。
pub(crate) const KERNEL_SOURCE: &str = r#"
#include <hip/hip_runtime.h>

static __device__ inline float gsc_erf_approx(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * expf(-ax * ax));
}

static __device__ inline float gsc_sigmoid_f(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

extern "C" __global__ void gemm_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    int tiles = (K + 15) / 16;
    float sum = 0.0f;
    for (int t = 0; t < tiles; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_row = t * 16 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K)
            ? A[(long long)row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N)
            ? B[(long long)b_row * N + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[(long long)row * N + col] = sum;
    }
}

extern "C" __global__ void linear_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int rows,
    int in_dim,
    int out_dim,
    int has_bias
) {
    long long total = (long long)rows * out_dim;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / out_dim);
    int o = (int)(idx % out_dim);
    const float* xrow = x + (long long)r * in_dim;
    const float* wrow = weight + (long long)o * in_dim;
    float sum = 0.0f;
    for (int i = 0; i < in_dim; ++i) {
        sum += xrow[i] * wrow[i];
    }
    if (has_bias) {
        sum += bias[o];
    }
    out[idx] = sum;
}

extern "C" __global__ void bilinear_f32(
    const float* a,
    const float* b,
    float* out,
    int k,
    int dim,
    float scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const float* row = b + (long long)i * dim;
    float sum = 0.0f;
    for (int j = 0; j < dim; ++j) {
        sum += a[j] * row[j];
    }
    out[i] = sum * scale;
}

extern "C" __global__ void embedding_f32(
    const float* table,
    float* out,
    int dim,
    int index
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) {
        return;
    }
    out[j] = table[(long long)index * dim + j];
}

extern "C" __global__ void softmax_rows_f32(float* x, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    int tid = threadIdx.x;
    __shared__ float red[256];
    float* r = x + (long long)row * cols;
    float local_max = -1.0e38f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = r[c];
        if (v > local_max) {
            local_max = v;
        }
    }
    red[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float other = red[tid + s];
            if (other > red[tid]) {
                red[tid] = other;
            }
        }
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        local_sum += expf(r[c] - m);
    }
    red[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        __syncthreads();
    }
    float inv = 1.0f / red[0];
    for (int c = tid; c < cols; c += blockDim.x) {
        r[c] = expf(r[c] - m) * inv;
    }
}

extern "C" __global__ void sigmoid_f32(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = gsc_sigmoid_f(x[i]);
}

extern "C" __global__ void layer_norm_f32(
    float* x,
    const float* weight,
    const float* bias,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    int tid = threadIdx.x;
    __shared__ float red[256];
    float* r = x + (long long)row * dim;
    float local_sum = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        local_sum += r[j];
    }
    red[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        __syncthreads();
    }
    float mean = red[0] / (float)dim;
    __syncthreads();
    float local_var = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float d = r[j] - mean;
        local_var += d * d;
    }
    red[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        __syncthreads();
    }
    float var = red[0] / (float)dim;
    float inv = rsqrtf(var + eps);
    for (int j = tid; j < dim; j += blockDim.x) {
        r[j] = (r[j] - mean) * inv * weight[j] + bias[j];
    }
}

extern "C" __global__ void rms_norm_f32(
    float* x,
    const float* weight,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    int tid = threadIdx.x;
    __shared__ float red[256];
    float* r = x + (long long)row * dim;
    float local_sq = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float v = r[j];
        local_sq += v * v;
    }
    red[tid] = local_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        __syncthreads();
    }
    float mean_sq = red[0] / (float)dim;
    float inv = rsqrtf(mean_sq + eps);
    for (int j = tid; j < dim; j += blockDim.x) {
        r[j] = r[j] * inv * weight[j];
    }
}

extern "C" __global__ void gelu_f32(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float xf = x[i];
    x[i] = 0.5f * xf * (1.0f + gsc_erf_approx(xf * 0.70710678f));
}

extern "C" __global__ void gelu_tanh_f32(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float xf = x[i];
    float inner = 0.79788456f * (xf + 0.044715f * xf * xf * xf);
    x[i] = 0.5f * xf * (1.0f + tanhf(inner));
}

extern "C" __global__ void silu_f32(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float xf = x[i];
    x[i] = xf * gsc_sigmoid_f(xf);
}

extern "C" __global__ void swiglu_f32(float* gate, const float* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float g = gate[i];
    gate[i] = g * gsc_sigmoid_f(g) * up[i];
}

extern "C" __global__ void geglu_f32(
    float* gate,
    const float* up,
    int n,
    int tanh_approximate
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float g = gate[i];
    float act;
    if (tanh_approximate) {
        float inner = 0.79788456f * (g + 0.044715f * g * g * g);
        act = 0.5f * g * (1.0f + tanhf(inner));
    } else {
        act = 0.5f * g * (1.0f + gsc_erf_approx(g * 0.70710678f));
    }
    gate[i] = act * up[i];
}

extern "C" __global__ void rope_f32(
    float* x,
    long long position,
    int num_heads,
    int head_dim,
    float theta
) {
    int half = head_dim / 2;
    int total = num_heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int h = idx / half;
    int j = idx % half;
    float inv_freq = powf(theta, -2.0f * (float)j / (float)head_dim);
    float angle = (float)position * inv_freq;
    float sn = sinf(angle);
    float cs = cosf(angle);
    long long base = (long long)h * head_dim;
    float x0 = x[base + j];
    float x1 = x[base + j + half];
    x[base + j] = x0 * cs - x1 * sn;
    x[base + j + half] = x1 * cs + x0 * sn;
}

extern "C" __global__ void attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int seq_q,
    int seq_k,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int causal,
    float scale
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    if (i >= seq_q || h >= num_heads) {
        return;
    }
    int tid = threadIdx.x;
    int group = num_heads / num_kv_heads;
    int kvh = h / group;
    int q_stride = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    int offset = causal ? (seq_k - seq_q) : 0;
    int key_end = causal ? (i + offset + 1) : seq_k;
    __shared__ float red[256];
    long long q_base = (long long)i * q_stride + (long long)h * head_dim;
    const int MAX_CHUNKS = 8;
    float qv[8];
    float acc[8];
    int chunks = (head_dim + (int)blockDim.x - 1) / (int)blockDim.x;
    if (chunks > MAX_CHUNKS) {
        return;
    }
    for (int ch = 0; ch < MAX_CHUNKS; ++ch) {
        qv[ch] = 0.0f;
        acc[ch] = 0.0f;
    }
    for (int ch = 0; ch < chunks; ++ch) {
        int d = ch * (int)blockDim.x + tid;
        if (d < head_dim) {
            qv[ch] = q[q_base + d];
        }
    }
    float m = -1.0e38f;
    float l = 0.0f;
    for (int p = 0; p < key_end; ++p) {
        long long kv_base = (long long)p * kv_stride + (long long)kvh * head_dim;
        float partial = 0.0f;
        for (int ch = 0; ch < chunks; ++ch) {
            int d = ch * (int)blockDim.x + tid;
            if (d < head_dim) {
                partial += qv[ch] * k[kv_base + d];
            }
        }
        red[tid] = partial;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                red[tid] += red[tid + s];
            }
            __syncthreads();
        }
        float score = red[0] * scale;
        float new_m = score > m ? score : m;
        float alpha = (m <= -1.0e37f) ? 0.0f : expf(m - new_m);
        float w = expf(score - new_m);
        l = l * alpha + w;
        for (int ch = 0; ch < chunks; ++ch) {
            int d = ch * (int)blockDim.x + tid;
            if (d < head_dim) {
                acc[ch] = acc[ch] * alpha + w * v[kv_base + d];
            }
        }
        m = new_m;
        __syncthreads();
    }
    float inv = 1.0f / l;
    for (int ch = 0; ch < chunks; ++ch) {
        int d = ch * (int)blockDim.x + tid;
        if (d < head_dim) {
            out[q_base + d] = acc[ch] * inv;
        }
    }
}

extern "C" __global__ void masked_mean_pool_f32(
    const float* hidden,
    const float* mask,
    float* out,
    int seq,
    int hidden_size,
    int has_mask
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden_size) {
        return;
    }
    float acc = 0.0f;
    float count = 0.0f;
    for (int t = 0; t < seq; ++t) {
        float w = has_mask ? mask[t] : 1.0f;
        count += w;
        acc += hidden[(long long)t * hidden_size + j] * w;
    }
    float denom = count > 1.0f ? count : 1.0f;
    out[j] = acc / denom;
}

extern "C" __global__ void project_features_f32(
    const float* hidden,
    float* out,
    int hidden_dim,
    int feature_dim
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= feature_dim) {
        return;
    }
    out[j] = j < hidden_dim ? hidden[j] : 0.0f;
}

extern "C" __global__ void residual_add_f32(float* x, const float* residual, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = x[i] + residual[i];
}
"#;

/// 内核符号表（模块加载与自检顺序）。
pub(crate) const KERNEL_NAMES: [&str; 18] = [
    "gemm_f32",
    "linear_f32",
    "bilinear_f32",
    "embedding_f32",
    "softmax_rows_f32",
    "sigmoid_f32",
    "layer_norm_f32",
    "rms_norm_f32",
    "gelu_f32",
    "gelu_tanh_f32",
    "silu_f32",
    "swiglu_f32",
    "geglu_f32",
    "rope_f32",
    "attention_f32",
    "masked_mean_pool_f32",
    "project_features_f32",
    "residual_add_f32",
];
