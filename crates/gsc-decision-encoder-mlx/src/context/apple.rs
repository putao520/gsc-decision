//! Apple Silicon（macOS aarch64）MLX Metal 上下文原语实现（mlx-rs 0.34）。
//!
//! 本模块只在 `#[cfg(all(target_os = "macos", target_arch = "aarch64"))]` 下编译，
//! 由独占 worker 线程持有 [`PlatformContext`]；`mlx_rs::Array`/`Stream` 均不跨线程。

use std::panic::{catch_unwind, AssertUnwindSafe};

use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::DType;
use mlx_rs::fast::{self, ScaledDotProductAttentionMask};
use mlx_rs::nn::activation;
use mlx_rs::ops::{self, indexing};
use mlx_rs::{with_stream, Array, Device, Dtype, Stream};

use crate::util::{backend_unavailable, check_2d, check_eps, check_vector, dim_i32, panic_message};

pub(super) struct PlatformContext {
    dtype: DType,
    device: Device,
    stream: Stream,
    available: bool,
    unavailable_reason: Option<String>,
}

fn mlx_dtype(dtype: DType) -> Dtype {
    match dtype {
        DType::F32 => Dtype::Float32,
        DType::F16 => Dtype::Float16,
        DType::BF16 => Dtype::Bfloat16,
    }
}

fn mlx_error(err: impl std::fmt::Display) -> GscDecisionError {
    GscDecisionError::new(
        ErrorCode::BackendUnavailable,
        format!("MLX Metal operation failed: {err}"),
    )
}

fn invalid(err: mlx_rs::error::Exception) -> GscDecisionError {
    mlx_error(err)
}

impl PlatformContext {
    pub(super) fn create(dtype: DType) -> Self {
        let device = Device::gpu();
        let stream = Stream::new_with_device(&device);
        let probe = catch_unwind(AssertUnwindSafe(|| {
            with_stream(&stream, || -> Result<(), GscDecisionError> {
                let a = Array::from_slice(&[2.0f32], &[1, 1]);
                let b = Array::from_slice(&[3.0f32], &[1, 1]);
                let product = ops::matmul(&a, &b).map_err(invalid)?;
                let values = to_f32_vec(product, 1)?;
                let got = values.first().copied().unwrap_or_default();
                if (got - 6.0).abs() > 1e-4 {
                    return Err(backend_unavailable(format!(
                        "MLX Metal self-check GEMM returned {got}, expected 6.0"
                    )));
                }
                Ok(())
            })
        }));
        match probe {
            Ok(Ok(())) => Self {
                dtype,
                device,
                stream,
                available: true,
                unavailable_reason: None,
            },
            Ok(Err(err)) => Self {
                dtype,
                device,
                stream,
                available: false,
                unavailable_reason: Some(err.message),
            },
            Err(payload) => Self {
                dtype,
                device,
                stream,
                available: false,
                unavailable_reason: Some(format!(
                    "MLX Metal initialization panicked: {}",
                    panic_message(payload)
                )),
            },
        }
    }
}

pub(super) fn require_available(ctx: &PlatformContext) -> Result<(), GscDecisionError> {
    if ctx.available {
        Ok(())
    } else {
        Err(backend_unavailable(
            ctx.unavailable_reason.clone().unwrap_or_else(|| {
                "MLX Metal device is not available on this Apple Silicon host".to_string()
            }),
        ))
    }
}

pub(super) fn is_available(ctx: &PlatformContext) -> bool {
    ctx.available
}

pub(super) fn unavailable_reason(ctx: &PlatformContext) -> Option<String> {
    if ctx.available {
        None
    } else {
        Some(ctx.unavailable_reason.clone().unwrap_or_else(|| {
            "MLX Metal device is not available on this Apple Silicon host".to_string()
        }))
    }
}

pub(super) fn device_name(ctx: &PlatformContext) -> String {
    if ctx.available {
        format!("{}", ctx.device)
    } else {
        "unavailable".to_string()
    }
}

fn input_array(
    ctx: &PlatformContext,
    data: &[f32],
    shape: &[i32],
) -> Result<Array, GscDecisionError> {
    let base = Array::from_slice(data, shape);
    if ctx.dtype == DType::F32 {
        Ok(base)
    } else {
        base.as_dtype(mlx_dtype(ctx.dtype)).map_err(invalid)
    }
}

fn to_f32_vec(arr: Array, expected_len: usize) -> Result<Vec<f32>, GscDecisionError> {
    let contiguous = arr.contiguous().map_err(invalid)?;
    let values = contiguous.to_vec_cast::<f32>().map_err(|err| {
        GscDecisionError::new(
            ErrorCode::Internal,
            format!("MLX result to f32 conversion failed: {err}"),
        )
    })?;
    if values.len() != expected_len {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "MLX primitive produced {} elements, expected {expected_len}",
                values.len()
            ),
        ));
    }
    Ok(values)
}

pub(super) fn matmul(
    ctx: &PlatformContext,
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_2d("matmul A", m, k, a.len())?;
    check_2d("matmul B", k, n, b.len())?;
    let out_len = m
        .checked_mul(n)
        .ok_or_else(|| crate::util::request_invalid("matmul C dimension overflow"))?;
    let m_i = dim_i32("matmul m", m)?;
    let k_i = dim_i32("matmul k", k)?;
    let n_i = dim_i32("matmul n", n)?;
    with_stream(&ctx.stream, || {
        let a_arr = input_array(ctx, a, &[m_i, k_i])?;
        let b_arr = input_array(ctx, b, &[k_i, n_i])?;
        let out = ops::matmul(&a_arr, &b_arr).map_err(invalid)?;
        to_f32_vec(out, out_len)
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear(
    ctx: &PlatformContext,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_2d("linear x", rows, in_dim, x.len())?;
    check_2d("linear weight", out_dim, in_dim, weight.len())?;
    if let Some(b) = bias {
        check_vector("linear bias", out_dim, b.len())?;
    }
    if out_dim == 0 {
        return Ok(Vec::new());
    }
    let rows_i = dim_i32("linear rows", rows)?;
    let in_i = dim_i32("linear in_dim", in_dim)?;
    let out_i = dim_i32("linear out_dim", out_dim)?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[rows_i, in_i])?;
        let w_arr = input_array(ctx, weight, &[out_i, in_i])?;
        let w_t = w_arr.swap_axes(0, 1).map_err(invalid)?;
        let mut y = ops::matmul(&x_arr, &w_t).map_err(invalid)?;
        if let Some(b) = bias {
            let b_arr = input_array(ctx, b, &[out_i])?;
            y = ops::add(&y, &b_arr).map_err(invalid)?;
        }
        let out_len = rows
            .checked_mul(out_dim)
            .ok_or_else(|| crate::util::request_invalid("linear output dimension overflow"))?;
        to_f32_vec(y, out_len)
    })
}

pub(super) fn bilinear(
    ctx: &PlatformContext,
    a: &[f32],
    b: &[f32],
    k: usize,
    dim: usize,
    scale: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_vector("bilinear a", dim, a.len())?;
    check_2d("bilinear b", k, dim, b.len())?;
    if !scale.is_finite() {
        return Err(crate::util::request_invalid(format!(
            "bilinear scale must be finite, got {scale}"
        )));
    }
    if k == 0 || dim == 0 {
        return Ok(vec![0.0; k]);
    }
    let dim_i = dim_i32("bilinear dim", dim)?;
    with_stream(&ctx.stream, || {
        let a_arr = input_array(ctx, a, &[dim_i])?;
        let b_arr = input_array(ctx, b, &[dim_i32("bilinear k", k)?, dim_i])?;
        let prod = ops::multiply(&b_arr, &a_arr).map_err(invalid)?;
        let summed = ops::sum_axis(&prod, -1, Some(false)).map_err(invalid)?;
        let scaled = ops::multiply(&summed, Array::from_f32(scale)).map_err(invalid)?;
        to_f32_vec(scaled, k)
    })
}

pub(super) fn embedding(
    ctx: &PlatformContext,
    table: &[f32],
    dim: usize,
    index: u32,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    if dim == 0 || table.len() % dim != 0 {
        return Err(crate::util::request_invalid(format!(
            "embedding table length {} is not divisible by dim {dim} (dim must be > 0)",
            table.len()
        )));
    }
    let vocab = table.len() / dim;
    if (index as usize) >= vocab {
        return Err(crate::util::request_invalid(format!(
            "embedding index {index} out of range for vocab size {vocab}"
        )));
    }
    let rows_i = dim_i32("embedding vocab", vocab)?;
    let dim_i = dim_i32("embedding dim", dim)?;
    with_stream(&ctx.stream, || {
        let t_arr = input_array(ctx, table, &[rows_i, dim_i])?;
        let idx_arr = Array::from_slice(&[index as i32], &[1]);
        let row = indexing::take_axis(&t_arr, &idx_arr, 0).map_err(invalid)?;
        let flat = row.reshape(&[dim_i]).map_err(invalid)?;
        to_f32_vec(flat, dim)
    })
}

pub(super) fn softmax_rows(
    ctx: &PlatformContext,
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_2d("softmax_rows x", rows, cols, x.len())?;
    let rows_i = dim_i32("softmax rows", rows)?;
    let cols_i = dim_i32("softmax cols", cols)?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[rows_i, cols_i])?;
        let out = ops::softmax_axis(&x_arr, -1, Some(true)).map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}

pub(super) fn sigmoid(ctx: &PlatformContext, x: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    let len_i = dim_i32("sigmoid len", x.len())?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[len_i])?;
        let out = ops::sigmoid(&x_arr).map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn layer_norm(
    ctx: &PlatformContext,
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_2d("layer_norm x", rows, dim, x.len())?;
    check_vector("layer_norm weight", dim, weight.len())?;
    check_vector("layer_norm bias", dim, bias.len())?;
    check_eps("layer_norm", eps)?;
    let rows_i = dim_i32("layer_norm rows", rows)?;
    let dim_i = dim_i32("layer_norm dim", dim)?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[rows_i, dim_i])?;
        let w_arr = input_array(ctx, weight, &[dim_i])?;
        let b_arr = input_array(ctx, bias, &[dim_i])?;
        let out = fast::layer_norm(&x_arr, Some(&w_arr), Some(&b_arr), eps).map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}

pub(super) fn rms_norm(
    ctx: &PlatformContext,
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_2d("rms_norm x", rows, dim, x.len())?;
    check_vector("rms_norm weight", dim, weight.len())?;
    check_eps("rms_norm", eps)?;
    let rows_i = dim_i32("rms_norm rows", rows)?;
    let dim_i = dim_i32("rms_norm dim", dim)?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[rows_i, dim_i])?;
        let w_arr = input_array(ctx, weight, &[dim_i])?;
        let out = fast::rms_norm(&x_arr, Some(&w_arr), eps).map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}

pub(super) fn gelu(
    ctx: &PlatformContext,
    x: &[f32],
    tanh_approximate: bool,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    let len_i = dim_i32("gelu len", x.len())?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[len_i])?;
        let out = if tanh_approximate {
            activation::gelu_approximate(&x_arr)
        } else {
            activation::gelu(&x_arr)
        }
        .map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}

pub(super) fn silu(ctx: &PlatformContext, x: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    let len_i = dim_i32("silu len", x.len())?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[len_i])?;
        let out = activation::silu(&x_arr).map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}

pub(super) fn swiglu(
    ctx: &PlatformContext,
    gate: &[f32],
    up: &[f32],
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_vector("swiglu up", gate.len(), up.len())?;
    let len_i = dim_i32("swiglu len", gate.len())?;
    with_stream(&ctx.stream, || {
        let g_arr = input_array(ctx, gate, &[len_i])?;
        let u_arr = input_array(ctx, up, &[len_i])?;
        let act = activation::silu(&g_arr).map_err(invalid)?;
        let out = ops::multiply(&act, &u_arr).map_err(invalid)?;
        to_f32_vec(out, gate.len())
    })
}

pub(super) fn geglu(
    ctx: &PlatformContext,
    gate: &[f32],
    up: &[f32],
    tanh_approximate: bool,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_vector("geglu up", gate.len(), up.len())?;
    let len_i = dim_i32("geglu len", gate.len())?;
    with_stream(&ctx.stream, || {
        let g_arr = input_array(ctx, gate, &[len_i])?;
        let u_arr = input_array(ctx, up, &[len_i])?;
        let act = if tanh_approximate {
            activation::gelu_approximate(&g_arr)
        } else {
            activation::gelu(&g_arr)
        }
        .map_err(invalid)?;
        let out = ops::multiply(&act, &u_arr).map_err(invalid)?;
        to_f32_vec(out, gate.len())
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rope(
    ctx: &PlatformContext,
    x: &[f32],
    position: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    if num_heads == 0 || head_dim == 0 || head_dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
        return Err(crate::util::request_invalid(
            "rope requires num_heads > 0, even head_dim > 0 and positive finite theta",
        ));
    }
    let expected = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| crate::util::request_invalid("rope dimension overflow"))?;
    check_vector("rope x", expected, x.len())?;
    let pos_i = i32::try_from(position).map_err(|_| {
        crate::util::request_invalid(format!("rope position {position} exceeds i32 range"))
    })?;
    let heads_i = dim_i32("rope num_heads", num_heads)?;
    let hd_i = dim_i32("rope head_dim", head_dim)?;
    let expected_i = dim_i32("rope elements", expected)?;
    with_stream(&ctx.stream, || {
        let flat = input_array(ctx, x, &[expected_i])?;
        let shaped = flat.reshape(&[1, heads_i, 1, hd_i]).map_err(invalid)?;
        // traditional=false 对应 rotate-half（stride=head_dim/2）配对，与 CPU rope_inplace 一致。
        let rotated = fast::rope(
            &shaped,
            hd_i,
            false,
            Some(theta),
            1.0,
            pos_i,
            None::<&Array>,
        )
        .map_err(invalid)?;
        let out = rotated.reshape(&[expected_i]).map_err(invalid)?;
        to_f32_vec(out, expected)
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    ctx: &PlatformContext,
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
    require_available(ctx)?;
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(crate::util::request_invalid(
            "attention: num_heads, num_kv_heads and head_dim must be > 0",
        ));
    }
    if num_heads % num_kv_heads != 0 {
        return Err(crate::util::request_invalid(format!(
            "attention: num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
        )));
    }
    if causal && seq_q > seq_k {
        return Err(crate::util::request_invalid(format!(
            "attention: causal mask requires seq_q <= seq_k, got {seq_q} > {seq_k}"
        )));
    }
    if !scale.is_finite() {
        return Err(crate::util::request_invalid(format!(
            "attention: scale must be finite, got {scale}"
        )));
    }
    let q_dim = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| crate::util::request_invalid("attention q_dim overflow"))?;
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| crate::util::request_invalid("attention kv_dim overflow"))?;
    check_2d("attention q", seq_q, q_dim, q.len())?;
    check_2d("attention k", seq_k, kv_dim, k.len())?;
    check_2d("attention v", seq_k, kv_dim, v.len())?;
    let out_len = seq_q
        .checked_mul(q_dim)
        .ok_or_else(|| crate::util::request_invalid("attention output length overflow"))?;
    if out_len == 0 {
        return Ok(Vec::new());
    }
    let sq_i = dim_i32("attention seq_q", seq_q)?;
    let sk_i = dim_i32("attention seq_k", seq_k)?;
    let h_i = dim_i32("attention num_heads", num_heads)?;
    let kvh_i = dim_i32("attention num_kv_heads", num_kv_heads)?;
    let hd_i = dim_i32("attention head_dim", head_dim)?;
    let qd_i = dim_i32("attention q_dim", q_dim)?;
    with_stream(&ctx.stream, || {
        let q_arr = input_array(ctx, q, &[sq_i, qd_i])?
            .reshape(&[1, h_i, sq_i, hd_i])
            .map_err(invalid)?;
        let mut k_arr = input_array(ctx, k, &[sk_i, dim_i32("attention kv_dim", kv_dim)?])?
            .reshape(&[1, kvh_i, sk_i, hd_i])
            .map_err(invalid)?;
        let mut v_arr = input_array(ctx, v, &[sk_i, dim_i32("attention kv_dim", kv_dim)?])?
            .reshape(&[1, kvh_i, sk_i, hd_i])
            .map_err(invalid)?;
        if num_kv_heads != num_heads {
            let group = num_heads / num_kv_heads;
            let mut head_indices: Vec<i32> = Vec::with_capacity(num_heads);
            for head in 0..num_heads {
                let mapped = (head / group) as i32;
                head_indices.push(mapped);
            }
            let idx_arr = Array::from_slice(&head_indices, &[h_i]);
            k_arr = indexing::take_axis(&k_arr, &idx_arr, 1).map_err(invalid)?;
            v_arr = indexing::take_axis(&v_arr, &idx_arr, 1).map_err(invalid)?;
        }
        let mask: Option<ScaledDotProductAttentionMask<'_>> = if causal {
            Some(ScaledDotProductAttentionMask::Causal)
        } else {
            None
        };
        let out =
            fast::scaled_dot_product_attention(&q_arr, &k_arr, &v_arr, scale, mask, None::<&Array>)
                .map_err(invalid)?;
        let flat = out
            .contiguous()
            .map_err(invalid)?
            .reshape(&[sq_i, qd_i])
            .map_err(invalid)?;
        to_f32_vec(flat, out_len)
    })
}

pub(super) fn masked_mean_pool(
    ctx: &PlatformContext,
    hidden: &[f32],
    seq: usize,
    hidden_size: usize,
    mask: Option<&[f32]>,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_2d("masked_mean_pool hidden", seq, hidden_size, hidden.len())?;
    if let Some(m) = mask {
        check_vector("masked_mean_pool mask", seq, m.len())?;
    }
    if seq == 0 || hidden_size == 0 {
        return Ok(vec![0.0; hidden_size]);
    }
    let seq_i = dim_i32("pool seq", seq)?;
    let hs_i = dim_i32("pool hidden_size", hidden_size)?;
    with_stream(&ctx.stream, || {
        let h_arr = input_array(ctx, hidden, &[seq_i, hs_i])?;
        let pooled = match mask {
            Some(m) => {
                let m_arr = input_array(ctx, m, &[seq_i, 1])?;
                let weighted = ops::multiply(&h_arr, &m_arr).map_err(invalid)?;
                let sum_w = ops::sum_axis(&weighted, 0, Some(false)).map_err(invalid)?;
                let count = ops::sum_axis(&m_arr, 0, Some(false)).map_err(invalid)?;
                let ones = Array::from_f32(1.0);
                let count = ops::maximum(&count, &ones).map_err(invalid)?;
                ops::divide(&sum_w, &count).map_err(invalid)?
            }
            None => {
                let sum = ops::sum_axis(&h_arr, 0, Some(false)).map_err(invalid)?;
                ops::divide(&sum, Array::from_f32(seq as f32)).map_err(invalid)?
            }
        };
        to_f32_vec(pooled, hidden_size)
    })
}

pub(super) fn project_features(
    ctx: &PlatformContext,
    hidden: &[f32],
    hidden_dim: usize,
    feature_dim: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_vector("project_features hidden", hidden_dim, hidden.len())?;
    Ok(gsc_decision_core::kernels::ops::project_features(
        hidden,
        hidden_dim,
        feature_dim,
    ))
}

pub(super) fn residual_add(
    ctx: &PlatformContext,
    x: &[f32],
    residual: &[f32],
) -> Result<Vec<f32>, GscDecisionError> {
    require_available(ctx)?;
    check_vector("residual_add residual", x.len(), residual.len())?;
    let len_i = dim_i32("residual_add len", x.len())?;
    with_stream(&ctx.stream, || {
        let x_arr = input_array(ctx, x, &[len_i])?;
        let r_arr = input_array(ctx, residual, &[len_i])?;
        let out = ops::add(&x_arr, &r_arr).map_err(invalid)?;
        to_f32_vec(out, x.len())
    })
}
