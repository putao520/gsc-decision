#![allow(clippy::result_large_err)]
//! 内核标量参考对拍、引擎并发隔离、隐私/限额与长压 RSS 门（任务 5.2）。
//!
//! 契约锚：TEST-BACKEND-PARITY-1、TEST-KERNEL-STACK-1、TEST-RUNTIME-1、
//! TEST-PERF-LOAD-1、TEST-SECURITY-PRIVACY-1、TEST-PERF-BENCH-1。

use std::fs;
use std::sync::Arc;
use std::thread;

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use gsc_decision_core::backend::{MediaInput, MediaItem};
use gsc_decision_core::config::{DecisionConfig, DecisionLimits, EncoderBackendChoice};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::{CpuKernelBackend, KernelBackend, Tensor2D};
use gsc_decision_core::media::{resolve_media_ref, MediaSettings};
use gsc_decision_core::question::{
    validate_question_spec, QuestionSpec, DEFAULT_MAX_INSTRUCTIONS_CHARS, DEFAULT_MAX_OPTIONS,
    DEFAULT_MAX_OPTION_CHARS,
};
use gsc_decision_core::service::policy::{validate_policy, Policy, PolicyMode};
use gsc_decision_core::service::{validate_request_limits, DecisionEngine, DecisionResponse};

const KERNEL_TOL: f64 = 1e-5;

fn series(len: usize, scale: f32, shift: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) * scale + shift)
        .collect()
}

fn assert_close_tol(actual: f32, expected: f32, tol: f64, context: &str) {
    let a = f64::from(actual);
    let e = f64::from(expected);
    let diff = (a - e).abs();
    assert!(
        diff <= tol || diff <= tol * e.abs(),
        "{context}: actual={actual}, expected={expected}, abs_diff={diff}, tol={tol}"
    );
}

fn assert_slice_close(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: output length mismatch"
    );
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close_tol(*a, *e, KERNEL_TOL, &format!("{context}[{i}]"));
    }
}

fn assert_slice_bits_eq(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{context}[{i}]: bit mismatch {a} vs {b}"
        );
    }
}

fn ref_erf(x: f64) -> f64 {
    // erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1)/(n! (2n+1))，递推项避免阶乘溢出。
    let mut term = x;
    let mut sum = x;
    let x2 = x * x;
    for n in 1..=80u32 {
        let nf = f64::from(n);
        term *= -x2 * (2.0 * nf - 1.0) / (nf * (2.0 * nf + 1.0));
        sum += term;
    }
    2.0 * sum / std::f64::consts::PI.sqrt()
}

fn ref_sigmoid_scalar(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn ref_gelu_scalar(x: f32) -> f32 {
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + ref_erf(xf / std::f64::consts::SQRT_2))) as f32
}

fn ref_gelu_tanh_scalar(x: f32) -> f32 {
    let xf = f64::from(x);
    let c = (2.0 / std::f64::consts::PI).sqrt();
    (0.5 * xf * (1.0 + (c * (xf + 0.044_715 * xf * xf * xf)).tanh())) as f32
}

fn ref_silu_scalar(x: f32) -> f32 {
    let xf = f64::from(x);
    (xf * ref_sigmoid_scalar(xf)) as f32
}

fn ref_matmul(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for (i, out_row) in out.chunks_exact_mut(n).enumerate() {
        for (j, out_value) in out_row.iter_mut().enumerate() {
            let acc: f64 = (0..k)
                .map(|p| f64::from(a[i * k + p]) * f64::from(b[p * n + j]))
                .sum();
            *out_value = acc as f32;
        }
    }
    out
}

fn ref_linear(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for (x_row, out_row) in x.chunks_exact(in_dim).zip(out.chunks_exact_mut(out_dim)) {
        for (o, out_value) in out_row.iter_mut().enumerate() {
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc: f64 = x_row
                .iter()
                .zip(w_row.iter())
                .map(|(xv, wv)| f64::from(*xv) * f64::from(*wv))
                .sum();
            if let Some(b) = bias {
                acc += f64::from(b[o]);
            }
            *out_value = acc as f32;
        }
    }
    out
}

fn ref_bilinear(a: &[f32], b: &[f32], k: usize, dim: usize, scale: f32) -> Vec<f32> {
    (0..k)
        .map(|i| {
            let row = &b[i * dim..(i + 1) * dim];
            let dot: f64 = a
                .iter()
                .zip(row.iter())
                .map(|(av, bv)| f64::from(*av) * f64::from(*bv))
                .sum();
            (dot * f64::from(scale)) as f32
        })
        .collect()
}

fn ref_softmax_rows(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * cols);
    let mut out = vec![0.0f32; x.len()];
    for (src, dst) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        let max = src
            .iter()
            .map(|v| f64::from(*v))
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = src.iter().map(|s| (f64::from(*s) - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for (d, e) in dst.iter_mut().zip(exps.iter()) {
            *d = (e / sum) as f32;
        }
    }
    out
}

fn ref_layer_norm(x: &[f32], dim: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(dim) {
        let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|v| {
                let d = f64::from(*v) - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        for (j, v) in row.iter().enumerate() {
            let value =
                (f64::from(*v) - mean) * inv_std * f64::from(weight[j]) + f64::from(bias[j]);
            out.push(value as f32);
        }
    }
    out
}

fn ref_rms_norm(x: &[f32], dim: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(dim) {
        let mean_sq = row
            .iter()
            .map(|v| {
                let xf = f64::from(*v);
                xf * xf
            })
            .sum::<f64>()
            / dim as f64;
        let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        for (j, v) in row.iter().enumerate() {
            out.push((f64::from(*v) * inv * f64::from(weight[j])) as f32);
        }
    }
    out
}

fn ref_rope(x: &[f32], position: usize, num_heads: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    assert_eq!(x.len(), num_heads * head_dim);
    let mut out = x.to_vec();
    let half = head_dim / 2;
    for (src_head, dst_head) in x.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)) {
        for (j, (x0, x1)) in src_head[..half]
            .iter()
            .zip(src_head[half..].iter())
            .enumerate()
        {
            let angle =
                position as f64 * f64::from(theta).powf(-(2.0 * j as f64) / head_dim as f64);
            let (sin, cos) = angle.sin_cos();
            dst_head[j] = (f64::from(*x0) * cos - f64::from(*x1) * sin) as f32;
            dst_head[j + half] = (f64::from(*x1) * cos + f64::from(*x0) * sin) as f32;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_attention(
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
) -> (Vec<f32>, Vec<f64>) {
    let group = num_heads / num_kv_heads;
    let q_stride = num_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let mut out = vec![0.0f32; seq_q * q_stride];
    let mut all_weights = vec![0.0f64; seq_q * num_heads * seq_k];
    for (i, q_row) in q.chunks_exact(q_stride).enumerate() {
        let last_allowed = if causal {
            i + (seq_k - seq_q)
        } else {
            seq_k - 1
        };
        for h in 0..num_heads {
            let kvh = h / group;
            let q_base = i * q_stride + h * head_dim;
            let q_vec = &q_row[h * head_dim..(h + 1) * head_dim];
            let scores: Vec<f64> = (0..seq_k)
                .map(|p| {
                    if p <= last_allowed && key_mask.is_none_or(|mask| mask[p] > 0.0) {
                        let k_row = &k[p * kv_stride + kvh * head_dim
                            ..(p * kv_stride + (kvh + 1) * head_dim)];
                        let dot: f64 = q_vec
                            .iter()
                            .zip(k_row.iter())
                            .map(|(qv, kv)| f64::from(*qv) * f64::from(*kv))
                            .sum();
                        dot * f64::from(scale)
                    } else {
                        f64::NEG_INFINITY
                    }
                })
                .collect();
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut weights: Vec<f64> = scores
                .iter()
                .map(|s| {
                    if s.is_finite() {
                        (s - max_score).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum: f64 = weights.iter().sum();
            for w in weights.iter_mut() {
                *w /= sum;
            }
            let w_base = (i * num_heads + h) * seq_k;
            all_weights[w_base..w_base + seq_k].copy_from_slice(&weights);
            for (d, out_value) in out[q_base..q_base + head_dim].iter_mut().enumerate() {
                let acc: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(p, w)| w * f64::from(v[p * kv_stride + kvh * head_dim + d]))
                    .sum();
                *out_value = acc as f32;
            }
        }
    }
    (out, all_weights)
}

fn ref_masked_mean_pool(hidden: &[f32], hidden_size: usize, mask: Option<&[f32]>) -> Vec<f32> {
    if hidden_size == 0 {
        return Vec::new();
    }
    let mut acc = vec![0.0f64; hidden_size];
    let mut count = 0.0f64;
    for (t, row) in hidden.chunks_exact(hidden_size).enumerate() {
        let weight = mask.map_or(1.0, |m| f64::from(m[t]));
        count += weight;
        for (j, v) in row.iter().enumerate() {
            acc[j] += f64::from(*v) * weight;
        }
    }
    let denom = if mask.is_some() {
        count.max(1.0)
    } else {
        count
    };
    acc.into_iter().map(|v| (v / denom) as f32).collect()
}

fn ref_project_features(hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
    assert_eq!(hidden.len(), hidden_dim);
    let mut out = vec![0.0f32; feature_dim];
    for (dst, src) in out.iter_mut().zip(hidden.iter()) {
        *dst = *src;
    }
    out
}

fn assert_request_invalid<T>(result: Result<T, GscDecisionError>, label: &str) {
    match result {
        Err(err) => assert_eq!(
            err.code,
            ErrorCode::RequestInvalid,
            "{label}: unexpected error {err}"
        ),
        Ok(_) => panic!("{label}: expected RequestInvalid error"),
    }
}

#[test]
fn cpu_kernel_single_thread_matches_scalar_reference() {
    let backend = CpuKernelBackend::new(1);

    for (m, k, n) in [(5usize, 13usize, 9usize), (37, 65, 70), (33, 17, 35)] {
        let a = series(m * k, 0.006, 0.07);
        let b = series(k * n, 0.008, -0.03);
        let got = backend.matmul(&a, m, k, &b, n).expect("matmul");
        let expected = ref_matmul(&a, m, k, &b, n);
        assert_slice_close(&got, &expected, &format!("matmul {m}x{k}x{n}"));
    }

    let (rows, in_dim, out_dim) = (6usize, 11usize, 7usize);
    let x = series(rows * in_dim, 0.02, 0.3);
    let weight = series(out_dim * in_dim, 0.03, -0.2);
    let bias = series(out_dim, 0.05, 0.4);
    for bias_arg in [None, Some(bias.as_slice())] {
        let got = backend
            .linear(&x, rows, in_dim, &weight, out_dim, bias_arg)
            .expect("linear");
        let expected = ref_linear(&x, rows, in_dim, &weight, out_dim, bias_arg);
        assert_slice_close(&got, &expected, "linear");
    }

    let (dim, k) = (13usize, 6usize);
    let a_vec = series(dim, 0.05, 0.25);
    let b_mat = series(k * dim, 0.04, -0.15);
    let bil = backend
        .bilinear(&a_vec, &b_mat, k, dim, -0.37)
        .expect("bilinear");
    assert_slice_close(
        &bil,
        &ref_bilinear(&a_vec, &b_mat, k, dim, -0.37),
        "bilinear",
    );

    let table = series(9 * 7, 0.06, 0.4);
    for index in [0u32, 4, 8] {
        let got = backend.embedding(&table, 7, index).expect("embedding");
        let start = index as usize * 7;
        assert_slice_close(&got, &table[start..start + 7], "embedding row");
    }

    let mut sm = series(4 * 9, 0.35, 0.15);
    for (row, offset) in sm
        .as_chunks_mut::<9>()
        .0
        .iter_mut()
        .zip([1_000.0f32, -500.0, 25.0, 0.0])
    {
        for value in row.iter_mut() {
            *value += offset;
        }
    }
    let expected_sm = ref_softmax_rows(&sm, 4, 9);
    backend.softmax_rows(&mut sm, 4, 9);
    assert_slice_close(&sm, &expected_sm, "softmax_rows");
    for row in sm.as_chunks::<9>().0 {
        let sum: f64 = row.iter().map(|v| f64::from(*v)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "softmax row sum={sum}");
    }

    let mut sig = series(37, 0.45, -0.2);
    sig.extend_from_slice(&[-40.0, -20.0, 20.0, 40.0]);
    let expected_sig: Vec<f32> = sig
        .iter()
        .map(|v| ref_sigmoid_scalar(f64::from(*v)) as f32)
        .collect();
    backend.sigmoid_inplace(&mut sig);
    assert_slice_close(&sig, &expected_sig, "sigmoid_inplace");

    let (nrows, ndim) = (4usize, 12usize);
    let norm_input = series(nrows * ndim, 0.08, 3.5);
    let norm_weight = series(ndim, 0.05, 1.3);
    let norm_bias = series(ndim, 0.07, -0.4);
    let mut ln = norm_input.clone();
    backend
        .layer_norm(&mut ln, nrows, ndim, &norm_weight, &norm_bias, 1e-5)
        .expect("layer_norm");
    assert_slice_close(
        &ln,
        &ref_layer_norm(&norm_input, ndim, &norm_weight, &norm_bias, 1e-5),
        "layer_norm",
    );

    let mut rms = norm_input.clone();
    backend
        .rms_norm(&mut rms, nrows, ndim, &norm_weight, 1e-6)
        .expect("rms_norm");
    assert_slice_close(
        &rms,
        &ref_rms_norm(&norm_input, ndim, &norm_weight, 1e-6),
        "rms_norm",
    );

    let act: Vec<f32> = (0..64)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.28 + 0.35)
        .collect();
    let mut gelu_x = act.clone();
    backend.gelu(&mut gelu_x);
    let expected_gelu: Vec<f32> = act.iter().map(|v| ref_gelu_scalar(*v)).collect();
    assert_slice_close(&gelu_x, &expected_gelu, "gelu");

    let mut gelu_tanh_x = act.clone();
    backend.gelu_tanh(&mut gelu_tanh_x);
    let expected_gelu_tanh: Vec<f32> = act.iter().map(|v| ref_gelu_tanh_scalar(*v)).collect();
    assert_slice_close(&gelu_tanh_x, &expected_gelu_tanh, "gelu_tanh");

    let mut silu_x = act.clone();
    backend.silu(&mut silu_x);
    let expected_silu: Vec<f32> = act.iter().map(|v| ref_silu_scalar(*v)).collect();
    assert_slice_close(&silu_x, &expected_silu, "silu");

    let up = series(29, 0.06, 0.5);
    let mut swiglu_gate: Vec<f32> = (0..29)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.35 - 0.2)
        .collect();
    let orig_swiglu = swiglu_gate.clone();
    backend.swiglu(&mut swiglu_gate, &up).expect("swiglu");
    let expected_swiglu: Vec<f32> = orig_swiglu
        .iter()
        .zip(up.iter())
        .map(|(g, u)| ref_silu_scalar(*g) * *u)
        .collect();
    assert_slice_close(&swiglu_gate, &expected_swiglu, "swiglu");

    let up_geglu = series(31, 0.06, 0.5);
    for tanh_approximate in [false, true] {
        let mut gate: Vec<f32> = (0..31)
            .map(|i| ((i % 21) as f32 - 10.0) * 0.3 + 0.2)
            .collect();
        let orig = gate.clone();
        backend
            .geglu(&mut gate, &up_geglu, tanh_approximate)
            .expect("geglu");
        let expected: Vec<f32> = orig
            .iter()
            .zip(up_geglu.iter())
            .map(|(g, u)| {
                let act_value = if tanh_approximate {
                    ref_gelu_tanh_scalar(*g)
                } else {
                    ref_gelu_scalar(*g)
                };
                act_value * *u
            })
            .collect();
        assert_slice_close(&gate, &expected, "geglu");
    }

    for (position, theta) in [(0usize, 10_000.0f32), (7, 10_000.0), (123, 500_000.0)] {
        let original = series(3 * 8, 0.11, 0.2);
        let mut got = original.clone();
        backend.rope(&mut got, position, 3, 8, theta);
        assert_slice_close(&got, &ref_rope(&original, position, 3, 8, theta), "rope");
    }

    let (seq_q, seq_k, heads, kv_heads, hd) = (4usize, 6usize, 4usize, 2usize, 5usize);
    let q = series(seq_q * heads * hd, 0.08, 0.12);
    let k = series(seq_k * kv_heads * hd, 0.07, -0.1);
    let v = series(seq_k * kv_heads * hd, 0.09, 0.3);
    let scale = 1.0f32 / (hd as f32).sqrt();
    for causal in [false, true] {
        let got = backend
            .attention(&q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, causal, scale)
            .expect("attention GQA");
        let (expected, _) = ref_attention(
            &q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, causal, scale, None,
        );
        assert_slice_close(&got, &expected, "attention GQA");
    }

    let mha_heads = 4usize;
    let mha_k = series(seq_k * mha_heads * hd, 0.06, 0.05);
    let mha_v = series(seq_k * mha_heads * hd, 0.09, -0.2);
    for causal in [false, true] {
        let got = backend
            .attention(
                &q, &mha_k, &mha_v, seq_q, seq_k, mha_heads, mha_heads, hd, causal, scale,
            )
            .expect("attention MHA");
        let (expected, _) = ref_attention(
            &q, &mha_k, &mha_v, seq_q, seq_k, mha_heads, mha_heads, hd, causal, scale, None,
        );
        assert_slice_close(&got, &expected, "attention MHA");
    }

    let direct = backend
        .attention(&q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, false, scale)
        .expect("attention direct");
    let masked_none = backend
        .attention_masked(
            &q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, false, scale, None,
        )
        .expect("attention_masked None");
    assert_slice_bits_eq(
        &masked_none,
        &direct,
        "attention_masked None equals attention",
    );

    let mask = [1.0f32, 0.0, 1.0, 1.0, 0.0, 1.0];
    let got_masked = backend
        .attention_masked(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            scale,
            Some(&mask),
        )
        .expect("attention_masked");
    let (expected_masked, weights) = ref_attention(
        &q,
        &k,
        &v,
        seq_q,
        seq_k,
        heads,
        kv_heads,
        hd,
        false,
        scale,
        Some(&mask),
    );
    assert_slice_close(&got_masked, &expected_masked, "attention_masked non-causal");
    for w_row in weights.chunks_exact(seq_k) {
        for (p, (w, &m)) in w_row.iter().zip(mask.iter()).enumerate() {
            if m <= 0.0 {
                assert!(w.abs() <= 1e-30, "padding weight nonzero at p={p}: {w}");
            }
        }
    }

    let kv_stride = kv_heads * hd;
    let mut v_perturbed = v.clone();
    for (p, &m) in mask.iter().enumerate() {
        if m <= 0.0 {
            for value in v_perturbed[p * kv_stride..(p + 1) * kv_stride].iter_mut() {
                *value += 19.0;
            }
        }
    }
    let perturbed_out = backend
        .attention_masked(
            &q,
            &k,
            &v_perturbed,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            scale,
            Some(&mask),
        )
        .expect("attention_masked perturbed padding values");
    assert_slice_close(
        &perturbed_out,
        &got_masked,
        "padding values have zero weight",
    );

    let causal_mask = [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
    let got_causal_masked = backend
        .attention_masked(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            true,
            scale,
            Some(&causal_mask),
        )
        .expect("attention_masked causal");
    let (expected_causal_masked, _) = ref_attention(
        &q,
        &k,
        &v,
        seq_q,
        seq_k,
        heads,
        kv_heads,
        hd,
        true,
        scale,
        Some(&causal_mask),
    );
    assert_slice_close(&got_causal_masked, &expected_causal_masked, "causal+mask");

    assert_request_invalid(
        backend.attention_masked(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            scale,
            Some(&mask[..seq_k - 1]),
        ),
        "attention_masked wrong key_mask length",
    );

    let hidden = series(4 * 5, 0.13, 1.2);
    let pool_none = backend.masked_mean_pool(&hidden, 4, 5, None);
    assert_slice_close(
        &pool_none,
        &ref_masked_mean_pool(&hidden, 5, None),
        "pool None",
    );
    let pool_mask = [1.0f32, 0.0, 1.0, 0.0];
    let pool_some = backend.masked_mean_pool(&hidden, 4, 5, Some(&pool_mask));
    assert_slice_close(
        &pool_some,
        &ref_masked_mean_pool(&hidden, 5, Some(&pool_mask)),
        "pool with mask",
    );
    let pool_zero = backend.masked_mean_pool(&hidden, 4, 5, Some(&[0.0, 0.0, 0.0, 0.0]));
    assert_slice_close(&pool_zero, &[0.0f32; 5], "pool all-zero mask");

    let proj_input = series(9, 0.2, -0.7);
    let truncated = backend.project_features(&proj_input, 9, 4);
    assert_slice_close(
        &truncated,
        &ref_project_features(&proj_input, 9, 4),
        "project truncate",
    );
    let padded = backend.project_features(&proj_input[..4], 4, 10);
    assert_slice_close(
        &padded,
        &ref_project_features(&proj_input[..4], 4, 10),
        "project pad",
    );

    let mut residual_x = series(23, 0.14, 0.5);
    let residual = series(23, 0.09, -0.6);
    let expected_residual: Vec<f32> = residual_x
        .iter()
        .zip(residual.iter())
        .map(|(x, r)| *x + *r)
        .collect();
    backend
        .residual_add(&mut residual_x, &residual)
        .expect("residual_add");
    assert_slice_close(&residual_x, &expected_residual, "residual_add");
}

#[test]
fn cpu_kernel_multithread_matches_scalar_reference() {
    let backend4 = CpuKernelBackend::new(4);
    let backend1 = CpuKernelBackend::new(1);
    assert_eq!(backend4.threads, 4);

    let (m, k, n) = (256usize, 256usize, 256usize);
    let a_mm = Arc::new(series(m * k, 0.002, 0.03));
    let b_mm = Arc::new(series(k * n, 0.0025, -0.02));
    let expected_mm = Arc::new(ref_matmul(&a_mm, m, k, &b_mm, n));
    let mm4 = backend4.matmul(&a_mm, m, k, &b_mm, n).expect("mt matmul 4");
    let mm1 = backend1.matmul(&a_mm, m, k, &b_mm, n).expect("mt matmul 1");
    assert_slice_close(&mm4, &expected_mm, "4-thread matmul vs scalar");
    assert_slice_close(&mm4, &mm1, "4-thread matmul vs 1-thread matmul");
    assert_slice_bits_eq(&mm4, &mm1, "matmul deterministic across thread settings");

    let (rows, in_dim, out_dim) = (160usize, 128usize, 192usize);
    let lx = series(rows * in_dim, 0.004, 0.1);
    let lw = series(out_dim * in_dim, 0.005, -0.04);
    let lb = series(out_dim, 0.02, 0.3);
    let expected_linear = Arc::new(ref_linear(&lx, rows, in_dim, &lw, out_dim, Some(&lb)));
    let linear4 = backend4
        .linear(&lx, rows, in_dim, &lw, out_dim, Some(&lb))
        .expect("mt linear 4");
    let linear1 = backend1
        .linear(&lx, rows, in_dim, &lw, out_dim, Some(&lb))
        .expect("mt linear 1");
    assert_slice_close(&linear4, &expected_linear, "4-thread linear vs scalar");
    assert_slice_close(&linear4, &linear1, "4-thread linear vs 1-thread linear");

    let norm_rows = 128usize;
    let norm_dim = 160usize;
    let norm_x = series(norm_rows * norm_dim, 0.03, 2.2);
    let norm_w = series(norm_dim, 0.04, 1.1);
    let norm_b = series(norm_dim, 0.05, -0.2);
    let expected_ln = Arc::new(ref_layer_norm(&norm_x, norm_dim, &norm_w, &norm_b, 1e-5));
    let mut ln4 = norm_x.clone();
    backend4
        .layer_norm(&mut ln4, norm_rows, norm_dim, &norm_w, &norm_b, 1e-5)
        .expect("mt layer_norm 4");
    let mut ln1 = norm_x.clone();
    backend1
        .layer_norm(&mut ln1, norm_rows, norm_dim, &norm_w, &norm_b, 1e-5)
        .expect("mt layer_norm 1");
    assert_slice_close(&ln4, &expected_ln, "4-thread layer_norm vs scalar");
    assert_slice_close(&ln4, &ln1, "4-thread layer_norm vs 1-thread layer_norm");

    let (seq_q, seq_k, heads, kv_heads, hd) = (24usize, 28usize, 8usize, 2usize, 16usize);
    let aq = Arc::new(series(seq_q * heads * hd, 0.03, 0.1));
    let ak = Arc::new(series(seq_k * kv_heads * hd, 0.025, -0.08));
    let av = Arc::new(series(seq_k * kv_heads * hd, 0.035, 0.2));
    let scale = 1.0f32 / (hd as f32).sqrt();
    let (expected_attn_vec, _) = ref_attention(
        &aq, &ak, &av, seq_q, seq_k, heads, kv_heads, hd, true, scale, None,
    );
    let expected_attn = Arc::new(expected_attn_vec);
    let attn4 = backend4
        .attention(
            &aq, &ak, &av, seq_q, seq_k, heads, kv_heads, hd, true, scale,
        )
        .expect("mt attention 4");
    let attn1 = backend1
        .attention(
            &aq, &ak, &av, seq_q, seq_k, heads, kv_heads, hd, true, scale,
        )
        .expect("mt attention 1");
    assert_slice_close(&attn4, &expected_attn, "4-thread attention vs scalar");
    assert_slice_close(&attn4, &attn1, "4-thread attention vs 1-thread attention");

    let shared = Arc::new(backend4);
    let mut handles = Vec::new();
    for _ in 0..8 {
        let b = Arc::clone(&shared);
        let a_mm = Arc::clone(&a_mm);
        let b_mm = Arc::clone(&b_mm);
        let expected_mm = Arc::clone(&expected_mm);
        let expected_linear = Arc::clone(&expected_linear);
        let lx = lx.clone();
        let lw = lw.clone();
        let lb = lb.clone();
        let norm_x = norm_x.clone();
        let norm_w = norm_w.clone();
        let norm_b = norm_b.clone();
        let expected_ln = Arc::clone(&expected_ln);
        let aq = Arc::clone(&aq);
        let ak = Arc::clone(&ak);
        let av = Arc::clone(&av);
        let expected_attn = Arc::clone(&expected_attn);
        handles.push(thread::spawn(move || {
            let mut runs = Vec::new();
            for _ in 0..2 {
                let mm = b.matmul(&a_mm, m, k, &b_mm, n).expect("concurrent matmul");
                assert_slice_close(&mm, &expected_mm, "concurrent matmul scalar");
                let lin = b
                    .linear(&lx, rows, in_dim, &lw, out_dim, Some(&lb))
                    .expect("concurrent linear");
                assert_slice_close(&lin, &expected_linear, "concurrent linear scalar");
                let mut ln = norm_x.clone();
                b.layer_norm(&mut ln, norm_rows, norm_dim, &norm_w, &norm_b, 1e-5)
                    .expect("concurrent layer_norm");
                assert_slice_close(&ln, &expected_ln, "concurrent layer_norm scalar");
                let attn = b
                    .attention(
                        &aq, &ak, &av, seq_q, seq_k, heads, kv_heads, hd, true, scale,
                    )
                    .expect("concurrent attention");
                assert_slice_close(&attn, &expected_attn, "concurrent attention scalar");
                runs.push(vec![mm, lin, ln, attn]);
            }
            for (slot, (first, second)) in runs[0].iter().zip(runs[1].iter()).enumerate() {
                assert_slice_bits_eq(first, second, &format!("repeatable output {slot}"));
            }
            runs.pop().expect("second run outputs")
        }));
    }

    let mut thread_outputs = Vec::new();
    for handle in handles {
        thread_outputs.push(handle.join().expect("kernel worker thread panicked"));
    }
    let first = thread_outputs.first().expect("eight thread outputs");
    for other in thread_outputs.iter().skip(1) {
        for (slot, (a, b)) in first.iter().zip(other.iter()).enumerate() {
            assert_slice_bits_eq(a, b, &format!("cross-thread identical output {slot}"));
        }
    }
}

#[test]
fn cpu_kernel_rejects_invalid_shapes() {
    let backend = CpuKernelBackend::new(1);

    assert_request_invalid(Tensor2D::new(2, 2, vec![1.0; 3]), "Tensor2D len mismatch");
    assert_request_invalid(
        Tensor2D::new(usize::MAX, 2, Vec::new()),
        "Tensor2D overflow",
    );

    assert_request_invalid(
        backend.matmul(&[1.0; 3], 2, 2, &[1.0; 4], 2),
        "matmul A len",
    );
    assert_request_invalid(
        backend.matmul(&[1.0; 4], 2, 2, &[1.0; 3], 2),
        "matmul B len",
    );
    assert_request_invalid(
        backend.matmul(&[], usize::MAX, 2, &[], 2),
        "matmul dimension overflow",
    );

    let lx = [0.5f32; 6];
    let lw = [0.25f32; 12];
    let lb = [0.1f32; 3];
    assert_request_invalid(
        backend.linear(&lx[..5], 2, 3, &lw, 3, Some(&lb)),
        "linear x len",
    );
    assert_request_invalid(
        backend.linear(&lx, 2, 3, &lw[..11], 3, Some(&lb)),
        "linear weight len",
    );
    assert_request_invalid(
        backend.linear(&lx, 2, 3, &lw, 3, Some(&lb[..2])),
        "linear bias len",
    );

    assert_request_invalid(
        backend.bilinear(&[1.0; 3], &[1.0; 8], 2, 4, 1.0),
        "bilinear a len",
    );
    assert_request_invalid(
        backend.bilinear(&[1.0; 4], &[1.0; 7], 2, 4, 1.0),
        "bilinear b len",
    );
    assert_request_invalid(
        backend.bilinear(&[1.0; 4], &[1.0; 8], 2, 4, f32::NAN),
        "bilinear NaN scale",
    );
    assert_request_invalid(
        backend.bilinear(&[1.0; 4], &[1.0; 8], 2, 4, f32::INFINITY),
        "bilinear infinite scale",
    );

    assert_request_invalid(backend.embedding(&[1.0; 8], 0, 0), "embedding zero dim");
    assert_request_invalid(
        backend.embedding(&[1.0; 7], 4, 0),
        "embedding indivisible table",
    );
    assert_request_invalid(
        backend.embedding(&[1.0; 12], 4, 3),
        "embedding out of range index",
    );
    assert_request_invalid(
        backend.embedding(&[1.0; 12], 4, u32::MAX),
        "embedding huge index",
    );

    let nx = [1.0f32; 8];
    let nw = [1.0f32; 4];
    let nb = [0.0f32; 4];
    assert_request_invalid(
        backend.layer_norm(&mut [0.0; 7], 2, 4, &nw, &nb, 1e-5),
        "layer_norm x len",
    );
    assert_request_invalid(
        backend.layer_norm(&mut nx.clone(), 2, 4, &nw[..3], &nb, 1e-5),
        "layer_norm weight len",
    );
    assert_request_invalid(
        backend.layer_norm(&mut nx.clone(), 2, 4, &nw, &nb[..3], 1e-5),
        "layer_norm bias len",
    );
    for eps in [0.0f32, -1e-5, f32::NAN, f32::INFINITY] {
        assert_request_invalid(
            backend.layer_norm(&mut nx.clone(), 2, 4, &nw, &nb, eps),
            "layer_norm invalid eps",
        );
        assert_request_invalid(
            backend.rms_norm(&mut nx.clone(), 2, 4, &nw, eps),
            "rms_norm invalid eps",
        );
    }
    assert_request_invalid(
        backend.rms_norm(&mut nx.clone(), 2, 4, &nw[..3], 1e-5),
        "rms_norm weight len",
    );
    assert_request_invalid(
        backend.rms_norm(&mut [0.0; 5], 2, 4, &nw, 1e-5),
        "rms_norm x len",
    );

    assert_request_invalid(
        backend.swiglu(&mut [1.0; 3], &[1.0; 2]),
        "swiglu up length mismatch",
    );
    assert_request_invalid(
        backend.geglu(&mut [1.0; 3], &[1.0; 4], false),
        "geglu up length mismatch false",
    );
    assert_request_invalid(
        backend.geglu(&mut [1.0; 3], &[1.0; 4], true),
        "geglu up length mismatch true",
    );
    assert_request_invalid(
        backend.residual_add(&mut [1.0; 3], &[1.0; 2]),
        "residual_add length mismatch",
    );

    let (seq_q, seq_k, heads, kv_heads, hd) = (4usize, 3usize, 4usize, 2usize, 4usize);
    let q = vec![0.1f32; seq_q * heads * hd];
    let k = vec![0.2f32; seq_k * kv_heads * hd];
    let v = vec![0.3f32; seq_k * kv_heads * hd];
    assert_request_invalid(
        backend.attention(&q, &k, &v, seq_q, seq_k, 0, kv_heads, hd, false, 1.0),
        "attention zero num_heads",
    );
    assert_request_invalid(
        backend.attention(&q, &k, &v, seq_q, seq_k, heads, 0, hd, false, 1.0),
        "attention zero num_kv_heads",
    );
    assert_request_invalid(
        backend.attention(&q, &k, &v, seq_q, seq_k, heads, kv_heads, 0, false, 1.0),
        "attention zero head_dim",
    );
    assert_request_invalid(
        backend.attention(&q, &k, &v, seq_q, seq_k, 3, kv_heads, hd, false, 1.0),
        "attention num_heads not divisible by num_kv_heads",
    );
    assert_request_invalid(
        backend.attention(&q, &k, &v, seq_q, seq_k, heads, kv_heads, hd, true, 1.0),
        "attention causal seq_q > seq_k",
    );
    assert_request_invalid(
        backend.attention(
            &q[..q.len() - 1],
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            1.0,
        ),
        "attention q buffer len",
    );
    assert_request_invalid(
        backend.attention(
            &q,
            &k[..k.len() - 1],
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            1.0,
        ),
        "attention k buffer len",
    );
    assert_request_invalid(
        backend.attention(
            &q,
            &k,
            &v[..v.len() - 1],
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            1.0,
        ),
        "attention v buffer len",
    );
    assert_request_invalid(
        backend.attention(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            f32::NAN,
        ),
        "attention NaN scale",
    );
    assert_request_invalid(
        backend.attention(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            f32::INFINITY,
        ),
        "attention infinite scale",
    );

    let mask_short = vec![1.0f32; seq_k - 1];
    assert_request_invalid(
        backend.attention_masked(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            1.0,
            Some(&mask_short),
        ),
        "attention_masked mask length",
    );
    assert_request_invalid(
        backend.attention_masked(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            3,
            kv_heads,
            hd,
            false,
            1.0,
            Some(&[1.0; 3]),
        ),
        "attention_masked head divisibility",
    );
    assert_request_invalid(
        backend.attention_masked(
            &q,
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            true,
            1.0,
            Some(&[1.0; 3]),
        ),
        "attention_masked causal seq_q > seq_k",
    );
    assert_request_invalid(
        backend.attention_masked(
            &q[..q.len() - 1],
            &k,
            &v,
            seq_q,
            seq_k,
            heads,
            kv_heads,
            hd,
            false,
            1.0,
            Some(&[1.0; 3]),
        ),
        "attention_masked q buffer len",
    );
}

fn base_hash_config(dir: &std::path::Path, cache_size: usize) -> DecisionConfig {
    DecisionConfig {
        checkpoint_dir: dir.to_string_lossy().into_owned(),
        encoder_backend: EncoderBackendChoice::Hash,
        feature_dim: 64,
        untrained: "allow".to_string(),
        warmup: false,
        cache_size,
        device_cache: None,
        ..DecisionConfig::default()
    }
}

fn engine_questions() -> IndexMap<String, QuestionSpec> {
    let mut questions = IndexMap::new();
    questions.insert(
        "urgent".to_string(),
        QuestionSpec::Noul {
            instructions: "Is this state urgent?".to_string(),
            criteria: Some(["yes".to_string(), "no".to_string()]),
        },
    );
    questions.insert(
        "route".to_string(),
        QuestionSpec::Choice {
            instructions: "Pick a queue".to_string(),
            options: vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()],
            criteria: None,
        },
    );
    questions.insert(
        "severity".to_string(),
        QuestionSpec::Score {
            instructions: "Rate severity".to_string(),
            levels: vec!["low".to_string(), "medium".to_string(), "high".to_string()],
            criteria: None,
        },
    );
    questions
}

fn simple_questions() -> IndexMap<String, QuestionSpec> {
    let mut questions = IndexMap::new();
    questions.insert(
        "ok".to_string(),
        QuestionSpec::Noul {
            instructions: "Is everything nominal?".to_string(),
            criteria: None,
        },
    );
    questions
}

fn decisions_json(response: &DecisionResponse) -> String {
    serde_json::to_string(&response.decisions).expect("serialize response decisions")
}

#[test]
fn engine_concurrent_decide_matches_serial_under_load() {
    let temp = tempfile::tempdir().expect("checkpoint tempdir");
    let engine = Arc::new(DecisionEngine::new(base_hash_config(temp.path(), 64)).expect("engine"));
    assert_eq!(engine.readiness()["ready"], json!(true));

    let questions = Arc::new(engine_questions());
    let states = Arc::new(
        (0..16)
            .map(|i| {
                format!(
                    "serial baseline state {i}: deploy region {}/status {}",
                    i % 4,
                    i % 3
                )
            })
            .collect::<Vec<_>>(),
    );
    let policy = Policy {
        mode: PolicyMode::Abstain,
        ..Policy::default()
    };

    let mut baseline = Vec::with_capacity(states.len());
    for state in states.iter() {
        let response = engine
            .decide(state, &questions, &MediaInput::default(), Some(&policy))
            .expect("serial baseline decide");
        baseline.push(decisions_json(&response));
    }
    let baseline = Arc::new(baseline);

    let mut handles = Vec::new();
    for tid in 0..8usize {
        let engine = Arc::clone(&engine);
        let questions = Arc::clone(&questions);
        let states = Arc::clone(&states);
        let baseline = Arc::clone(&baseline);
        let policy = policy.clone();
        handles.push(thread::spawn(move || {
            for step in 0..60usize {
                assert_eq!(
                    engine.readiness().get("ready"),
                    Some(&json!(true)),
                    "engine must stay ready during load"
                );
                assert!(engine.info().is_object(), "info() must return JSON object");

                let idx = (tid * 7 + step * 3) % states.len();
                let response = engine
                    .decide(
                        &states[idx],
                        &questions,
                        &MediaInput::default(),
                        Some(&policy),
                    )
                    .expect("concurrent decide");
                assert_eq!(
                    &decisions_json(&response),
                    &baseline[idx],
                    "decide decisions differ from serial baseline"
                );

                let batch_indices = [idx, (idx + 1) % states.len(), (idx + 5) % states.len()];
                let batch_states: Vec<String> =
                    batch_indices.iter().map(|&i| states[i].clone()).collect();
                let batch = engine
                    .decide_many(&batch_states, &questions, Some(&policy))
                    .expect("concurrent decide_many");
                assert_eq!(batch.len(), batch_indices.len(), "decide_many length");
                for (position, response) in batch.iter().enumerate() {
                    let expected_idx = batch_indices[position];
                    assert_eq!(
                        &decisions_json(response),
                        &baseline[expected_idx],
                        "decide_many order/content mismatch at position {position}"
                    );
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("load worker thread panicked");
    }

    assert_eq!(engine.readiness()["ready"], json!(true));
    engine.shutdown();
    engine.shutdown();
    assert_eq!(engine.readiness()["ready"], json!(false));

    let mut shutdown_handles = Vec::new();
    for tid in 0..8usize {
        let engine = Arc::clone(&engine);
        let questions = Arc::clone(&questions);
        let states = Arc::clone(&states);
        shutdown_handles.push(thread::spawn(move || {
            for step in 0..12usize {
                let idx = (tid + step) % states.len();
                let next = (idx + 1) % states.len();
                let single_err = engine
                    .decide(&states[idx], &questions, &MediaInput::default(), None)
                    .expect_err("decide after shutdown must fail");
                assert_eq!(single_err.code, ErrorCode::EngineShutdown);
                let batch_states = [states[idx].clone(), states[next].clone()];
                let batch_err = engine
                    .decide_many(&batch_states, &questions, None)
                    .expect_err("decide_many after shutdown must fail");
                assert_eq!(batch_err.code, ErrorCode::EngineShutdown);
            }
        }));
    }
    for handle in shutdown_handles {
        handle.join().expect("post-shutdown worker panicked");
    }
}

fn assert_text_no_sentinel(text: &str, sentinel: &str, marker: &str, context: &str) {
    assert!(!text.contains(sentinel), "{context}: leaked full sentinel");
    assert!(!text.contains(marker), "{context}: leaked sentinel marker");
}

fn assert_error_clean(
    err: &GscDecisionError,
    expected_code: ErrorCode,
    sentinel: &str,
    marker: &str,
    context: &str,
) {
    assert_eq!(
        err.code, expected_code,
        "{context}: unexpected error code: {err}"
    );
    assert_text_no_sentinel(
        &err.to_string(),
        sentinel,
        marker,
        &format!("{context} Display"),
    );
    let envelope = err.to_envelope();
    assert_text_no_sentinel(
        &serde_json::to_string(&envelope).expect("serialize error envelope via serde_json"),
        sentinel,
        marker,
        &format!("{context} serde_json envelope"),
    );
    assert_text_no_sentinel(
        &envelope.to_string(),
        sentinel,
        marker,
        &format!("{context} JSON text"),
    );
}

#[test]
fn privacy_sentinel_absent_from_errors_info_readiness_and_audit() {
    let marker = "SENTINEL_PRIVACY_9f31e7";
    let sentinel = format!("{marker}_{}", "Q7x2_".repeat(24));
    let temp = tempfile::tempdir().expect("privacy tempdir");
    let limits = DecisionLimits::default();
    assert_eq!(limits.max_state_chars, 32_768);
    assert_eq!(limits.max_instructions_chars, 4_096);
    assert_eq!(limits.max_questions, 256);
    assert_eq!(limits.max_options, 255);
    assert_eq!(limits.max_option_chars, 1_024);
    assert_eq!(limits.max_option_chars, DEFAULT_MAX_OPTION_CHARS);
    assert_eq!(limits.max_media_items, 8);
    assert_eq!(limits.max_body_bytes, 2 * 1_048_576);

    let questions = simple_questions();
    let config = base_hash_config(temp.path(), 32);
    let engine = DecisionEngine::new(config.clone()).expect("privacy engine");

    let prefix_chars = sentinel.chars().count();
    let exact_state = format!(
        "{sentinel}{}",
        "x".repeat(limits.max_state_chars - prefix_chars)
    );
    assert_eq!(exact_state.chars().count(), limits.max_state_chars);
    validate_request_limits(&exact_state, &questions, &limits).expect("state at exact char limit");
    let over_state = format!("{exact_state}x");
    let state_over_err = validate_request_limits(&over_state, &questions, &limits)
        .expect_err("state over limit rejected");

    let over_policy = Policy {
        risk_budget: Some(limits.max_risk_budget + 0.25),
        ..Policy::default()
    };
    let policy_over_engine_err = engine
        .decide(
            &over_state,
            &questions,
            &MediaInput::default(),
            Some(&over_policy),
        )
        .expect_err("engine policy over limit");
    let negative_policy = Policy {
        latency_ms: Some(-1.0),
        ..Policy::default()
    };
    let policy_negative_err = engine
        .decide(
            &format!("{sentinel} policy negative"),
            &questions,
            &MediaInput::default(),
            Some(&negative_policy),
        )
        .expect_err("negative latency policy rejected");

    let mut kwargs = Map::new();
    kwargs.insert("max_frames".to_string(), Value::String(sentinel.clone()));
    let media_kwargs_input = MediaInput {
        media_kwargs: Some(kwargs),
        ..MediaInput::default()
    };
    let media_kwargs_err = engine
        .decide(
            &format!("{sentinel} media kwargs"),
            &questions,
            &media_kwargs_input,
            None,
        )
        .expect_err("invalid max_frames type yields MediaInvalid");

    let media_settings = MediaSettings::default().with_root(temp.path());
    let missing_media_err = resolve_media_ref(
        &MediaItem::Text(format!("missing-dir-{sentinel}/absent.png")),
        &media_settings,
    )
    .expect_err("missing file under media root");

    let untrained_dir = tempfile::tempdir().expect("untrained checkpoint dir");
    let untrained_config = DecisionConfig {
        untrained: "refuse".to_string(),
        ..base_hash_config(untrained_dir.path(), 16)
    };
    let untrained_engine = DecisionEngine::new(untrained_config).expect("untrained refuse engine");
    let untrained_err = untrained_engine
        .decide(
            &format!("{sentinel} untrained refusal"),
            &questions,
            &MediaInput::default(),
            None,
        )
        .expect_err("untrained refuse policy rejects untrained heads");
    untrained_engine.shutdown();

    let key_path = temp.path().join("bad-keys.txt");
    fs::write(&key_path, format!("{sentinel}\n")).expect("write malformed key file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600))
            .expect("restrict key file permissions");
    }
    let bad_key_config = DecisionConfig {
        decision_log: Some(
            temp.path()
                .join("bad-key-audit.jsonl")
                .to_string_lossy()
                .into_owned(),
        ),
        decision_log_key_file: Some(key_path.to_string_lossy().into_owned()),
        ..config
    };
    let bad_key_err = match DecisionEngine::new(bad_key_config) {
        Ok(_) => panic!("malformed decision log key file must fail startup"),
        Err(err) => err,
    };

    for (err, code, label) in [
        (
            state_over_err,
            ErrorCode::RequestInvalid,
            "state limit over",
        ),
        (
            policy_over_engine_err,
            ErrorCode::PolicyLimitExceeded,
            "policy risk budget over server limit",
        ),
        (
            policy_negative_err,
            ErrorCode::RequestInvalid,
            "negative policy",
        ),
        (
            media_kwargs_err,
            ErrorCode::MediaInvalid,
            "media kwargs invalid",
        ),
        (
            missing_media_err,
            ErrorCode::MediaInvalid,
            "missing media path",
        ),
        (untrained_err, ErrorCode::UntrainedHeads, "untrained heads"),
        (bad_key_err, ErrorCode::RequestInvalid, "bad audit key file"),
    ] {
        assert_error_clean(&err, code, &sentinel, marker, label);
    }

    assert_text_no_sentinel(
        &serde_json::to_string(&engine.info()).expect("serialize info"),
        &sentinel,
        marker,
        "engine info",
    );
    assert_text_no_sentinel(
        &serde_json::to_string(&engine.readiness()).expect("serialize readiness"),
        &sentinel,
        marker,
        "engine readiness",
    );
    engine.shutdown();

    let audit_path = temp.path().join("audit.jsonl");
    let audit_config = DecisionConfig {
        decision_log: Some(audit_path.to_string_lossy().into_owned()),
        decision_log_state: false,
        ..base_hash_config(temp.path(), 32)
    };
    let audit_engine = DecisionEngine::new(audit_config).expect("audit engine");
    let audit_state = format!("normal audit state carrying {sentinel}");
    audit_engine
        .decide(&audit_state, &questions, &MediaInput::default(), None)
        .expect("normal audited decide succeeds");
    let failed_audit_call = audit_engine
        .decide(
            &audit_state,
            &questions,
            &MediaInput::default(),
            Some(&over_policy),
        )
        .expect_err("failed audited call rejected by policy");
    assert_error_clean(
        &failed_audit_call,
        ErrorCode::PolicyLimitExceeded,
        &sentinel,
        marker,
        "failed call before audit write",
    );
    assert_text_no_sentinel(
        &serde_json::to_string(&audit_engine.info()).expect("serialize audit engine info"),
        &sentinel,
        marker,
        "audit engine info",
    );
    assert_text_no_sentinel(
        &serde_json::to_string(&audit_engine.readiness())
            .expect("serialize audit engine readiness"),
        &sentinel,
        marker,
        "audit engine readiness",
    );
    audit_engine.shutdown();

    let raw_audit = fs::read_to_string(&audit_path).expect("read audit JSONL from disk");
    assert!(
        !raw_audit.trim().is_empty(),
        "audit log must contain the successful record"
    );
    let audit_lines = raw_audit
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count();
    assert_eq!(
        audit_lines, 1,
        "only the successful decide should be audited"
    );
    assert_text_no_sentinel(&raw_audit, &sentinel, marker, "audit file content");
    assert!(
        !raw_audit.contains("\"state\""),
        "state disabled must omit state field"
    );

    let question_count_questions: IndexMap<String, QuestionSpec> = (0..limits.max_questions)
        .map(|i| {
            (
                format!("q{i}"),
                QuestionSpec::Noul {
                    instructions: "valid".to_string(),
                    criteria: None,
                },
            )
        })
        .collect();
    validate_request_limits(&exact_state, &question_count_questions, &limits)
        .expect("exact max_questions accepted");
    let mut too_many_questions = question_count_questions.clone();
    too_many_questions.insert(
        "one_extra_question".to_string(),
        QuestionSpec::Noul {
            instructions: "valid".to_string(),
            criteria: None,
        },
    );
    let q_count_err = validate_request_limits(&over_state, &too_many_questions, &limits)
        .expect_err("max_questions + 1 rejected");
    assert_error_clean(
        &q_count_err,
        ErrorCode::RequestInvalid,
        &sentinel,
        marker,
        "max_questions boundary",
    );

    assert_eq!(
        limits.max_instructions_chars,
        DEFAULT_MAX_INSTRUCTIONS_CHARS
    );
    let max_instructions = format!(
        "{sentinel}{}",
        "i".repeat(limits.max_instructions_chars - prefix_chars)
    );
    validate_question_spec(&QuestionSpec::Noul {
        instructions: max_instructions.clone(),
        criteria: None,
    })
    .expect("instructions at exact limit");
    let over_instructions_err = validate_question_spec(&QuestionSpec::Noul {
        instructions: format!("{max_instructions}x"),
        criteria: None,
    })
    .expect_err("instructions over limit rejected");
    assert_error_clean(
        &over_instructions_err,
        ErrorCode::InvalidQuestion,
        &sentinel,
        marker,
        "instructions char boundary",
    );

    let max_options: Vec<String> = (0..DEFAULT_MAX_OPTIONS)
        .map(|i| format!("opt-{i}"))
        .collect();
    validate_question_spec(&QuestionSpec::Choice {
        instructions: "pick".to_string(),
        options: max_options.clone(),
        criteria: None,
    })
    .expect("exact max options accepted");
    let mut over_options = max_options;
    over_options.push("extra-option".to_string());
    let over_options_err = validate_question_spec(&QuestionSpec::Choice {
        instructions: "pick".to_string(),
        options: over_options,
        criteria: None,
    })
    .expect_err("over max options rejected");
    assert_error_clean(
        &over_options_err,
        ErrorCode::InvalidQuestion,
        &sentinel,
        marker,
        "options count boundary",
    );

    let max_option_text = format!(
        "{sentinel}{}",
        "o".repeat(DEFAULT_MAX_OPTION_CHARS - prefix_chars)
    );
    validate_question_spec(&QuestionSpec::Choice {
        instructions: "pick".to_string(),
        options: vec![max_option_text.clone(), "other".to_string()],
        criteria: None,
    })
    .expect("option text at exact limit");
    let over_option_text_err = validate_question_spec(&QuestionSpec::Choice {
        instructions: "pick".to_string(),
        options: vec![format!("{max_option_text}x"), "other".to_string()],
        criteria: None,
    })
    .expect_err("option text over limit rejected");
    assert_error_clean(
        &over_option_text_err,
        ErrorCode::InvalidQuestion,
        &sentinel,
        marker,
        "option char boundary",
    );

    validate_policy(
        &Policy {
            risk_budget: Some(limits.max_risk_budget),
            max_cost_units: Some(limits.max_cost_units),
            max_cost_usd: Some(limits.max_cost_usd),
            latency_ms: Some(limits.max_latency_ms),
            ..Policy::default()
        },
        &limits,
    )
    .expect("policy values at exact server limits accepted");
    let policy_limit_err = validate_policy(&over_policy, &limits).expect_err("policy over limit");
    assert_error_clean(
        &policy_limit_err,
        ErrorCode::PolicyLimitExceeded,
        &sentinel,
        marker,
        "validate_policy over limit",
    );
}

#[cfg(target_os = "linux")]
fn read_vm_rss_bytes() -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib: u64 = rest
                .split_whitespace()
                .next()
                .expect("VmRSS value present")
                .parse()
                .expect("VmRSS value is integer KiB");
            return kib * 1_024;
        }
    }
    panic!("/proc/self/status did not contain VmRSS");
}

#[cfg(target_os = "linux")]
fn check_rss_growth_bounded(current: u64, baseline: u64, checkpoint: &str) -> Result<(), String> {
    if baseline == 0 {
        return Err(format!("{checkpoint}: VmRSS baseline must be nonzero"));
    }
    let growth = current.saturating_sub(baseline) as f64;
    let allowed = baseline as f64 * 0.05;
    if growth > allowed {
        return Err(format!(
            "{checkpoint}: RSS growth exceeds 5%: baseline={baseline} bytes, current={current} bytes, growth={growth} bytes, allowed={allowed} bytes"
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn run_ten_minute_soak() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let temp = tempfile::tempdir().expect("soak checkpoint tempdir");
    let config = DecisionConfig {
        checkpoint_dir: temp.path().to_string_lossy().into_owned(),
        encoder_backend: EncoderBackendChoice::Hash,
        feature_dim: 64,
        untrained: "allow".to_string(),
        warmup: false,
        cache_size: 256,
        device_cache: None,
        ..DecisionConfig::default()
    };
    let engine = Arc::new(DecisionEngine::new(config).expect("soak engine"));
    let questions = Arc::new(simple_questions());
    let pool = Arc::new(
        (0..512)
            .map(|i| {
                format!("soak pool item {i}: bounded prompt payload for memory drift measurement")
            })
            .collect::<Vec<String>>(),
    );
    assert_eq!(pool.len(), 512);
    assert_eq!(engine.config().cache_size, 256);

    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for worker_id in 0..8usize {
        let engine = Arc::clone(&engine);
        let questions = Arc::clone(&questions);
        let pool = Arc::clone(&pool);
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || -> Result<u64, String> {
            let media = MediaInput::default();
            let mut iterations = 0u64;
            while !stop.load(Ordering::Acquire) {
                let idx = ((iterations as usize).wrapping_mul(31) + worker_id * 17) % pool.len();
                if iterations.is_multiple_of(3) {
                    let response = engine
                        .decide(&pool[idx], &questions, &media, None)
                        .map_err(|err| format!("soak decide failed: {}", err.code))?;
                    if response.decisions.is_empty() {
                        return Err("soak decide returned empty decisions".to_string());
                    }
                } else {
                    let batch = [
                        pool[idx].clone(),
                        pool[(idx + 1) % pool.len()].clone(),
                        pool[(idx + 7) % pool.len()].clone(),
                        pool[(idx + 19) % pool.len()].clone(),
                    ];
                    let responses = engine
                        .decide_many(&batch, &questions, None)
                        .map_err(|err| format!("soak decide_many failed: {}", err.code))?;
                    if responses.len() != batch.len() {
                        return Err("soak decide_many length mismatch".to_string());
                    }
                }
                iterations += 1;
                thread::yield_now();
            }
            Ok(iterations)
        }));
    }

    let total_secs = std::env::var("DECISION_SOAK_SECONDS")
        .ok()
        .and_then(|raw| raw.parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .unwrap_or(600);
    let warmup_secs = 30u64;
    let warmup_duration = Duration::from_secs(warmup_secs);
    let target_duration = Duration::from_secs(total_secs.max(warmup_secs + 31));

    let monitor_result: Result<(), String> = (|| {
        let start = Instant::now();
        let mut baseline_rss: Option<u64> = None;
        let mut next_sample_at = Duration::from_secs(10);
        let mut next_growth_check_at = warmup_duration + Duration::from_secs(60);

        while start.elapsed() < target_duration {
            let elapsed = start.elapsed();
            if baseline_rss.is_none() && elapsed >= warmup_duration {
                baseline_rss = Some(read_vm_rss_bytes());
                next_growth_check_at = elapsed + Duration::from_secs(60);
            }

            if elapsed >= next_sample_at {
                let _ = read_vm_rss_bytes();
                while next_sample_at <= elapsed {
                    next_sample_at += Duration::from_secs(10);
                }
            }

            if elapsed >= next_growth_check_at {
                if let Some(base) = baseline_rss {
                    check_rss_growth_bounded(
                        read_vm_rss_bytes(),
                        base,
                        &format!("periodic check at {:.1}s", elapsed.as_secs_f64()),
                    )?;
                }
                while next_growth_check_at <= elapsed {
                    next_growth_check_at += Duration::from_secs(60);
                }
            }

            thread::sleep(Duration::from_millis(100));
        }

        let baseline = baseline_rss
            .ok_or_else(|| "baseline RSS was not recorded after >=30s warmup".to_string())?;
        if start.elapsed() < warmup_duration {
            return Err("warmup lasted less than 30 seconds".to_string());
        }
        check_rss_growth_bounded(read_vm_rss_bytes(), baseline, "final pre-join check")
    })();

    stop.store(true, Ordering::Release);
    let mut total_requests = 0u64;
    let mut worker_failures: Vec<String> = Vec::new();
    for handle in handles {
        match handle.join() {
            Ok(Ok(count)) => {
                if count == 0 {
                    worker_failures.push("soak worker completed zero requests".to_string());
                }
                total_requests += count;
            }
            Ok(Err(message)) => worker_failures.push(message),
            Err(_) => worker_failures.push("soak worker thread panicked".to_string()),
        }
    }
    engine.shutdown();
    engine.shutdown();

    monitor_result.expect("soak RSS drift monitoring failed");
    assert!(
        worker_failures.is_empty(),
        "soak workers reported failures/panics: {worker_failures:?}"
    );
    assert!(total_requests > 0, "soak must execute non-zero requests");
    assert_eq!(engine.readiness()["ready"], json!(false));
}

#[test]
#[ignore = "10-minute soak benchmark; run explicitly with --ignored"]
fn runtime_soak_ten_minutes_rss_drift_bounded() {
    #[cfg(target_os = "linux")]
    run_ten_minute_soak();

    #[cfg(not(target_os = "linux"))]
    eprintln!(
        "runtime_soak_ten_minutes_rss_drift_bounded skipped: VmRSS measurement requires Linux /proc/self/status"
    );
}
