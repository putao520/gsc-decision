//! Criterion benchmarks for CPU kernel primitives, fused decision heads and the
//! GPT-2 SIMD graph path (REQ-PERF-BENCH-5, REQ-PERF-HEADS-3).

use std::collections::HashMap;
use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, Criterion, SamplingMode, Throughput};
use gsc_decision_core::heads::{ChoiceHead, DecisionHeads, Head, NoulHead, ScoreHead};
use gsc_decision_core::kernels::cpu::CpuKernelBackend;
use gsc_decision_core::kernels::graph::{forward, Arch, ModelConfig, WeightSource};
use gsc_decision_core::kernels::KernelBackend;
use gsc_decision_core::question::QuestionSpec;

fn det_vec(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * scale)
        .collect()
}

struct SyntheticWeights {
    tensors: HashMap<String, Vec<f32>>,
}

impl SyntheticWeights {
    fn gpt2(hidden: usize, layers: usize, inter: usize, vocab: usize, max_pos: usize) -> Self {
        let mut tensors = HashMap::new();
        tensors.insert(
            "transformer.wte.weight".to_string(),
            det_vec(vocab * hidden, 0.01),
        );
        tensors.insert(
            "transformer.wpe.weight".to_string(),
            det_vec(max_pos * hidden, 0.01),
        );
        tensors.insert("transformer.ln_f.weight".to_string(), vec![1.0; hidden]);
        tensors.insert("transformer.ln_f.bias".to_string(), vec![0.0; hidden]);
        for layer in 0..layers {
            let base = format!("transformer.h.{layer}");
            tensors.insert(format!("{base}.ln_1.weight"), vec![1.0; hidden]);
            tensors.insert(format!("{base}.ln_1.bias"), vec![0.0; hidden]);
            tensors.insert(
                format!("{base}.attn.c_attn.weight"),
                det_vec(hidden * 3 * hidden, 0.002),
            );
            tensors.insert(format!("{base}.attn.c_attn.bias"), vec![0.0; hidden * 3]);
            tensors.insert(
                format!("{base}.attn.c_proj.weight"),
                det_vec(hidden * hidden, 0.002),
            );
            tensors.insert(format!("{base}.attn.c_proj.bias"), vec![0.0; hidden]);
            tensors.insert(format!("{base}.ln_2.weight"), vec![1.0; hidden]);
            tensors.insert(format!("{base}.ln_2.bias"), vec![0.0; hidden]);
            tensors.insert(
                format!("{base}.mlp.c_fc.weight"),
                det_vec(inter * hidden, 0.002),
            );
            tensors.insert(format!("{base}.mlp.c_fc.bias"), vec![0.0; inter]);
            tensors.insert(
                format!("{base}.mlp.c_proj.weight"),
                det_vec(hidden * inter, 0.002),
            );
            tensors.insert(format!("{base}.mlp.c_proj.bias"), vec![0.0; hidden]);
        }
        Self { tensors }
    }
}

impl WeightSource for SyntheticWeights {
    fn get(&self, name: &str) -> Option<&[f32]> {
        self.tensors.get(name).map(Vec::as_slice)
    }
}

fn bench_primitive_kernels(c: &mut Criterion) {
    let backend = CpuKernelBackend::new(1);
    let mut group = c.benchmark_group("kernels");
    group.sampling_mode(SamplingMode::Flat);

    let a = det_vec(768 * 768, 0.002);
    let b = det_vec(768 * 768, 0.002);
    group.throughput(Throughput::Elements(768 * 768 * 768));
    group.bench_function("gemm_768x768", |bencher| {
        bencher.iter(|| {
            let out = backend.matmul(black_box(&a), 768, 768, black_box(&b), 768);
            black_box(out.expect("matmul shape valid"))
        })
    });

    let bias = det_vec(768, 0.01);
    group.bench_function("linear_16x768x768", |bencher| {
        let x = det_vec(16 * 768, 0.01);
        bencher.iter(|| {
            let out = backend.linear(
                black_box(&x),
                16,
                768,
                black_box(&a),
                768,
                Some(black_box(&bias)),
            );
            black_box(out.expect("linear shape valid"))
        })
    });

    let table = det_vec(4096 * 768, 0.01);
    group.bench_function("embedding_768", |bencher| {
        bencher.iter(|| {
            black_box(
                backend
                    .embedding(black_box(&table), 768, black_box(1234))
                    .expect("embedding"),
            )
        })
    });

    let ln_w = vec![1.0f32; 768];
    let ln_b = vec![0.0f32; 768];
    group.bench_function("layer_norm_64x768", |bencher| {
        let mut x = det_vec(64 * 768, 0.05);
        bencher.iter(|| {
            backend
                .layer_norm(
                    black_box(&mut x),
                    64,
                    768,
                    black_box(&ln_w),
                    black_box(&ln_b),
                    1e-5,
                )
                .expect("layer_norm shape valid");
            black_box(&x);
        })
    });

    group.bench_function("rms_norm_64x768", |bencher| {
        let mut x = det_vec(64 * 768, 0.05);
        bencher.iter(|| {
            backend
                .rms_norm(black_box(&mut x), 64, 768, black_box(&ln_w), 1e-5)
                .expect("rms_norm shape valid");
            black_box(&x);
        })
    });

    group.bench_function("gelu_tanh_64x768", |bencher| {
        let mut x = det_vec(64 * 768, 0.05);
        bencher.iter(|| {
            backend.gelu_tanh(black_box(&mut x));
            black_box(&x);
        })
    });

    group.bench_function("swiglu_64x2048", |bencher| {
        let mut gate = det_vec(64 * 2048, 0.05);
        let up = det_vec(64 * 2048, 0.05);
        bencher.iter(|| {
            backend
                .swiglu(black_box(&mut gate), black_box(&up))
                .expect("swiglu shapes valid");
            black_box(&gate);
        })
    });

    group.bench_function("softmax_rows_64x3", |bencher| {
        let mut logits = det_vec(64 * 3, 0.2);
        bencher.iter(|| {
            backend.softmax_rows(black_box(&mut logits), 64, 3);
            black_box(&logits);
        })
    });

    group.bench_function("sigmoid_64x768", |bencher| {
        let mut logits = det_vec(64 * 768, 0.2);
        bencher.iter(|| {
            backend.sigmoid_inplace(black_box(&mut logits));
            black_box(&logits);
        })
    });

    let seq = 64usize;
    let heads = 12usize;
    let head_dim = 64usize;
    let q = det_vec(seq * heads * head_dim, 0.05);
    let k = det_vec(seq * heads * head_dim, 0.05);
    let v = det_vec(seq * heads * head_dim, 0.05);
    let scale = (head_dim as f32).powf(-0.5);
    group.bench_function("attention_64x12x64_causal", |bencher| {
        bencher.iter(|| {
            let out = backend.attention(
                black_box(&q),
                black_box(&k),
                black_box(&v),
                seq,
                seq,
                heads,
                heads,
                head_dim,
                true,
                scale,
            );
            black_box(out.expect("attention shape valid"))
        })
    });

    let mask = vec![1.0f32; seq];
    group.bench_function("masked_mean_pool_64x768", |bencher| {
        bencher.iter(|| {
            black_box(backend.masked_mean_pool(black_box(&v), seq, 768, Some(black_box(&mask))))
        })
    });

    let hidden_row = det_vec(768, 0.05);
    group.bench_function("project_features_768_to_64", |bencher| {
        bencher.iter(|| black_box(backend.project_features(black_box(&hidden_row), 768, 64)))
    });

    group.finish();
}

fn bench_decision_heads(c: &mut Criterion) {
    let backend = CpuKernelBackend::new(1);
    let mut group = c.benchmark_group("heads");
    group.sampling_mode(SamplingMode::Flat);
    let dim = 64usize;

    let questions = [
        (
            "urgent".to_string(),
            QuestionSpec::Noul {
                instructions: "Is it urgent?".to_string(),
                criteria: None,
            },
        ),
        (
            "team".to_string(),
            QuestionSpec::Choice {
                instructions: "Pick team".to_string(),
                options: vec![
                    "billing".to_string(),
                    "technical".to_string(),
                    "sales".to_string(),
                ],
                criteria: None,
            },
        ),
        (
            "severity".to_string(),
            QuestionSpec::Score {
                instructions: "Severity".to_string(),
                levels: vec!["low".to_string(), "medium".to_string(), "high".to_string()],
                criteria: None,
            },
        ),
    ]
    .into_iter()
    .collect();

    let mut noul = NoulHead::new(dim);
    noul.weight = det_vec(dim, 0.05);
    noul.bias = 0.1;
    let mut choice = ChoiceHead::new(dim, ["billing", "technical", "sales"]);
    choice.weight = det_vec(3 * dim, 0.05);
    choice.bias = det_vec(3, 0.02);
    let mut score = ScoreHead::new(dim, ["low", "medium", "high"]);
    score.weight = det_vec(3 * dim, 0.05);
    score.bias = det_vec(3, 0.02);
    let mut heads_map = indexmap::IndexMap::new();
    heads_map.insert("urgent".to_string(), Head::Noul(noul));
    heads_map.insert("team".to_string(), Head::Choice(choice));
    heads_map.insert("severity".to_string(), Head::Score(score));
    let decision_heads = DecisionHeads {
        dim,
        choice_head: "linear".to_string(),
        questions,
        heads: heads_map,
    };

    group.bench_function("evaluate_3_types", |bencher| {
        let features: Vec<Vec<f32>> = (0..3)
            .map(|r| det_vec(dim, 0.03 + r as f32 * 0.01))
            .collect();
        bencher.iter(|| {
            let out = decision_heads.evaluate(black_box(&features));
            black_box(out.expect("heads evaluate"))
        })
    });

    let features_batch = det_vec(64 * dim, 0.03);
    let noul_w = det_vec(dim, 0.05);
    group.bench_function("fused_linear_noul_64x64", |bencher| {
        bencher.iter(|| {
            let out = backend.linear(
                black_box(&features_batch),
                64,
                dim,
                black_box(&noul_w),
                1,
                Some(&[0.1]),
            );
            black_box(out.expect("noul fused linear"))
        })
    });

    let choice_w = det_vec(3 * dim, 0.05);
    group.bench_function("fused_linear_choice_64x64", |bencher| {
        let choice_bias = [0.1f32, -0.2, 0.05];
        bencher.iter(|| {
            let out = backend.linear(
                black_box(&features_batch),
                64,
                dim,
                black_box(&choice_w),
                3,
                Some(&choice_bias),
            );
            black_box(out.expect("choice fused linear"))
        })
    });

    let score_w = det_vec(4 * dim, 0.05);
    group.bench_function("fused_linear_score_64x64", |bencher| {
        let score_bias = [0.1f32, 0.0, -0.1, 0.2];
        bencher.iter(|| {
            let out = backend.linear(
                black_box(&features_batch),
                64,
                dim,
                black_box(&score_w),
                4,
                Some(&score_bias),
            );
            black_box(out.expect("score fused linear"))
        })
    });

    let opt_w = det_vec(3 * dim, 0.05);
    group.bench_function("option_scoring_bilinear", |bencher| {
        bencher.iter(|| {
            let out = backend.bilinear(
                black_box(&features_batch[..dim]),
                black_box(&opt_w),
                3,
                dim,
                (dim as f32).powf(-0.5),
            );
            black_box(out.expect("bilinear"))
        })
    });

    group.finish();
}

fn bench_gpt2_graph(c: &mut Criterion) {
    let threads = std::env::var("BENCH_CPU_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);
    let backend = CpuKernelBackend::new(threads);
    let config = ModelConfig {
        arch: Arch::Gpt2,
        hidden_size: 768,
        num_layers: 2,
        num_heads: 12,
        num_kv_heads: 12,
        intermediate_size: 3072,
        vocab_size: 2048,
        layer_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        activation: "gelu".to_string(),
        max_position_embeddings: 256,
        head_dim: None,
        global_rope_theta: 160_000.0,
        local_rope_theta: 10_000.0,
        global_attn_every_n_layers: 3,
        local_attention: 128,
        norm_bias: false,
    };
    let weights = SyntheticWeights::gpt2(
        config.hidden_size,
        config.num_layers,
        config.intermediate_size,
        config.vocab_size,
        config.max_position_embeddings,
    );
    let tokens: Vec<u32> = (0..64u32).map(|t| (t * 13) % 2048).collect();

    let mut group = c.benchmark_group("kernels_gpt2");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(3));
    group.bench_function("gpt2_cpu_simd_2layer_seq64", |bencher| {
        bencher.iter(|| {
            let out = forward(
                black_box(&config),
                &weights,
                black_box(&tokens),
                black_box(&backend),
            );
            black_box(out.expect("synthetic gpt2 forward"))
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_primitive_kernels,
    bench_decision_heads,
    bench_gpt2_graph
);
criterion_main!(benches);
