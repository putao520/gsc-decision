//! Criterion benchmarks for hash encode, prompt/signature and end-to-end
//! `DecisionEngine` latency/concurrency (REQ-PERF-BENCH-5, REQ-PERF-HEADS-3).

use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use criterion::{black_box, criterion_group, criterion_main, Criterion, SamplingMode, Throughput};
use gsc_decision_core::backend::MediaInput;
use gsc_decision_core::config::{DecisionConfig, EncoderBackendChoice};
use gsc_decision_core::encoder::{HashStateEncoder, StateEncoder};
use gsc_decision_core::question::{
    build_prompt, questions_signature, template_signature, QuestionSpec,
};
use gsc_decision_core::service::DecisionEngine;

fn three_questions() -> indexmap::IndexMap<String, QuestionSpec> {
    [
        (
            "urgent".to_string(),
            QuestionSpec::Noul {
                instructions: "Is this urgent?".to_string(),
                criteria: Some(["Needs immediate action".to_string(), "Can wait".to_string()]),
            },
        ),
        (
            "team".to_string(),
            QuestionSpec::Choice {
                instructions: "Which team should handle it?".to_string(),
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
                instructions: "How severe is it?".to_string(),
                levels: vec!["low".to_string(), "medium".to_string(), "high".to_string()],
                criteria: None,
            },
        ),
    ]
    .into_iter()
    .collect()
}

fn make_engine(checkpoint_dir: &std::path::Path) -> DecisionEngine {
    let config = DecisionConfig::default()
        .with_checkpoint_dir(checkpoint_dir.to_string_lossy().into_owned())
        .with_encoder_backend(EncoderBackendChoice::Hash)
        .with_feature_dim(64)
        .with_untrained("allow")
        .with_warmup(false);
    DecisionEngine::new(config).expect("hash DecisionEngine constructs offline")
}

fn bench_hash_encode(c: &mut Criterion) {
    let encoder = HashStateEncoder::new(64);
    let corpus: Vec<String> = (0..64)
        .map(|i| {
            format!(
                "ticket {i}: payment failed on invoice {i} while production service returned timeout {}",
                i * 7
            )
        })
        .collect();

    for batch in [1usize, 16, 64] {
        let mut group = c.benchmark_group("hash_encode");
        group.sampling_mode(SamplingMode::Flat);
        group.throughput(Throughput::Elements(batch as u64));
        let name = format!("batch_{batch}");
        let states = &corpus[..batch];
        group.bench_function(name, |bencher| {
            bencher.iter(|| black_box(encoder.encode(black_box(states)).expect("hash encode")))
        });
        group.finish();
    }

    // Multi-thread hash encode stress (Hash itself is inline per SPEC; here 8 callers
    // encode batches of 16 concurrently and we record wall time per 8-batch round).
    let threads = 8usize;
    let mut group = c.benchmark_group("hash_encode");
    group.sampling_mode(SamplingMode::Flat);
    group.bench_function("threads_8", |bencher| {
        bencher.iter_custom(|iters| {
            let start_barrier = Arc::new(Barrier::new(threads + 1));
            let end_barrier = Arc::new(Barrier::new(threads + 1));
            thread::scope(|scope| {
                for _ in 0..threads {
                    let sb = Arc::clone(&start_barrier);
                    let eb = Arc::clone(&end_barrier);
                    let enc = &encoder;
                    let data = &corpus[..16];
                    scope.spawn(move || {
                        sb.wait();
                        for _ in 0..iters {
                            black_box(enc.encode(black_box(data)).expect("hash encode threaded"));
                        }
                        eb.wait();
                    });
                }
                start_barrier.wait();
                let start = Instant::now();
                end_barrier.wait();
                start.elapsed()
            })
        });
    });
    group.finish();
}

fn bench_prompt_and_signature(c: &mut Criterion) {
    let questions = three_questions();
    let state = "Customer reports duplicate billing charge on invoice #4821 after retry.";
    let mut group = c.benchmark_group("prompt");
    group.sampling_mode(SamplingMode::Flat);
    group.bench_function("build_3q", |bencher| {
        bencher.iter(|| {
            let out: Vec<String> = questions
                .values()
                .map(|spec| build_prompt(black_box(state), black_box(spec)))
                .collect();
            black_box(out);
        })
    });
    group.bench_function("signature_3q", |bencher| {
        bencher.iter(|| {
            let sig = questions_signature(black_box(&questions));
            let template = template_signature(black_box(&questions));
            black_box((sig, template))
        })
    });
    group.finish();
}

fn bench_engine(c: &mut Criterion) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let engine = make_engine(tmp.path());
    let questions = three_questions();
    let state = "Customer reports duplicate billing charge on invoice #4821 and requests a refund.";

    let mut group = c.benchmark_group("engine");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(50);
    group.throughput(Throughput::Elements(1));

    group.bench_function("decide_hash_3q", |bencher| {
        bencher.iter(|| {
            let out = engine.decide(
                black_box(state),
                black_box(&questions),
                &MediaInput::default(),
                None,
            );
            black_box(out.expect("engine decide"))
        })
    });

    group.bench_function("readiness", |bencher| {
        bencher.iter(|| black_box(engine.readiness()))
    });

    group.bench_function("info", |bencher| bencher.iter(|| black_box(engine.info())));

    for n in [16usize, 64] {
        let states: Vec<String> = (0..n).map(|i| format!("{state} case {i}")).collect();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(format!("decide_many_{n}"), |bencher| {
            bencher.iter(|| {
                let out = engine.decide_many(black_box(&states), black_box(&questions), None);
                black_box(out.expect("engine decide_many"))
            })
        });
    }

    group.throughput(Throughput::Elements(1));
    for threads in [8usize, 64] {
        let name = format!("decide_concurrent_{threads}");
        group.bench_function(name, |bencher| {
            bencher.iter_custom(|iters| {
                let start_barrier = Arc::new(Barrier::new(threads + 1));
                let end_barrier = Arc::new(Barrier::new(threads + 1));
                thread::scope(|scope| {
                    for _ in 0..threads {
                        let sb = Arc::clone(&start_barrier);
                        let eb = Arc::clone(&end_barrier);
                        let eng = &engine;
                        let q = &questions;
                        scope.spawn(move || {
                            sb.wait();
                            for _ in 0..iters {
                                let out = eng.decide(
                                    black_box(state),
                                    black_box(q),
                                    &MediaInput::default(),
                                    None,
                                );
                                black_box(out.expect("concurrent decide"));
                            }
                            eb.wait();
                        });
                    }
                    start_barrier.wait();
                    let t0 = Instant::now();
                    end_barrier.wait();
                    t0.elapsed().div_f64(threads as f64)
                })
            });
        });
    }

    group.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default().measurement_time(Duration::from_secs(3));
    targets = bench_hash_encode, bench_prompt_and_signature, bench_engine
);
criterion_main!(benches);
