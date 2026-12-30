use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use gsc_decision_core::config::{
    DeviceBackend, DeviceProbe, DeviceRegistry, DeviceSpec, ProbeCandidate,
};
use gsc_decision_core::encoder::{
    EncoderBackendFactory, EncoderBackendRegistry, EncoderBuildConfig,
};
use gsc_decision_core::error::ErrorCode;
use gsc_decision_core::kernels::{DType, KernelBackend};
use safetensors::tensor::{serialize, Dtype, TensorView};
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::Tokenizer;

use crate::context::MlxContext;
use crate::{
    availability, create_probe, register, register_device_probe, MlxBackendFactory, MlxDeviceProbe,
    MlxEncoderBackend, MlxStateEncoder, MlxWorker,
};

fn is_apple_silicon() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

struct TempModelDir {
    path: PathBuf,
}

impl TempModelDir {
    fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("gsc-mlx-test-{}-{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp model dir");

        let config = serde_json::json!({
            "architectures": ["GPT2LMHeadModel"],
            "model_type": "gpt2",
            "n_embd": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_positions": 32,
            "n_inner": 16,
            "vocab_size": 16,
            "activation_function": "gelu_new",
            "layer_norm_epsilon": 1e-5
        });
        fs::write(
            path.join("config.json"),
            serde_json::to_vec_pretty(&config).expect("serialize config"),
        )
        .expect("write config.json");

        let vocab = [
            ("[UNK]".to_string(), 0u32),
            ("</s>".to_string(), 1u32),
            ("alpha".to_string(), 2u32),
            ("beta".to_string(), 3u32),
        ]
        .into_iter()
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .build()
            .expect("build wordlevel vocab");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        tokenizer
            .save(path.join("tokenizer.json"), false)
            .expect("save tokenizer.json");

        let bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = TensorView::new(Dtype::F32, vec![1, 8], &bytes).expect("tensor view");
        let serialized =
            serialize(vec![("wte.weight", view)], None).expect("serialize safetensors");
        fs::write(path.join("model.safetensors"), serialized).expect("write safetensors");

        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn base_build_config() -> EncoderBuildConfig {
    EncoderBuildConfig {
        model_id: Some("/tmp/gsc-mlx-placeholder-model".to_string()),
        encoder_kind: "causal".to_string(),
        feature_dim: 8,
        max_length: Some(16),
        dtype: "float32".to_string(),
        device: DeviceSpec::Mps,
        encode_batch: 2,
    }
}

#[test]
fn probe_backend_name_and_candidate_shape() {
    let probe = MlxDeviceProbe::new();
    assert_eq!(DeviceProbe::backend(&probe), DeviceBackend::Mlx);
    assert_eq!(DeviceProbe::name(&probe), "mlx");
    let candidates = DeviceProbe::probe(&probe);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].index, 0);
    if !is_apple_silicon() {
        assert_eq!(candidates[0].name, "mps");
        assert!(candidates[0].reason.is_some());
        assert!(!candidates[0].is_available());
    }
}

#[test]
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn non_apple_availability_is_backend_unavailable() {
    let err = availability()
        .map(drop)
        .expect_err("non-Apple must be unavailable");
    assert_eq!(err.code, ErrorCode::BackendUnavailable);
    assert!(err.message.contains("Apple Silicon"));
    assert!(err.message.contains("Metal"));

    let probe = MlxDeviceProbe::new();
    let bench = DeviceProbe::benchmark(&probe, &ProbeCandidate::available(0, "mps"));
    let reason = bench.map(drop).expect_err("non-Apple benchmark must fail");
    assert!(reason.contains("Apple Silicon"));
    let failed_bench = DeviceProbe::benchmark(
        &probe,
        &ProbeCandidate::failed(0, "mps", "MLX requires Apple Silicon macOS (Metal)"),
    );
    assert!(failed_bench.is_err());
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn apple_availability_consistent_with_probe() {
    let probe = MlxDeviceProbe::new();
    let candidates = DeviceProbe::probe(&probe);
    let any_ok = candidates.iter().any(ProbeCandidate::is_available);
    match availability() {
        Ok(n) => {
            assert_eq!(n, 1);
            assert!(any_ok);
        }
        Err(err) => {
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
            assert!(!any_ok);
        }
    }
}

#[test]
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn non_apple_backend_and_context_primitives_fail_closed() {
    for result in [
        MlxEncoderBackend::new(0, DType::F32),
        MlxEncoderBackend::new_default(),
        MlxEncoderBackend::try_new(DType::BF16),
        MlxEncoderBackend::new(0, DType::F16),
    ] {
        let err = result
            .map(drop)
            .expect_err("non-Apple backend construction must fail");
        assert_eq!(err.code, ErrorCode::BackendUnavailable);
    }
    // 非 0 设备索引同样显式拒绝（不回退）。
    assert!(MlxEncoderBackend::new(1, DType::F32).is_err());

    // 即使通过未校验 worker 包装出 trait 对象，非 Apple 重算子仍经 worker 返回 BackendUnavailable。
    let worker = MlxWorker::spawn_allow_unavailable(DType::F32).expect("spawn raw worker");
    assert!(!worker.is_available());
    let backend = MlxEncoderBackend::from_worker_for_test(worker.clone(), DType::F32);
    assert!(!backend.supports_device());
    assert_eq!(backend.name(), "mlx");
    assert!(backend.supports_dtype(DType::F32));
    assert!(backend.supports_dtype(DType::F16));
    assert!(backend.supports_dtype(DType::BF16));

    let mm = backend.matmul(&[1.0, 2.0], 1, 2, &[1.0, 0.0, 0.0, 1.0], 2);
    assert_eq!(
        mm.map(drop).expect_err("non-Apple matmul must fail").code,
        ErrorCode::BackendUnavailable
    );
    let mut normed = vec![1.0f32, 2.0];
    let ln = backend.layer_norm(&mut normed, 1, 2, &[1.0, 1.0], &[0.0, 0.0], 1e-5);
    assert_eq!(
        ln.map(drop)
            .expect_err("non-Apple layer_norm must fail")
            .code,
        ErrorCode::BackendUnavailable
    );

    let err = worker
        .execute(|ctx: &MlxContext| {
            assert!(!ctx.is_available());
            assert!(ctx.unavailable_reason().is_some());
            ctx.require_available()?;
            ctx.matmul(&[1.0], 1, 1, &[1.0], 1)
        })
        .map(drop)
        .expect_err("ctx primitives on non-Apple must return BackendUnavailable");
    assert_eq!(err.code, ErrorCode::BackendUnavailable);

    let emb = worker.execute(|ctx: &MlxContext| ctx.embedding(&[1.0, 2.0], 2, 0));
    assert_eq!(
        emb.map(drop)
            .expect_err("embedding on non-Apple must fail")
            .code,
        ErrorCode::BackendUnavailable
    );
}

#[test]
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn non_apple_state_encoder_new_and_from_dir_fail_closed() {
    let model_dir = TempModelDir::new();
    let err =
        MlxStateEncoder::from_model_dir(model_dir.path(), 8, "causal", Some(16), 2, "float32")
            .map(drop)
            .expect_err("non-Apple from_model_dir must fail");
    assert_eq!(err.code, ErrorCode::BackendUnavailable);

    let model_id = model_dir.path().to_string_lossy().into_owned();
    let err = MlxStateEncoder::new(&model_id, 8, "causal", Some(16), 2, "bfloat16")
        .map(drop)
        .expect_err("non-Apple new with valid local dir must fail");
    assert_eq!(err.code, ErrorCode::BackendUnavailable);

    // 不存在路径在非 Apple 同样先触发后端初始化 fail-closed。
    let err = MlxStateEncoder::new(
        "/nonexistent/gsc-mlx-model",
        8,
        "causal",
        Some(16),
        2,
        "float16",
    )
    .map(drop)
    .expect_err("non-Apple new must fail");
    assert_eq!(err.code, ErrorCode::BackendUnavailable);
}

#[test]
fn state_encoder_argument_validation_precedes_device_init() {
    let dir = TempModelDir::new();
    for result in [
        MlxStateEncoder::from_model_dir(dir.path(), 0, "causal", Some(16), 2, "float32"),
        MlxStateEncoder::from_model_dir(dir.path(), 8, "causal", Some(16), 0, "float32"),
        MlxStateEncoder::from_model_dir(dir.path(), 8, "causal", Some(16), 2, "float64"),
        MlxStateEncoder::new("any-model", 8, "causal", Some(16), 2, "int8"),
    ] {
        let err = result
            .map(drop)
            .expect_err("invalid parameter must be rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }
}

#[test]
fn worker_executes_pure_rust_jobs_on_dedicated_thread_and_survives_panic() {
    let worker = MlxWorker::spawn_allow_unavailable(DType::F32).expect("spawn worker");
    let caller_tid = thread::current().id();
    let worker_tid = worker.thread_id();
    assert_ne!(worker_tid, caller_tid);

    let observed_tid = worker
        .execute(|_ctx| Ok(thread::current().id()))
        .expect("pure rust job succeeds without touching MLX");
    assert_eq!(observed_tid, worker_tid);

    // job panic 转 Internal 且 worker 存活（SM-WORKER-01）。
    let panic_err = worker
        .execute(|_| -> Result<usize, _> { panic!("intentional job panic for isolation test") })
        .map(drop)
        .expect_err("panicking job must return error");
    assert_eq!(panic_err.code, ErrorCode::Internal);
    let after_panic = worker
        .execute(|_| Ok(7 * 6))
        .expect("worker survives job panic");
    assert_eq!(after_panic, 42);

    // 多线程并发提交 job 全部正确返回、互不串扰。
    let mut handles = Vec::new();
    for t in 0..8u32 {
        let shared = worker.clone();
        handles.push(thread::spawn(move || {
            for i in 0..25u32 {
                let expected = t * 100 + i;
                let got = shared
                    .execute(move |_| Ok((expected * 3 + 1) as u64))
                    .expect("concurrent job succeeds");
                assert_eq!(got, (expected * 3 + 1) as u64);
            }
        }));
    }
    for handle in handles {
        handle.join().expect("caller thread join");
    }

    // Drop 关闭队列并干净 join（无死锁、无 panic）。
    let (drop_tx, drop_rx) = std::sync::mpsc::channel();
    let to_drop = worker.clone();
    thread::spawn(move || {
        let start = std::time::Instant::now();
        drop(to_drop);
        let _ = drop_tx.send(start.elapsed());
    })
    .join()
    .expect("drop thread join");
    let elapsed = drop_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker drop completes within timeout");
    assert!(elapsed < Duration::from_secs(5));
}

#[test]
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn non_apple_checked_worker_spawn_returns_backend_unavailable() {
    let err = MlxWorker::spawn(DType::F32)
        .map(drop)
        .expect_err("checked worker must fail on non-Apple");
    assert_eq!(err.code, ErrorCode::BackendUnavailable);
}

#[test]
fn factory_metadata_capabilities_and_validation_contract() {
    let factory = MlxBackendFactory::new();
    assert_eq!(factory.name(), "mlx");
    let caps = factory.capabilities();
    assert_eq!(caps.modalities, vec!["text".to_string()]);
    assert!(caps.devices.contains(&"mps".to_string()));
    for dtype in ["float32", "float16", "bfloat16"] {
        assert!(caps.dtypes.contains(&dtype.to_string()));
    }
    assert!(caps.formats.contains(&"safetensors".to_string()));
    let probe = factory.device_probe().expect("factory exposes probe");
    assert_eq!(probe.backend(), DeviceBackend::Mlx);

    let mut config = base_build_config();
    config.model_id = None;
    let err = factory
        .build(&config)
        .map(drop)
        .expect_err("model_id=None must fail");
    assert_eq!(err.code, ErrorCode::RequestInvalid);

    config.model_id = Some("   ".to_string());
    assert_eq!(
        factory
            .build(&config)
            .map(drop)
            .expect_err("blank model_id must fail")
            .code,
        ErrorCode::RequestInvalid
    );

    let mut config = base_build_config();
    config.device = DeviceSpec::Cpu;
    assert_eq!(
        factory
            .build(&config)
            .map(drop)
            .expect_err("cpu device conflict must fail")
            .code,
        ErrorCode::RequestInvalid
    );
    config.device = DeviceSpec::Cuda(None);
    assert_eq!(
        factory
            .build(&config)
            .map(drop)
            .expect_err("cuda device conflict must fail")
            .code,
        ErrorCode::RequestInvalid
    );
    config.device = DeviceSpec::Hip(None);
    assert_eq!(
        factory
            .build(&config)
            .map(drop)
            .expect_err("hip device conflict must fail")
            .code,
        ErrorCode::RequestInvalid
    );

    match factory.is_available() {
        Ok(()) => assert!(is_apple_silicon()),
        Err(err) => {
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
            assert!(!is_apple_silicon() || availability().is_err());
        }
    }
}

#[test]
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn non_apple_factory_build_with_mps_or_auto_is_backend_unavailable() {
    let factory = MlxBackendFactory;
    for device in [DeviceSpec::Mps, DeviceSpec::Auto] {
        let mut config = base_build_config();
        config.device = device;
        let err = factory
            .build(&config)
            .map(drop)
            .expect_err("non-Apple mps build must fail");
        assert_eq!(err.code, ErrorCode::BackendUnavailable);
    }
}

#[test]
fn registration_helpers_register_factory_and_probe() {
    let mut registry = EncoderBackendRegistry::new();
    register(&mut registry).expect("register mlx factory");
    assert!(registry.get("mlx").is_some());
    assert!(registry.names().contains(&"mlx".to_string()));
    assert!(registry
        .device_registry()
        .probe_for(DeviceBackend::Mlx)
        .is_some());

    if !is_apple_silicon() {
        assert!(!registry.is_available("mlx"));
    }

    let mut devices = DeviceRegistry::new();
    register_device_probe(&mut devices);
    assert!(devices.probe_for(DeviceBackend::Mlx).is_some());
    assert_eq!(
        devices.available_backends().contains(&DeviceBackend::Mlx),
        is_apple_silicon()
    );

    let dyn_probe: Box<dyn DeviceProbe> = create_probe();
    assert_eq!(dyn_probe.backend(), DeviceBackend::Mlx);
    let _ = dyn_probe.probe();
    let _unused: Option<Arc<dyn EncoderBackendFactory>> = registry.get("mlx");
}
