//! TEST-BACKEND-DISPATCH-1 / TEST-PLATFORM-MATRIX-1 / TEST-LIB-EMBED-1：
//! 外部 crate 消费 core 注册表与 cuda/hip/intel/mlx 四个后端 crate 的矩阵验证。

#![allow(clippy::result_large_err)]

use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use gsc_decision_backend_matrix_consumer::{
    expected_backend_names, lock_package_names, nonexistent_model_id,
};
use gsc_decision_core::backend::MediaInput;
use gsc_decision_core::config::{
    DeviceBackend, DeviceSpec, DecisionConfig, EncoderBackendChoice, DTYPES, MODALITIES,
};
use gsc_decision_core::encoder::registry::resolve_backend_name;
use gsc_decision_core::encoder::{
    build_state_encoder, registered_backend_names, EncoderBackendFactory, EncoderBackendRegistry,
    GlobalBackendRegistry,
};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::question::QuestionSpec;
use gsc_decision_core::service::DecisionEngine;
use indexmap::IndexMap;
use serde_json::Value;

type AvailabilityFn = fn() -> Result<usize, GscDecisionError>;

fn ensure_global_registered() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        gsc_decision_encoder_cuda::register_global().expect("register cuda global");
        gsc_decision_encoder_hip::register_global().expect("register hip global");
        gsc_decision_encoder_intel::register_global().expect("register intel global");
        gsc_decision_encoder_mlx::register_global().expect("register mlx global");
    });
}

fn base_config(checkpoint_dir: &Path) -> DecisionConfig {
    DecisionConfig {
        checkpoint_dir: checkpoint_dir.to_string_lossy().into_owned(),
        encoder_backend: EncoderBackendChoice::Auto,
        model_id: None,
        feature_dim: 64,
        warmup: false,
        device_cache: None,
        device: DeviceSpec::Auto,
        dtype: "float32".to_string(),
        backend: "local".to_string(),
        ..DecisionConfig::default()
    }
}

fn questions() -> IndexMap<String, QuestionSpec> {
    let mut map = IndexMap::new();
    map.insert(
        "positive".to_string(),
        QuestionSpec::Noul {
            instructions: "Is the statement positive?".to_string(),
            criteria: Some(["yes".to_string(), "no".to_string()]),
        },
    );
    map.insert(
        "kind".to_string(),
        QuestionSpec::Choice {
            instructions: "Which topic?".to_string(),
            options: vec!["tech".to_string(), "sports".to_string()],
            criteria: None,
        },
    );
    map.insert(
        "urgency".to_string(),
        QuestionSpec::Score {
            instructions: "How urgent?".to_string(),
            levels: vec!["low".to_string(), "medium".to_string(), "high".to_string()],
            criteria: None,
        },
    );
    map
}

fn assert_capabilities_valid(caps: &gsc_decision_core::encoder::EncoderCapabilities) {
    assert!(!caps.modalities.is_empty(), "modalities must not be empty");
    assert!(!caps.devices.is_empty(), "devices must not be empty");
    assert!(!caps.dtypes.is_empty(), "dtypes must not be empty");
    assert!(caps.modalities.iter().all(|m| MODALITIES.contains(&m.as_str())));
    assert!(caps.dtypes.iter().all(|d| DTYPES.contains(&d.as_str())));
}

#[test]
fn registered_backends_expose_consistent_factories_and_probes() {
    ensure_global_registered();
    // 重复调用 register_global 覆盖同名 factory，幂等返回 Ok(())。
    assert!(gsc_decision_encoder_cuda::register_global().is_ok());
    assert!(gsc_decision_encoder_hip::register_global().is_ok());
    assert!(gsc_decision_encoder_intel::register_global().is_ok());
    assert!(gsc_decision_encoder_mlx::register_global().is_ok());

    let expected = expected_backend_names();
    let global_names = registered_backend_names();
    for name in expected {
        assert!(global_names.iter().any(|n| n == name), "missing global {name}");
    }

    let global_snapshot = GlobalBackendRegistry::snapshot();
    for name in expected {
        let factory = global_snapshot.get(name).expect("global factory present");
        assert_eq!(factory.name(), name);
    }

    let mut registry = EncoderBackendRegistry::new();
    gsc_decision_encoder_cuda::register(&mut registry).expect("register cuda local");
    gsc_decision_encoder_hip::register_core(&mut registry).expect("register hip local");
    gsc_decision_encoder_intel::register(&mut registry).expect("register intel local");
    gsc_decision_encoder_mlx::register(&mut registry).expect("register mlx local");

    assert_eq!(
        registry.names(),
        expected.iter().map(|s| s.to_string()).collect::<Vec<_>>()
    );
    for name in expected {
        let factory = registry.get(name).expect("local factory present");
        assert_eq!(factory.name(), name);
        assert_capabilities_valid(&factory.capabilities());
    }

    let devices = registry.device_registry();
    assert!(!devices.is_empty());
    for backend in DeviceBackend::ALL {
        let probe = devices.probe_for(backend).expect("device probe registered");
        assert_eq!(probe.backend(), backend);
        assert!(!probe.name().is_empty());
    }
    assert!(devices.probe_for(DeviceBackend::Cpu).is_some());
    assert!(GlobalBackendRegistry::with_global(|r| r.get("hash").is_some()));
}

#[test]
fn unavailable_gpu_backends_fail_closed_without_fallback() {
    ensure_global_registered();

    let cases: [(EncoderBackendChoice, &str, AvailabilityFn, Arc<dyn EncoderBackendFactory>); 4] = [
        (
            EncoderBackendChoice::Cuda,
            "cuda",
            gsc_decision_encoder_cuda::availability,
            Arc::new(gsc_decision_encoder_cuda::CudaBackendFactory),
        ),
        (
            EncoderBackendChoice::Hip,
            "hip",
            gsc_decision_encoder_hip::availability,
            Arc::new(gsc_decision_encoder_hip::HipBackendFactory),
        ),
        (
            EncoderBackendChoice::Intel,
            "intel",
            gsc_decision_encoder_intel::availability,
            Arc::new(gsc_decision_encoder_intel::IntelBackendFactory),
        ),
        (
            EncoderBackendChoice::Mlx,
            "mlx",
            gsc_decision_encoder_mlx::availability,
            Arc::new(gsc_decision_encoder_mlx::MlxBackendFactory),
        ),
    ];

    for (choice, name, availability_fn, factory) in cases {
        assert_eq!(factory.name(), name);
        match (availability_fn(), factory.is_available()) {
            (Ok(count), Ok(())) => {
                assert!(count >= 1, "{name}: available count must be >= 1");
                eprintln!(
                    "{name} backend is available on this host ({count} device(s)); skip unavailable-host assertion"
                );
            }
            (Err(availability_err), Err(factory_err)) => {
                assert_eq!(
                    availability_err.code,
                    ErrorCode::BackendUnavailable,
                    "{name} availability error code"
                );
                assert_eq!(
                    factory_err.code,
                    ErrorCode::BackendUnavailable,
                    "{name} factory.is_available error code"
                );

                let tmp = tempfile::tempdir().expect("tempdir");
                let mut cfg = base_config(tmp.path());
                cfg.encoder_backend = choice;
                cfg.model_id = Some(nonexistent_model_id(name));
                // 保持 DeviceSpec::Auto，避免显式设备与后端冲突先触发 RequestInvalid。
                cfg.device = DeviceSpec::Auto;
                let err = DecisionEngine::new(cfg)
                    .map(drop)
                    .expect_err("unavailable explicit backend must fail closed, never fall back");
                assert_eq!(
                    err.code,
                    ErrorCode::BackendUnavailable,
                    "{name}: unexpected error message: {}",
                    err.message
                );
            }
            (Ok(_), Err(err)) => panic!(
                "{name}: availability() is Ok but factory.is_available() is Err: {}",
                err.message
            ),
            (Err(err), Ok(())) => panic!(
                "{name}: availability() is Err ({}) but factory.is_available() is Ok",
                err.message
            ),
        }
    }
}

#[test]
fn auto_without_model_uses_hash_and_explicit_cpu_without_model_is_request_invalid() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Auto + 无 model_id -> hash，引擎 info 与 decide 均正常。
    let auto_cfg = base_config(tmp.path());
    assert_eq!(auto_cfg.encoder_backend, EncoderBackendChoice::Auto);
    assert!(auto_cfg.model_id.is_none());
    assert_eq!(
        resolve_backend_name(&auto_cfg).expect("resolve auto without model"),
        "hash"
    );
    let engine = DecisionEngine::new(auto_cfg).expect("auto hash engine builds");
    let info = engine.info();
    assert_eq!(info["config"]["encoder_backend"], Value::String("hash".into()));
    assert_eq!(info["service"]["encoder"], Value::String("HashStateEncoder".into()));
    assert_eq!(info["backend"], Value::String("local".into()));
    let qs = questions();
    let response = engine
        .decide("Product works reliably", &qs, &MediaInput::default(), None)
        .expect("hash decide succeeds");
    assert_eq!(response.decisions.len(), qs.len());
    assert!(response.decisions.contains_key("positive"));

    // Auto + 显式 device=Cpu + 不存在的本地绝对路径 model_id -> 解析 cpu，本地目录校验 RequestInvalid（不联网）。
    let mut auto_cpu_cfg = base_config(tmp.path());
    auto_cpu_cfg.model_id = Some(nonexistent_model_id("auto-cpu"));
    auto_cpu_cfg.device = DeviceSpec::Cpu;
    assert_eq!(
        resolve_backend_name(&auto_cpu_cfg).expect("resolve auto cpu"),
        "cpu"
    );
    let err = DecisionEngine::new(auto_cpu_cfg)
        .map(drop)
        .expect_err("missing local model dir must fail");
    assert_eq!(err.code, ErrorCode::RequestInvalid);

    // 显式 Cpu + model_id=None -> 解析 cpu，构造报 RequestInvalid 并提示 DECISION_MODEL_ID。
    let mut cpu_no_model = base_config(tmp.path());
    cpu_no_model.encoder_backend = EncoderBackendChoice::Cpu;
    assert_eq!(
        resolve_backend_name(&cpu_no_model).expect("resolve explicit cpu"),
        "cpu"
    );
    let build_err = build_state_encoder(&cpu_no_model)
        .map(drop)
        .expect_err("cpu without model_id must fail");
    assert_eq!(build_err.code, ErrorCode::RequestInvalid);
    assert!(build_err.message.contains("DECISION_MODEL_ID"));
    let engine_err = DecisionEngine::new(cpu_no_model)
        .map(drop)
        .expect_err("cpu engine without model_id must fail");
    assert_eq!(engine_err.code, ErrorCode::RequestInvalid);
    assert!(engine_err.message.contains("DECISION_MODEL_ID"));

    // 显式 Cpu + dtype=float16 + model_id 非空 -> CpuBackendFactory 在模型加载前拒绝 float16。
    let mut cpu_fp16 = base_config(tmp.path());
    cpu_fp16.encoder_backend = EncoderBackendChoice::Cpu;
    cpu_fp16.dtype = "float16".to_string();
    cpu_fp16.model_id = Some("dummy".to_string());
    let fp16_build_err = build_state_encoder(&cpu_fp16)
        .map(drop)
        .expect_err("cpu float16 must fail");
    assert_eq!(fp16_build_err.code, ErrorCode::RequestInvalid);
    assert!(fp16_build_err.message.contains("float16"));
    let fp16_engine_err = DecisionEngine::new(cpu_fp16)
        .map(drop)
        .expect_err("cpu float16 engine must fail");
    assert_eq!(fp16_engine_err.code, ErrorCode::RequestInvalid);
    assert!(fp16_engine_err.message.contains("float16"));
}

#[test]
fn no_wgpu_dependency_in_workspace_lock() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir.join("../../Cargo.lock");
    let lock_text = fs::read_to_string(&lock_path).expect("read workspace Cargo.lock");
    let names = lock_package_names(&lock_text);

    assert!(
        names.iter().any(|name| name == "gsc-decision-core"),
        "workspace Cargo.lock must contain gsc-decision-core"
    );
    let wgpu_packages: Vec<&String> = names
        .iter()
        .filter(|name| name.as_str() == "wgpu" || name.starts_with("wgpu-"))
        .collect();
    assert!(
        wgpu_packages.is_empty(),
        "wgpu packages must not appear in Cargo.lock: {wgpu_packages:?}"
    );
}
