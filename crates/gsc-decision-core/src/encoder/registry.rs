//! 编码器后端注册表与按 `DecisionConfig` 的动态分派（REQ-ENC-BACKENDS-4、
//! REQ-GPU-DEVICE-1、ALGO-BACKEND-DISPATCH）。
//!
//! 内置 `hash` 与 `cpu`（自研 SIMD 内核 Transformer）两个后端；GPU/Metal 后端 crate
//! 通过 [`register_global_backend`]（或 [`GlobalBackendRegistry::register`]）注册自身
//! factory 与设备 probe。显式指定后端不可用或未注册一律启动错误（fail-closed），
//! 绝不回退到其它后端。

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use parking_lot::RwLock;

use super::{HashStateEncoder, StateEncoder, TransformerStateEncoder};
use crate::config::EncoderBackendChoice;
use crate::config::{
    select_device, CpuDeviceProbe, DecisionConfig, DeviceBackend, DeviceProbe, DeviceRegistry,
    DeviceSpec, DTYPES,
};
use crate::error::{ErrorCode, GscDecisionError};
use crate::kernels::{CpuKernelBackend, KernelBackend};

/// 构造状态编码器的显式参数（由 `DecisionConfig` 派生，供外部后端 factory 使用）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderBuildConfig {
    pub model_id: Option<String>,
    pub encoder_kind: String,
    pub feature_dim: usize,
    pub max_length: Option<usize>,
    pub dtype: String,
    pub device: DeviceSpec,
    pub encode_batch: usize,
}

impl EncoderBuildConfig {
    pub fn from_decision_config(config: &DecisionConfig) -> Self {
        Self {
            model_id: config.model_id.clone(),
            encoder_kind: config.encoder_kind.clone(),
            feature_dim: config.feature_dim,
            max_length: config.max_length,
            dtype: config.dtype.clone(),
            device: config.device.clone(),
            encode_batch: config.encode_batch,
        }
    }
}

/// 后端能力自描述（`REQ-ENC-BACKENDS-4-AC06`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderCapabilities {
    pub modalities: Vec<String>,
    pub devices: Vec<String>,
    pub dtypes: Vec<String>,
    pub formats: Vec<String>,
}

/// 编码器后端工厂；外部后端 crate 实现该 trait 并注册到全局或自有注册表。
pub trait EncoderBackendFactory: Send + Sync {
    /// 后端名（`"hash" | "cpu" | "cuda" | "hip" | "intel" | "mlx"`）。
    fn name(&self) -> &'static str;
    /// 运行期可用性探测；不可用时返回 `Err(BackendUnavailable)` 并附原因。
    fn is_available(&self) -> Result<(), GscDecisionError>;
    fn capabilities(&self) -> EncoderCapabilities;
    fn device_probe(&self) -> Option<Box<dyn DeviceProbe>>;
    /// 构造编码器；显式失败必须 `Err`（不回退其它后端）。
    fn build(&self, config: &EncoderBuildConfig)
        -> Result<Arc<dyn StateEncoder>, GscDecisionError>;
}

/// 注册项（后端名 + factory 句柄）。
pub struct EncoderBackendEntry {
    pub name: String,
    pub factory: Arc<dyn EncoderBackendFactory>,
}

/// 编码器后端注册表；持有 factory 映射与同步维护的 `DeviceRegistry`。
pub struct EncoderBackendRegistry {
    factories: BTreeMap<String, Arc<dyn EncoderBackendFactory>>,
    device_registry: DeviceRegistry,
}

impl Clone for EncoderBackendRegistry {
    fn clone(&self) -> Self {
        let mut cloned = Self {
            factories: self.factories.clone(),
            device_registry: DeviceRegistry::new(),
        };
        cloned.rebuild_device_registry();
        cloned
    }
}

impl Default for EncoderBackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderBackendRegistry {
    /// 内置注册 `hash` 与 `cpu`；`DeviceRegistry` 含 CPU probe（及各 factory 自带 probe）。
    pub fn new() -> Self {
        let mut registry = Self {
            factories: BTreeMap::new(),
            device_registry: DeviceRegistry::new(),
        };
        let hash: Arc<dyn EncoderBackendFactory> = Arc::new(HashBackendFactory);
        let cpu: Arc<dyn EncoderBackendFactory> = Arc::new(CpuBackendFactory);
        registry.factories.insert(hash.name().to_string(), hash);
        registry.factories.insert(cpu.name().to_string(), cpu);
        registry.rebuild_device_registry();
        registry
    }

    pub fn with_defaults() -> Self {
        Self::new()
    }

    /// 注册或覆盖同名 factory（允许外部 crate 替换内置实现），并同步 `DeviceRegistry`。
    pub fn register(
        &mut self,
        factory: Arc<dyn EncoderBackendFactory>,
    ) -> Result<(), GscDecisionError> {
        let name = factory.name();
        if name.trim().is_empty() {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "encoder backend factory name must not be empty",
            ));
        }
        self.factories.insert(name.to_string(), factory);
        self.rebuild_device_registry();
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn EncoderBackendFactory>> {
        self.factories.get(name).cloned()
    }

    pub fn entry(&self, name: &str) -> Option<EncoderBackendEntry> {
        self.factories.get(name).map(|factory| EncoderBackendEntry {
            name: name.to_string(),
            factory: Arc::clone(factory),
        })
    }

    /// 排序后的已注册名称列表。
    pub fn names(&self) -> Vec<String> {
        self.factories.keys().cloned().collect()
    }

    pub fn is_available(&self, name: &str) -> bool {
        self.factories
            .get(name)
            .map(|factory| factory.is_available().is_ok())
            .unwrap_or(false)
    }

    pub fn device_registry(&self) -> &DeviceRegistry {
        &self.device_registry
    }

    /// 按名称构造编码器；未知名称报 `RequestInvalid`，已知 factory 的错误原样透传。
    pub fn build(
        &self,
        name: &str,
        config: &EncoderBuildConfig,
    ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
        let Some(factory) = self.factories.get(name) else {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "unknown encoder backend {name:?}; registered backends: {}",
                    self.names().join(", ")
                ),
            ));
        };
        factory.build(config)
    }

    /// 从当前 factories 重建 probe 表：按 `DeviceBackend` 去重，保证 CPU probe 存在。
    fn rebuild_device_registry(&mut self) {
        let mut next = DeviceRegistry::new();
        let mut seen = HashSet::new();
        for factory in self.factories.values() {
            if let Some(probe) = factory.device_probe() {
                let backend = probe.backend();
                if seen.insert(backend) {
                    next.register(probe);
                }
            }
        }
        if seen.insert(DeviceBackend::Cpu) {
            next.register(Box::new(CpuDeviceProbe));
        }
        self.device_registry = next;
    }
}

fn global_cell() -> &'static RwLock<EncoderBackendRegistry> {
    static GLOBAL: OnceLock<RwLock<EncoderBackendRegistry>> = OnceLock::new();
    GLOBAL.get_or_init(|| RwLock::new(EncoderBackendRegistry::new()))
}

/// 全局注册表命名空间（供 `encoder-cuda`/`hip`/`intel`/`mlx` 等外部 crate 注册自身）。
pub struct GlobalBackendRegistry;

impl GlobalBackendRegistry {
    pub fn global() -> &'static RwLock<EncoderBackendRegistry> {
        global_cell()
    }

    pub fn register(factory: Arc<dyn EncoderBackendFactory>) -> Result<(), GscDecisionError> {
        global_cell().write().register(factory)
    }

    pub fn with_global<R>(f: impl FnOnce(&EncoderBackendRegistry) -> R) -> R {
        let guard = global_cell().read();
        f(&guard)
    }

    /// 复制 factory 映射快照，避免在模型加载期间持有全局锁。
    pub fn snapshot() -> EncoderBackendRegistry {
        global_cell().read().clone()
    }
}

pub fn register_global_backend(
    factory: Arc<dyn EncoderBackendFactory>,
) -> Result<(), GscDecisionError> {
    GlobalBackendRegistry::register(factory)
}

pub fn registered_backend_names() -> Vec<String> {
    GlobalBackendRegistry::snapshot().names()
}

/// 解析 `DecisionConfig` 实际生效的后端名（`hash`/`cpu`/`cuda`/`hip`/`intel`/`mlx`），不构造编码器。
pub fn resolve_backend_name(config: &DecisionConfig) -> Result<String, GscDecisionError> {
    match config.encoder_backend {
        EncoderBackendChoice::Hash => Ok("hash".to_string()),
        EncoderBackendChoice::Cpu => Ok("cpu".to_string()),
        EncoderBackendChoice::Cuda => Ok("cuda".to_string()),
        EncoderBackendChoice::Hip => Ok("hip".to_string()),
        EncoderBackendChoice::Intel => Ok("intel".to_string()),
        EncoderBackendChoice::Mlx => Ok("mlx".to_string()),
        EncoderBackendChoice::Auto => {
            let registry = GlobalBackendRegistry::snapshot();
            auto_backend_name(&registry, config)
        }
    }
}

/// 按 `DecisionConfig` 构造状态编码器（走全局注册表；未注册/不可用报错，不回退）。
pub fn build_state_encoder(
    config: &DecisionConfig,
) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
    let registry = GlobalBackendRegistry::snapshot();
    let build_cfg = EncoderBuildConfig::from_decision_config(config);
    match config.encoder_backend {
        EncoderBackendChoice::Hash => registry.build("hash", &build_cfg),
        EncoderBackendChoice::Cpu => {
            require_registered(&registry, "cpu", config.encoder_backend.as_str())?;
            registry.build("cpu", &build_cfg)
        }
        EncoderBackendChoice::Cuda
        | EncoderBackendChoice::Hip
        | EncoderBackendChoice::Intel
        | EncoderBackendChoice::Mlx => {
            let name = config.encoder_backend.as_str();
            require_registered(&registry, name, name)?;
            require_model_id(config, name)?;
            registry.build(name, &build_cfg)
        }
        EncoderBackendChoice::Auto => {
            let name = auto_backend_name(&registry, config)?;
            if name == "hash" {
                return registry.build("hash", &build_cfg);
            }
            require_registered(&registry, &name, "auto")?;
            if name != "cpu" {
                require_model_id(config, &name)?;
            }
            registry.build(&name, &build_cfg)
        }
    }
}

fn validate_dtype(dtype: &str) -> Result<(), GscDecisionError> {
    if !DTYPES.contains(&dtype) {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!(
                "DECISION_DTYPE must be one of ['bfloat16', 'float16', 'float32'], got '{dtype}'"
            ),
        ));
    }
    Ok(())
}

fn model_id_or_error<'a>(
    model_id: Option<&'a str>,
    backend_name: &str,
) -> Result<&'a str, GscDecisionError> {
    match model_id {
        Some(value) if !value.trim().is_empty() => Ok(value),
        _ => Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!(
                "DECISION_ENCODER_BACKEND={backend_name} requires DECISION_MODEL_ID (HF model directory or cached model id); for offline hashing set DECISION_ENCODER_BACKEND=hash"
            ),
        )),
    }
}

fn require_model_id(config: &DecisionConfig, backend_name: &str) -> Result<(), GscDecisionError> {
    model_id_or_error(config.model_id.as_deref(), backend_name).map(|_| ())
}

fn require_registered(
    registry: &EncoderBackendRegistry,
    name: &str,
    requested_label: &str,
) -> Result<(), GscDecisionError> {
    if registry.get(name).is_some() {
        return Ok(());
    }
    let hint = if requested_label == name {
        format!(
            "DECISION_ENCODER_BACKEND={name} is not registered (link and register the gsc-decision-encoder-{name} crate, or choose 'auto')"
        )
    } else {
        format!(
            "DECISION_ENCODER_BACKEND={requested_label} resolved to backend '{name}' which is not registered (link and register the gsc-decision-encoder-{name} crate, or choose 'auto')"
        )
    };
    Err(GscDecisionError::new(
        ErrorCode::BackendUnavailable,
        format!(
            "{hint}; available backends: {}",
            registry.names().join(", ")
        ),
    ))
}

fn explicit_device_backend_name(device: &DeviceSpec) -> Option<&'static str> {
    match device {
        DeviceSpec::Auto => None,
        DeviceSpec::Cpu => Some("cpu"),
        DeviceSpec::Cuda(_) => Some("cuda"),
        DeviceSpec::Hip(_) => Some("hip"),
        DeviceSpec::Mps => Some("mlx"),
        DeviceSpec::Intel(_) => Some("intel"),
    }
}

fn auto_backend_name(
    registry: &EncoderBackendRegistry,
    config: &DecisionConfig,
) -> Result<String, GscDecisionError> {
    validate_dtype(&config.dtype)?;
    if model_id_or_error(config.model_id.as_deref(), "auto").is_err() {
        return Ok("hash".to_string());
    }
    if let Some(name) = explicit_device_backend_name(&config.device) {
        require_registered(registry, name, config.encoder_backend.as_str())?;
        return Ok(name.to_string());
    }

    let mut device_registry = DeviceRegistry::new();
    let mut seen = HashSet::new();
    for factory in registry.factories.values() {
        if let Some(probe) = factory.device_probe() {
            if seen.insert(probe.backend()) {
                device_registry.register(probe);
            }
        }
    }
    if seen.insert(DeviceBackend::Cpu) {
        device_registry.register(Box::new(CpuDeviceProbe));
    }

    let dtypes = [config.dtype.clone()];
    let cache_path: Option<PathBuf> = config
        .device_cache
        .as_ref()
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let fingerprint = format!(
        "gsc-enc:{}:{}:{:?}",
        registry.names().join(","),
        config.dtype,
        config.device_rank
    );
    let resolved = select_device(
        &config.device,
        config.device_rank,
        &device_registry,
        &dtypes,
        cache_path.as_deref(),
        &fingerprint,
    )?;
    Ok(resolved.selected.backend.as_str().to_string())
}

struct HashBackendFactory;

impl EncoderBackendFactory for HashBackendFactory {
    fn name(&self) -> &'static str {
        "hash"
    }

    fn is_available(&self) -> Result<(), GscDecisionError> {
        Ok(())
    }

    fn capabilities(&self) -> EncoderCapabilities {
        EncoderCapabilities {
            modalities: vec!["text".to_string()],
            devices: vec!["cpu".to_string()],
            dtypes: vec!["float32".to_string()],
            formats: Vec::new(),
        }
    }

    fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
        None
    }

    fn build(
        &self,
        _config: &EncoderBuildConfig,
    ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
        Ok(Arc::new(HashStateEncoder::new(
            HashStateEncoder::DEFAULT_DIM,
        )))
    }
}

struct CpuBackendFactory;

impl EncoderBackendFactory for CpuBackendFactory {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn is_available(&self) -> Result<(), GscDecisionError> {
        let backend = CpuKernelBackend::new(0);
        if backend.supports_device() {
            Ok(())
        } else {
            Err(GscDecisionError::new(
                ErrorCode::BackendUnavailable,
                "CPU SIMD kernel backend is unavailable on this host",
            ))
        }
    }

    fn capabilities(&self) -> EncoderCapabilities {
        EncoderCapabilities {
            modalities: vec!["text".to_string()],
            devices: vec!["cpu".to_string()],
            dtypes: vec!["float32".to_string(), "bfloat16".to_string()],
            formats: vec!["safetensors".to_string()],
        }
    }

    fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
        Some(Box::new(CpuDeviceProbe))
    }

    fn build(
        &self,
        config: &EncoderBuildConfig,
    ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
        self.is_available()?;
        validate_dtype(&config.dtype)?;
        if config.dtype == "float16" {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "DECISION_DTYPE=float16 is not supported on CPU; use float32 or bfloat16",
            ));
        }
        if let Some(requested) = explicit_device_backend_name(&config.device) {
            if requested != "cpu" {
                return Err(GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    format!(
                        "DECISION_ENCODER_BACKEND=cpu conflicts with DECISION_DEVICE={}; use DECISION_DEVICE=cpu or auto",
                        config.device.as_spec_string()
                    ),
                ));
            }
        }
        let model_id = model_id_or_error(config.model_id.as_deref(), "cpu")?;
        let threads = cpu_encode_threads()?;
        let encoder = TransformerStateEncoder::new(
            model_id,
            config.feature_dim,
            &config.encoder_kind,
            config.max_length,
            config.encode_batch,
            &config.dtype,
            threads,
        )?;
        Ok(Arc::new(encoder))
    }
}

fn cpu_encode_threads() -> Result<usize, GscDecisionError> {
    match std::env::var("DECISION_ENCODE_THREADS") {
        Ok(raw) => {
            let trimmed = raw.trim();
            match trimmed.parse::<usize>() {
                Ok(value) if value >= 1 => Ok(value),
                _ => Err(GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    format!(
                        "DECISION_ENCODE_THREADS must be a positive integer, got {:?}",
                        raw
                    ),
                )),
            }
        }
        Err(std::env::VarError::NotPresent) => {
            let parallelism = std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1);
            Ok(parallelism.clamp(1, 4))
        }
        Err(std::env::VarError::NotUnicode(_)) => Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_ENCODE_THREADS must be valid UTF-8",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StubFactory {
        label: &'static str,
        builds: AtomicUsize,
    }

    impl EncoderBackendFactory for StubFactory {
        fn name(&self) -> &'static str {
            self.label
        }

        fn is_available(&self) -> Result<(), GscDecisionError> {
            Ok(())
        }

        fn capabilities(&self) -> EncoderCapabilities {
            EncoderCapabilities {
                modalities: vec!["text".to_string()],
                devices: vec!["cuda".to_string()],
                dtypes: vec!["float16".to_string()],
                formats: vec!["safetensors".to_string()],
            }
        }

        fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
            None
        }

        fn build(
            &self,
            _config: &EncoderBuildConfig,
        ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
            self.builds.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(HashStateEncoder::new(64)))
        }
    }

    #[test]
    fn default_registry_has_hash_cpu_and_cpu_probe() {
        let registry = EncoderBackendRegistry::new();
        assert_eq!(
            registry.names(),
            vec!["cpu".to_string(), "hash".to_string()]
        );
        assert!(registry.is_available("hash"));
        assert!(registry.is_available("cpu"));
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Cpu)
            .is_some());
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Cuda)
            .is_none());
        assert!(registry.get("hash").unwrap().device_probe().is_none());
        assert_eq!(
            EncoderBackendRegistry::with_defaults().names(),
            registry.names()
        );
    }

    #[test]
    fn register_overwrites_and_keeps_probe_for_backend() {
        struct HipLikeProbe;
        impl DeviceProbe for HipLikeProbe {
            fn backend(&self) -> DeviceBackend {
                DeviceBackend::Cuda
            }
            fn name(&self) -> &'static str {
                "stub-cuda"
            }
            fn probe(&self) -> Vec<crate::config::ProbeCandidate> {
                vec![crate::config::ProbeCandidate::failed(0, "cuda:0", "stub")]
            }
            fn benchmark(&self, _cand: &crate::config::ProbeCandidate) -> Result<f64, String> {
                Err("stub".to_string())
            }
        }
        struct CudaFactory {
            probe: bool,
        }
        impl EncoderBackendFactory for CudaFactory {
            fn name(&self) -> &'static str {
                "cuda"
            }
            fn is_available(&self) -> Result<(), GscDecisionError> {
                Ok(())
            }
            fn capabilities(&self) -> EncoderCapabilities {
                EncoderCapabilities {
                    modalities: vec!["text".to_string()],
                    devices: vec!["cuda".to_string()],
                    dtypes: vec!["float16".to_string()],
                    formats: vec!["safetensors".to_string()],
                }
            }
            fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
                if self.probe {
                    Some(Box::new(HipLikeProbe))
                } else {
                    None
                }
            }
            fn build(
                &self,
                config: &EncoderBuildConfig,
            ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
                HashBackendFactory.build(config)
            }
        }

        let mut registry = EncoderBackendRegistry::new();
        registry
            .register(Arc::new(CudaFactory { probe: true }))
            .expect("register cuda with probe");
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Cuda)
            .is_some());
        assert_eq!(registry.names(), vec!["cpu", "cuda", "hash"]);

        // 同名覆盖且不带 probe 时，旧 probe 同步移除。
        registry
            .register(Arc::new(CudaFactory { probe: false }))
            .expect("overwrite cuda");
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Cuda)
            .is_none());
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Cpu)
            .is_some());
    }

    #[test]
    fn registry_build_unknown_name_and_error_passthrough() {
        let mut registry = EncoderBackendRegistry::new();
        let unknown = registry
            .build(
                "nope",
                &EncoderBuildConfig::from_decision_config(&DecisionConfig::default()),
            )
            .map(drop)
            .unwrap_err();
        assert_eq!(unknown.code, ErrorCode::RequestInvalid);
        assert!(unknown.message.contains("cpu"));

        let stub = Arc::new(StubFactory {
            label: "hip",
            builds: AtomicUsize::new(0),
        });
        registry.register(stub.clone()).expect("register stub");
        let cfg = EncoderBuildConfig::from_decision_config(&DecisionConfig::default());
        registry.build("hip", &cfg).expect("stub build");
        assert_eq!(stub.builds.load(Ordering::SeqCst), 1);
        assert_eq!(registry.get("hip").unwrap().name(), "hip");
    }

    #[test]
    fn explicit_unregistered_gpu_backend_is_backend_unavailable() {
        for choice in [
            EncoderBackendChoice::Cuda,
            EncoderBackendChoice::Hip,
            EncoderBackendChoice::Intel,
            EncoderBackendChoice::Mlx,
        ] {
            let config = DecisionConfig {
                encoder_backend: choice,
                model_id: Some("local-model".to_string()),
                device_cache: None,
                ..DecisionConfig::default()
            };
            let err = build_state_encoder(&config)
                .map(drop)
                .expect_err("unregistered backend must fail");
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
            assert!(err.message.contains(choice.as_str()));
        }
    }

    #[test]
    fn auto_without_model_id_and_explicit_hash_use_hash_encoder() {
        let mut config = DecisionConfig {
            encoder_backend: EncoderBackendChoice::Auto,
            model_id: None,
            ..DecisionConfig::default()
        };
        let encoder = build_state_encoder(&config).expect("auto hash");
        assert_eq!(encoder.name(), "HashStateEncoder");
        assert_eq!(resolve_backend_name(&config).unwrap(), "hash");

        config.encoder_backend = EncoderBackendChoice::Hash;
        config.device = DeviceSpec::Cpu;
        let encoder = build_state_encoder(&config).expect("explicit hash");
        assert_eq!(encoder.name(), "HashStateEncoder");
    }

    #[test]
    fn explicit_cpu_without_model_or_with_fp16_is_request_invalid() {
        let mut config = DecisionConfig {
            encoder_backend: EncoderBackendChoice::Cpu,
            model_id: None,
            device_cache: None,
            ..DecisionConfig::default()
        };
        let err = build_state_encoder(&config)
            .map(drop)
            .expect_err("cpu requires model_id");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("DECISION_MODEL_ID"));

        config.model_id = Some("/nonexistent/model".to_string());
        config.device = DeviceSpec::Cpu;
        config.dtype = "float16".to_string();
        let err = build_state_encoder(&config)
            .map(drop)
            .expect_err("cpu float16 rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("float16"));

        config.dtype = "float32".to_string();
        config.device = DeviceSpec::Cuda(None);
        let err = build_state_encoder(&config)
            .map(drop)
            .expect_err("cpu conflicts with cuda device");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn global_registry_register_and_names_visible() {
        let name = "global-stub-test-backend";
        struct GlobalStub;
        impl EncoderBackendFactory for GlobalStub {
            fn name(&self) -> &'static str {
                "global-stub-test-backend"
            }
            fn is_available(&self) -> Result<(), GscDecisionError> {
                Ok(())
            }
            fn capabilities(&self) -> EncoderCapabilities {
                EncoderCapabilities {
                    modalities: vec!["text".to_string()],
                    devices: vec![],
                    dtypes: vec![],
                    formats: vec![],
                }
            }
            fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
                None
            }
            fn build(
                &self,
                config: &EncoderBuildConfig,
            ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
                HashBackendFactory.build(config)
            }
        }
        register_global_backend(Arc::new(GlobalStub)).expect("register global");
        assert!(registered_backend_names().contains(&name.to_string()));
        GlobalBackendRegistry::with_global(|registry| {
            assert!(registry.get(name).is_some());
        });
        assert!(GlobalBackendRegistry::snapshot().get(name).is_some());
    }
}
