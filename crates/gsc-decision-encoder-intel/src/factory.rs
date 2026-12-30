//! `IntelBackendFactory` 与 core 编码器/设备注册表入口（REQ-ENC-BACKENDS-4-AC01/AC09）。

use std::sync::Arc;

use gsc_decision_core::config::{DeviceProbe, DeviceRegistry, DeviceSpec};
use gsc_decision_core::encoder::{
    EncoderBackendFactory, EncoderBackendRegistry, EncoderBuildConfig, EncoderCapabilities,
    StateEncoder,
};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};

use crate::encoder::IntelStateEncoder;
use crate::probe::{availability, create_probe, IntelDeviceProbe};
use crate::INTEL_BACKEND_NAME;

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

/// core `EncoderBackendFactory` 的 Intel Level Zero 实现（无状态）。
#[derive(Clone, Copy, Debug, Default)]
pub struct IntelBackendFactory;

impl IntelBackendFactory {
    /// 构造无状态工厂。
    pub const fn new() -> Self {
        Self
    }

    fn resolve_device_index(device: &DeviceSpec) -> Result<usize, GscDecisionError> {
        match device {
            DeviceSpec::Intel(Some(index)) => Ok(*index),
            DeviceSpec::Intel(None) => Ok(0),
            DeviceSpec::Auto => {
                if let Some(candidate) = IntelDeviceProbe
                    .probe()
                    .into_iter()
                    .find(|candidate| candidate.is_available())
                {
                    Ok(candidate.index)
                } else {
                    Err(GscDecisionError::new(
                        ErrorCode::BackendUnavailable,
                        "Intel backend is unavailable for auto device selection: no usable Intel Level Zero GPU (auto probing skips this candidate and never silently falls back inside intel backend)",
                    ))
                }
            }
            other => Err(request_invalid(format!(
                "intel encoder backend requires device 'intel[:N]' or 'auto', got '{}'",
                other.as_spec_string()
            ))),
        }
    }
}

impl EncoderBackendFactory for IntelBackendFactory {
    fn name(&self) -> &'static str {
        INTEL_BACKEND_NAME
    }

    fn is_available(&self) -> Result<(), GscDecisionError> {
        availability().map(|_| ())
    }

    fn capabilities(&self) -> EncoderCapabilities {
        EncoderCapabilities {
            modalities: vec!["text".to_string()],
            devices: vec![INTEL_BACKEND_NAME.to_string()],
            dtypes: vec![
                "float32".to_string(),
                "float16".to_string(),
                "bfloat16".to_string(),
            ],
            formats: vec!["safetensors".to_string()],
        }
    }

    fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
        Some(create_probe())
    }

    fn build(
        &self,
        config: &EncoderBuildConfig,
    ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
        let model_id = config
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                request_invalid("intel encoder backend requires a non-empty model_id")
            })?;
        let device_index = Self::resolve_device_index(&config.device)?;
        // `IntelStateEncoder::new` 内部先校验 dtype/kind/feature_dim，再初始化 Level Zero 设备
        //（无 Intel 设备立即 BackendUnavailable），最后解析模型目录。
        let encoder = IntelStateEncoder::new(
            model_id,
            config.feature_dim,
            &config.encoder_kind,
            config.max_length,
            config.encode_batch,
            &config.dtype,
            device_index,
        )?;
        Ok(Arc::new(encoder))
    }
}

/// 将 Intel 后端注册到指定的 [`EncoderBackendRegistry`]（同步更新其 `DeviceRegistry`）。
pub fn register(registry: &mut EncoderBackendRegistry) -> Result<(), GscDecisionError> {
    registry.register(Arc::new(IntelBackendFactory))
}

/// 将 Intel 后端注册到 core 全局后端注册表（供 `build_state_encoder` 使用）。
pub fn register_global() -> Result<(), GscDecisionError> {
    gsc_decision_core::encoder::register_global_backend(Arc::new(IntelBackendFactory))
}

/// 将 Intel 设备 probe 注册到 core [`DeviceRegistry`]。
pub fn register_device_probe(registry: &mut DeviceRegistry) {
    registry.register(create_probe());
}

#[cfg(test)]
mod tests {
    use super::*;
    use gsc_decision_core::config::DeviceBackend;

    fn base_config() -> EncoderBuildConfig {
        EncoderBuildConfig {
            model_id: Some("/nonexistent-intel-model".to_string()),
            encoder_kind: "encoder".to_string(),
            feature_dim: 64,
            max_length: Some(128),
            dtype: "float32".to_string(),
            device: DeviceSpec::Intel(None),
            encode_batch: 8,
        }
    }

    #[test]
    fn name_capabilities_and_probe_match_contract() {
        let factory = IntelBackendFactory;
        assert_eq!(factory.name(), "intel");
        let caps = factory.capabilities();
        assert_eq!(caps.modalities, vec!["text".to_string()]);
        assert_eq!(caps.devices, vec!["intel".to_string()]);
        assert_eq!(
            caps.dtypes,
            vec![
                "float32".to_string(),
                "float16".to_string(),
                "bfloat16".to_string()
            ]
        );
        assert_eq!(caps.formats, vec!["safetensors".to_string()]);
        let probe = factory.device_probe().expect("intel probe");
        assert_eq!(probe.backend(), DeviceBackend::Intel);
        assert_eq!(probe.name(), "intel");
    }

    #[test]
    fn missing_model_id_is_request_invalid() {
        let factory = IntelBackendFactory;
        for model_id in [None, Some(""), Some("   ")] {
            let mut cfg = base_config();
            cfg.model_id = model_id.map(str::to_string);
            let err = factory
                .build(&cfg)
                .err()
                .expect("model_id missing must fail");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
    }

    #[test]
    fn non_intel_explicit_device_is_request_invalid() {
        let factory = IntelBackendFactory;
        for device in [
            DeviceSpec::Cpu,
            DeviceSpec::Cuda(None),
            DeviceSpec::Cuda(Some(0)),
            DeviceSpec::Hip(None),
            DeviceSpec::Mps,
        ] {
            let mut cfg = base_config();
            cfg.device = device;
            let err = factory
                .build(&cfg)
                .err()
                .expect("non-intel device rejected");
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
    }

    #[test]
    fn valid_intel_device_on_non_intel_machine_is_backend_unavailable() {
        let factory = IntelBackendFactory;
        for device in [
            DeviceSpec::Intel(None),
            DeviceSpec::Intel(Some(0)),
            DeviceSpec::Auto,
        ] {
            let mut cfg = base_config();
            cfg.device = device;
            match factory.build(&cfg) {
                Err(err) if availability().is_err() => {
                    assert_eq!(err.code, ErrorCode::BackendUnavailable, "{}", err.message);
                }
                Err(err) => {
                    // 有 Intel GPU 的机器上：设备初始化成功，随后不存在的模型目录返回模型错误。
                    assert_ne!(err.code, ErrorCode::Internal);
                }
                Ok(_) => panic!("nonexistent model dir must never build an encoder"),
            }
        }
    }

    #[test]
    fn registry_registration_and_probe_registration_work() {
        let mut registry = EncoderBackendRegistry::new();
        register(&mut registry).expect("register intel factory");
        let factory = registry.get("intel").expect("intel factory registered");
        assert_eq!(factory.name(), "intel");
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Intel)
            .is_some());

        let mut device_registry = DeviceRegistry::new();
        assert!(device_registry.probe_for(DeviceBackend::Intel).is_none());
        register_device_probe(&mut device_registry);
        assert!(device_registry.probe_for(DeviceBackend::Intel).is_some());
    }
}
