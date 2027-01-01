//! CUDA 编码器后端工厂与注册入口（`CudaBackendFactory`，REQ-ENC-BACKENDS-4-AC01/AC03、
//! REQ-GPU-DEVICE-1-AC02）。
//!
//! `is_available()` 与 `availability()` 一致：仅在驱动可加载且至少存在一块 sm_50+
//! 设备时返回可用；`build()` 对非 CUDA 显式设备或缺失 `model_id` 返回
//! `ErrorCode::RequestInvalid`，对显式 CUDA 不可用返回 `ErrorCode::BackendUnavailable`，
//! 不静默回退其它设备或后端。

use std::sync::Arc;

pub use crate::probe::availability;
use gsc_decision_core::config::{DeviceProbe, DeviceSpec};
use gsc_decision_core::encoder::{
    EncoderBackendFactory, EncoderBackendRegistry, EncoderBuildConfig, EncoderCapabilities,
    StateEncoder,
};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};

use crate::encoder::CudaStateEncoder;
use crate::probe::{cuda_unavailable_reason, CudaDeviceProbe};

/// CUDA 编码器后端名称（`DECISION_ENCODER_BACKEND=cuda`）。
pub const CUDA_BACKEND_NAME: &str = "cuda";

/// CUDA 编码器后端工厂（无状态，可多实例注册）。
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaBackendFactory;

impl CudaBackendFactory {
    /// 构造工厂实例。
    pub const fn new() -> Self {
        Self
    }

    fn resolve_device_index(device: &DeviceSpec) -> Result<usize, GscDecisionError> {
        match device {
            DeviceSpec::Cuda(Some(index)) => Ok(*index),
            DeviceSpec::Cuda(None) => Ok(0),
            DeviceSpec::Auto => {
                if let Some(candidate) = CudaDeviceProbe
                    .probe()
                    .into_iter()
                    .find(|candidate| candidate.is_available())
                {
                    Ok(candidate.index)
                } else {
                    let reason = cuda_unavailable_reason()
                        .unwrap_or_else(|| "no sm_50+ CUDA devices available".to_string());
                    Err(GscDecisionError::new(
                        ErrorCode::BackendUnavailable,
                        format!(
                            "CUDA backend is unavailable for auto device selection: {reason}; \
                             requires NVIDIA driver, libcuda, NVRTC and an sm_50+ GPU"
                        ),
                    ))
                }
            }
            other => Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "cuda encoder backend requires device 'cuda[:N]' or 'auto', got '{}'",
                    other.as_spec_string()
                ),
            )),
        }
    }
}

impl EncoderBackendFactory for CudaBackendFactory {
    fn name(&self) -> &'static str {
        CUDA_BACKEND_NAME
    }

    fn is_available(&self) -> Result<(), GscDecisionError> {
        availability().map(|_| ())
    }

    fn capabilities(&self) -> EncoderCapabilities {
        EncoderCapabilities {
            modalities: vec!["text".to_string()],
            devices: vec!["cuda".to_string()],
            dtypes: vec![
                "float32".to_string(),
                "float16".to_string(),
                "bfloat16".to_string(),
            ],
            formats: vec!["safetensors".to_string()],
        }
    }

    fn device_probe(&self) -> Option<Box<dyn DeviceProbe>> {
        Some(Box::new(CudaDeviceProbe))
    }

    fn build(
        &self,
        config: &EncoderBuildConfig,
    ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
        let model_id = config.model_id.as_deref().ok_or_else(|| {
            GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "cuda encoder backend requires DECISION_MODEL_ID (model_id is None)",
            )
        })?;
        if model_id.trim().is_empty() {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "cuda encoder backend requires a non-empty model_id",
            ));
        }
        let device_index = Self::resolve_device_index(&config.device)?;
        let encoder = CudaStateEncoder::new(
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

/// 将 CUDA 后端注册到指定的 [`EncoderBackendRegistry`]（同时同步其 `DeviceRegistry`）。
pub fn register(registry: &mut EncoderBackendRegistry) -> Result<(), GscDecisionError> {
    registry.register(Arc::new(CudaBackendFactory))
}

/// 将 CUDA 后端注册到 core 全局后端注册表（供 `build_state_encoder` 使用）。
pub fn register_global() -> Result<(), GscDecisionError> {
    gsc_decision_core::encoder::register_global_backend(Arc::new(CudaBackendFactory))
}

/// 将 CUDA 设备 probe 注册到 core [`gsc_decision_core::config::DeviceRegistry`]。
pub fn register_device_probe(registry: &mut gsc_decision_core::config::DeviceRegistry) {
    registry.register(Box::new(CudaDeviceProbe));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::cuda_backend_available;
    use gsc_decision_core::config::DeviceBackend;

    fn build_config(model_id: Option<&str>, device: DeviceSpec) -> EncoderBuildConfig {
        EncoderBuildConfig {
            model_id: model_id.map(str::to_string),
            encoder_kind: "causal".to_string(),
            feature_dim: 64,
            max_length: Some(128),
            dtype: "float32".to_string(),
            device,
            encode_batch: 8,
        }
    }

    #[test]
    fn factory_name_capabilities_and_probe_match_contract() {
        let factory = CudaBackendFactory;
        assert_eq!(factory.name(), "cuda");
        let caps = factory.capabilities();
        assert_eq!(caps.modalities, vec!["text".to_string()]);
        assert_eq!(caps.devices, vec!["cuda".to_string()]);
        assert_eq!(
            caps.dtypes,
            vec![
                "float32".to_string(),
                "float16".to_string(),
                "bfloat16".to_string()
            ]
        );
        assert_eq!(caps.formats, vec!["safetensors".to_string()]);
        let probe = factory.device_probe().expect("cuda probe must exist");
        assert_eq!(probe.backend(), DeviceBackend::Cuda);
        assert_eq!(probe.name(), "cuda");
    }

    #[test]
    fn factory_availability_matches_probe_consistently() {
        let factory = CudaBackendFactory;
        assert_eq!(factory.is_available().is_ok(), cuda_backend_available());
        assert_eq!(availability().is_ok(), cuda_backend_available());
        if let Ok(count) = availability() {
            assert!(count >= 1);
        } else if let Err(err) = availability() {
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
        }
    }

    #[test]
    fn build_rejects_missing_or_empty_model_id() {
        let factory = CudaBackendFactory;
        let Err(err) = factory.build(&build_config(None, DeviceSpec::Cuda(None))) else {
            panic!("model_id=None must be RequestInvalid");
        };
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let Err(err) = factory.build(&build_config(Some("  "), DeviceSpec::Cuda(None))) else {
            panic!("empty model_id must be RequestInvalid");
        };
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn build_rejects_non_cuda_device_specs() {
        let factory = CudaBackendFactory;
        for device in [
            DeviceSpec::Cpu,
            DeviceSpec::Hip(None),
            DeviceSpec::Hip(Some(0)),
            DeviceSpec::Mps,
            DeviceSpec::Intel(None),
            DeviceSpec::Intel(Some(1)),
        ] {
            let Err(err) = factory.build(&build_config(Some("some/model"), device.clone())) else {
                panic!("non-cuda explicit device must be RequestInvalid: {device}");
            };
            assert_eq!(err.code, ErrorCode::RequestInvalid, "device {device}");
        }
    }

    #[test]
    fn build_out_of_range_cuda_index_is_backend_unavailable_not_fallback() {
        let factory = CudaBackendFactory;
        let Err(err) = factory.build(&build_config(
            Some("some/model"),
            DeviceSpec::Cuda(Some(9999)),
        )) else {
            panic!("cuda:9999 must fail");
        };
        assert_eq!(err.code, ErrorCode::BackendUnavailable, "{err}");
    }

    #[test]
    fn register_into_registry_and_device_registry() {
        let mut registry = EncoderBackendRegistry::new();
        register(&mut registry).expect("register cuda factory");
        assert!(registry.get("cuda").is_some());
        assert!(registry.names().iter().any(|name| name == "cuda"));
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Cuda)
            .is_some());

        let mut device_registry = gsc_decision_core::config::DeviceRegistry::new();
        register_device_probe(&mut device_registry);
        assert!(device_registry.probe_for(DeviceBackend::Cuda).is_some());
    }
}
