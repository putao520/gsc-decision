//! core 统一编码器后端注册表适配：把 HIP 后端接入 `gsc_decision_core::encoder`，
//! 供 `DecisionEngine` 在 `DECISION_ENCODER_BACKEND=hip` 时经 core 注册表构造
//! （REQ-ENC-BACKENDS-4-AC01、REQ-GPU-DEVICE-1-AC02）。

use std::sync::Arc;

use gsc_decision_core::config::DeviceSpec;
use gsc_decision_core::encoder::{
    resolve_model_dir, EncoderBackendFactory, EncoderBuildConfig, EncoderCapabilities, StateEncoder,
};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};

use crate::{
    availability, create_probe, HipBackendConfig, HipEncoderBackend, HipStateEncoder,
    HIP_BACKEND_NAME,
};

/// core `EncoderBackendFactory` 的 HIP 实现（无状态）。
#[derive(Clone, Copy, Debug, Default)]
pub struct HipBackendFactory;

impl HipBackendFactory {
    fn resolve_device_index(device: &DeviceSpec) -> Result<usize, GscDecisionError> {
        match device {
            DeviceSpec::Hip(Some(index)) => Ok(*index),
            DeviceSpec::Hip(None) => Ok(0),
            DeviceSpec::Auto => {
                let probe = create_probe();
                let index = probe
                    .probe()
                    .into_iter()
                    .find(|candidate| candidate.is_available())
                    .map(|candidate| candidate.index)
                    .unwrap_or(0);
                Ok(index)
            }
            other => Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "DECISION_ENCODER_BACKEND=hip conflicts with DECISION_DEVICE={other}; \
                     expected hip[:N] or auto"
                ),
            )),
        }
    }
}

impl EncoderBackendFactory for HipBackendFactory {
    fn name(&self) -> &'static str {
        HIP_BACKEND_NAME
    }

    fn is_available(&self) -> Result<(), GscDecisionError> {
        let count = availability()?;
        if count > 0 {
            Ok(())
        } else {
            Err(GscDecisionError::new(
                ErrorCode::BackendUnavailable,
                "HIP backend is unavailable: no AMD HIP devices found",
            ))
        }
    }

    fn capabilities(&self) -> EncoderCapabilities {
        EncoderCapabilities {
            modalities: vec!["text".to_string()],
            devices: vec![HIP_BACKEND_NAME.to_string()],
            dtypes: vec![
                "float32".to_string(),
                "float16".to_string(),
                "bfloat16".to_string(),
            ],
            formats: vec!["safetensors".to_string()],
        }
    }

    fn device_probe(&self) -> Option<Box<dyn gsc_decision_core::config::DeviceProbe>> {
        Some(create_probe())
    }

    fn build(
        &self,
        config: &EncoderBuildConfig,
    ) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
        let model_id = config
            .model_id
            .as_deref()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| {
                GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    "DECISION_ENCODER_BACKEND=hip requires DECISION_MODEL_ID",
                )
            })?;
        if !matches!(config.dtype.as_str(), "float32" | "float16" | "bfloat16") {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "unsupported dtype {:?} for hip backend; expected float32, float16 or bfloat16",
                    config.dtype
                ),
            ));
        }
        let device_index = Self::resolve_device_index(&config.device)?;
        let backend_config = HipBackendConfig {
            device_index,
            use_hipblaslt: false,
        };
        // HipBackendConfig 无 dtype 字段；HipEncoderBackend::supports_dtype 接受
        // F32/F16/BF16，权重加载统一提升为 f32 并以 f32 在设备上累加。
        // 提前初始化 HIP 上下文与内核模块，使驱动/hiprtc 不可用显式报
        // BackendUnavailable（优先于模型目录 IO 错误），不回退 CPU。
        HipEncoderBackend::new(backend_config.clone())?;
        let dir = resolve_model_dir(model_id)?;
        let encoder = HipStateEncoder::from_model_dir(
            &dir,
            config.feature_dim,
            &config.encoder_kind,
            config.max_length,
            backend_config,
        )?;
        Ok(Arc::new(encoder))
    }
}

/// 注册 HIP 后端到给定的 core 编码器后端注册表（probe 由 core `register` 内部登记）。
pub fn register_core(
    registry: &mut gsc_decision_core::encoder::EncoderBackendRegistry,
) -> Result<(), GscDecisionError> {
    registry.register(Arc::new(HipBackendFactory))
}

/// 注册 HIP 后端到 core 全局编码器后端注册表。
pub fn register_global() -> Result<(), GscDecisionError> {
    gsc_decision_core::encoder::register_global_backend(Arc::new(HipBackendFactory))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config() -> EncoderBuildConfig {
        EncoderBuildConfig {
            model_id: Some("/nonexistent/model".to_string()),
            encoder_kind: "causal".to_string(),
            feature_dim: 64,
            max_length: Some(128),
            dtype: "float32".to_string(),
            device: DeviceSpec::Hip(None),
            encode_batch: 8,
        }
    }

    #[test]
    fn hip_backend_factory_name_and_capabilities_match_contract() {
        let factory = HipBackendFactory;
        assert_eq!(factory.name(), "hip");
        let caps = factory.capabilities();
        assert_eq!(caps.modalities, vec!["text".to_string()]);
        assert_eq!(caps.devices, vec!["hip".to_string()]);
        assert_eq!(
            caps.dtypes,
            vec![
                "float32".to_string(),
                "float16".to_string(),
                "bfloat16".to_string()
            ]
        );
        assert_eq!(caps.formats, vec!["safetensors".to_string()]);
        let probe = factory.device_probe().expect("hip factory provides probe");
        assert_eq!(probe.name(), "hip");
    }

    #[test]
    fn hip_backend_factory_build_without_model_id_is_request_invalid() {
        let factory = HipBackendFactory;
        let mut config = base_config();
        config.model_id = None;
        let error = factory
            .build(&config)
            .map(drop)
            .expect_err("missing model_id must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("DECISION_MODEL_ID"));
    }

    #[test]
    fn hip_backend_factory_build_with_cpu_device_is_request_invalid() {
        let factory = HipBackendFactory;
        let mut config = base_config();
        config.device = DeviceSpec::Cpu;
        let error = factory
            .build(&config)
            .map(drop)
            .expect_err("cpu device must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn hip_backend_factory_is_available_consistent_with_availability() {
        let factory = HipBackendFactory;
        match availability() {
            Ok(count) => {
                assert!(count >= 1);
                factory
                    .is_available()
                    .expect("availability Ok implies factory Ok");
            }
            Err(error) => {
                assert_eq!(error.code, ErrorCode::BackendUnavailable);
                let factory_error = factory
                    .is_available()
                    .expect_err("availability Err implies factory Err");
                assert_eq!(factory_error.code, ErrorCode::BackendUnavailable);
            }
        }
    }
}
