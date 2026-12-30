//! core 编码器后端注册表适配（`EncoderBackendFactory`、probe 注册与全局注册）。

use std::sync::Arc;

use gsc_decision_core::config::{DeviceRegistry, DeviceSpec};
use gsc_decision_core::encoder::{
    register_global_backend, EncoderBackendFactory, EncoderBackendRegistry, EncoderBuildConfig,
    EncoderCapabilities, StateEncoder,
};
use gsc_decision_core::error::GscDecisionError;

use crate::encoder::MlxStateEncoder;
use crate::probe::{availability, create_probe};
use crate::util::request_invalid;

/// core 中注册的 MLX 后端名（`DECISION_ENCODER_BACKEND=mlx`）。
pub const MLX_BACKEND_NAME: &str = "mlx";

/// 无状态 MLX 后端工厂（`EncoderBackendFactory: Send + Sync`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct MlxBackendFactory;

impl MlxBackendFactory {
    /// 构造工厂。
    pub const fn new() -> Self {
        Self
    }
}

impl EncoderBackendFactory for MlxBackendFactory {
    fn name(&self) -> &'static str {
        MLX_BACKEND_NAME
    }

    fn is_available(&self) -> Result<(), GscDecisionError> {
        availability().map(|_| ())
    }

    fn capabilities(&self) -> EncoderCapabilities {
        EncoderCapabilities {
            modalities: vec!["text".to_string()],
            devices: vec!["mps".to_string()],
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
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                request_invalid("DECISION_ENCODER_BACKEND=mlx requires DECISION_MODEL_ID")
            })?;
        if !matches!(config.device, DeviceSpec::Mps | DeviceSpec::Auto) {
            return Err(request_invalid(format!(
                "DECISION_ENCODER_BACKEND=mlx conflicts with DECISION_DEVICE={}; \
                 expected mps or auto",
                config.device
            )));
        }
        let encoder = MlxStateEncoder::new(
            model_id,
            config.feature_dim,
            &config.encoder_kind,
            config.max_length,
            config.encode_batch,
            &config.dtype,
        )?;
        Ok(Arc::new(encoder))
    }
}

/// 注册 MLX 后端到指定 core 注册表（`register` 内部同步登记 factory 自带 probe 到 `DeviceRegistry`）。
pub fn register(registry: &mut EncoderBackendRegistry) -> Result<(), GscDecisionError> {
    registry.register(Arc::new(MlxBackendFactory))
}

/// 注册 MLX 后端到 core 全局编码器后端注册表。
pub fn register_global() -> Result<(), GscDecisionError> {
    register_global_backend(Arc::new(MlxBackendFactory))
}

/// 把 MLX probe 单独注册到调用方的 [`DeviceRegistry`]。
pub fn register_device_probe(registry: &mut DeviceRegistry) {
    registry.register(create_probe());
}
