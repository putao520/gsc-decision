#![allow(
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision
)]
//! `gsc-decision-encoder-intel`：Intel GPU 编码器后端（oxicuda-levelzero 0.5 SPIR-V 生成器 +
//! `libloading` Level Zero runtime + SPIR-V/XMX 能力探测；
//! REQ-ENC-BACKENDS-4-AC09、REQ-KERNEL-STACK-5-AC08）。
//!
//! - [`IntelLevelZeroBackend`]：实现 `KernelBackend`，GEMM/norm/attention/激活/softmax/pool 等
//!   算术在 Level Zero GPU 上通过 SPIR-V 内核执行；USM 分配/拷贝/launch/free 经 `Mutex` 串行化。
//! - [`IntelStateEncoder`]：实现 `StateEncoder`，读取 HF `config.json`/`tokenizer.json`/
//!   `*.safetensors`，按批 tokenize 后经 `encode_tokens_with_backend` 前向，输出恒为 CPU f32。
//! - [`IntelDeviceProbe`] / [`availability`]：枚举 PCI vendor `0x8086` 的 Level Zero GPU 并做
//!   确定性 GEMM 微基准；无 Intel 驱动/无 Intel 卡 fail-closed 返回 `BackendUnavailable`，
//!   不 panic、不回退 CPU。

pub mod backend;
pub mod encoder;
pub mod factory;
mod l0;
pub mod probe;
mod spv_attention;

pub use backend::{IntelBackendConfig, IntelLevelZeroBackend};
pub use encoder::IntelStateEncoder;
pub use factory::{register, register_device_probe, register_global, IntelBackendFactory};
pub use probe::{availability, create_probe, IntelDeviceProbe};

/// 后端名称（`DECISION_ENCODER_BACKEND=intel`）。
pub const INTEL_BACKEND_NAME: &str = "intel";

#[cfg(test)]
mod tests {
    use super::*;
    use gsc_decision_core::config::DeviceProbe;
    use gsc_decision_core::kernels::KernelBackend;

    #[test]
    fn public_symbols_and_constants_exposed() {
        assert_eq!(INTEL_BACKEND_NAME, "intel");
        let _probe: Box<dyn gsc_decision_core::config::DeviceProbe> = create_probe();
        let _probe_fn: fn() -> Result<usize, gsc_decision_core::error::GscDecisionError> =
            availability;
    }

    #[test]
    fn probe_and_backend_names_consistent_with_availability() {
        let probe = IntelDeviceProbe;
        assert_eq!(
            probe.probe().iter().any(|c| c.is_available()),
            availability().is_ok()
        );
        if let Ok(b) = IntelLevelZeroBackend::new(0) {
            let dyn_backend: &dyn KernelBackend = &b;
            assert_eq!(dyn_backend.name(), "intel");
        }
    }
}
