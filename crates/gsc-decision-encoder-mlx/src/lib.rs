#![allow(
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision
)]
//! `gsc-decision-encoder-mlx`：Apple Silicon MLX 编码器后端（mlx-rs 0.34；
//! REQ-ENC-BACKENDS-4-AC04、REQ-KERNEL-STACK-5、REQ-GPU-DEVICE-1）。
//!
//! Apple Silicon（macOS aarch64）经 MLX Metal/统一内存执行，所有 `Array`/`MlxContext`
//! 由专用独占 worker 线程持有与驱动；其他平台不链接 MLX，显式请求 mlx 一律返回
//! `ErrorCode::BackendUnavailable`（不回退 CPU）。

pub mod backend;
pub mod context;
pub mod encoder;
pub mod factory;
pub mod probe;
pub mod util;
pub mod worker;

pub use backend::MlxEncoderBackend;
pub use encoder::MlxStateEncoder;
pub use factory::{
    register, register_device_probe, register_global, MlxBackendFactory, MLX_BACKEND_NAME,
};
pub use probe::{availability, create_probe, MlxDeviceProbe};
pub use worker::MlxWorker;

/// 非 Apple 平台的固定提示（不链接 MLX 时使用）。
pub(crate) const fn platform_unsupported_message() -> &'static str {
    "MLX requires Apple Silicon macOS with Metal (macOS aarch64); this platform build does not link MLX and never falls back to CPU"
}

#[cfg(test)]
mod tests;
