#![allow(
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision
)]
//! `gsc-decision-encoder-cuda`：CUDA 编码器后端（cudarc 0.19 + 可选 cutile 0.5.x；
//! REQ-ENC-BACKENDS-4-AC03、REQ-KERNEL-STACK-5-AC02、REQ-GPU-DEVICE-1、REQ-GPU-PRECISION-2）。
//!
//! 通过 `cudarc` dynamic-loading 加载 CUDA Driver API/NVRTC（GEMM 默认自研 tiled
//! 内核，cuBLASLt 仅显式开关启用）。每张卡按自己的 compute capability 编译原生
//! `sm_{major}{minor}`：sm_50–sm_72 用 CUDA 12 NVRTC，sm_75 及以上用默认 NVRTC。
//! 驱动缺失、架构过低或编译失败均为构造错误，不回退 CPU。

pub mod backend;
#[cfg(feature = "cutile-kernels")]
pub mod cutile_kernels;
pub mod encoder;
pub mod factory;
pub mod kernels;
pub mod nvrtc_legacy;
pub mod probe;

pub use backend::{CudaEncoderBackend, GemmImpl, GEMM_IMPL_ENV};
pub use encoder::CudaStateEncoder;
pub use factory::{
    availability, register, register_device_probe, register_global, CudaBackendFactory,
};
pub use probe::{create_probe, cuda_backend_available, CudaDeviceProbe};
