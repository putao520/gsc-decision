//! MLX 设备探测、可用性计数与确定性 GEMM 微基准（REQ-GPU-DEVICE-1 / REQ-ENC-BACKENDS-4）。

use std::time::Instant;

use gsc_decision_core::config::{DeviceBackend, DeviceProbe, ProbeCandidate};
use gsc_decision_core::error::GscDecisionError;
use gsc_decision_core::kernels::{DType, KernelBackend};

use crate::backend::MlxEncoderBackend;
use crate::util::backend_unavailable;

/// MLX 微基准固定种子（与 core/CUDA 微基准同源 LCG 种子）。
pub const MLX_BENCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// 热身迭代次数（固定）。
pub const MLX_BENCH_WARMUP: usize = 1;
/// 计时迭代次数（固定）。
pub const MLX_BENCH_REPEAT: usize = 3;
/// GEMM 代表形状 `(M, K, N)`。
pub const MLX_BENCH_GEMM_SHAPE: (usize, usize, usize) = (256, 512, 256);

/// MLX/Metal 可用设备数量（Apple Silicon Metal 单设备返回 `Ok(1)`），否则 `BackendUnavailable`。
pub fn availability() -> Result<usize, GscDecisionError> {
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        Err(backend_unavailable(crate::platform_unsupported_message()))
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let probe = MlxDeviceProbe::new();
        let candidates = DeviceProbe::probe(&probe);
        if candidates.iter().any(ProbeCandidate::is_available) {
            Ok(1)
        } else {
            let reason = candidates
                .iter()
                .filter_map(|candidate| candidate.reason.clone())
                .collect::<Vec<_>>()
                .join("; ");
            Err(backend_unavailable(format!(
                "MLX backend is not available: {reason}"
            )))
        }
    }
}

/// 构造 MLX `DeviceProbe` trait 对象。
pub fn create_probe() -> Box<dyn DeviceProbe> {
    Box::new(MlxDeviceProbe::new())
}

/// Apple Silicon MLX Metal 设备探测器（无内部可变性，天然 `Send + Sync`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct MlxDeviceProbe;

impl MlxDeviceProbe {
    /// 构造 probe。
    pub const fn new() -> Self {
        Self
    }

    /// 对候选执行确定性 GEMM 微基准（固定 warmup/repeat/seed），返回 FLOP/s。
    pub fn benchmark_candidate(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        if let Some(reason) = &cand.reason {
            return Err(format!("mlx device is unavailable: {reason}"));
        }
        if cand.index != 0 {
            return Err(format!("mlx has no device index {}", cand.index));
        }
        let backend = MlxEncoderBackend::new(0, DType::F32).map_err(|err| err.message)?;
        let (m, k, n) = MLX_BENCH_GEMM_SHAPE;
        let a = deterministic_matrix(m * k, MLX_BENCH_SEED ^ 0x11);
        let b = deterministic_matrix(k * n, MLX_BENCH_SEED ^ 0x22);
        let mut checksum = 0.0f32;
        for _ in 0..MLX_BENCH_WARMUP {
            let out = backend.matmul(&a, m, k, &b, n).map_err(|err| err.message)?;
            checksum += out.iter().copied().sum::<f32>();
        }
        let start = Instant::now();
        for _ in 0..MLX_BENCH_REPEAT {
            let out = backend.matmul(&a, m, k, &b, n).map_err(|err| err.message)?;
            checksum += out.iter().copied().sum::<f32>();
        }
        let elapsed = start.elapsed().as_secs_f64().max(1e-12);
        std::hint::black_box(checksum);
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64) * (MLX_BENCH_REPEAT as f64);
        Ok(flops / elapsed)
    }
}

impl DeviceProbe for MlxDeviceProbe {
    fn backend(&self) -> DeviceBackend {
        DeviceBackend::Mlx
    }

    fn name(&self) -> &'static str {
        "mlx"
    }

    fn probe(&self) -> Vec<ProbeCandidate> {
        probe_candidates()
    }

    fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        self.benchmark_candidate(cand)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn probe_candidates() -> Vec<ProbeCandidate> {
    vec![ProbeCandidate::failed(
        0,
        "mps",
        "MLX requires Apple Silicon macOS (Metal)",
    )]
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn probe_candidates() -> Vec<ProbeCandidate> {
    match MlxEncoderBackend::new(0, DType::F32) {
        Ok(_) => vec![ProbeCandidate::available(0, "mps")],
        Err(err) => vec![ProbeCandidate::failed(0, "mps", err.message)],
    }
}

fn deterministic_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 33) as u32) & 0x007f_ffff;
        values.push((bits as f32 / 8_388_608.0) - 0.5);
    }
    values
}
