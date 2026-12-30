//! Intel Level Zero 设备探测、性能微基准与可用性检查（REQ-GPU-DEVICE-1、REQ-ENC-BACKENDS-4-AC09）。

use std::time::Instant;

use gsc_decision_core::config::{DeviceBackend, DeviceProbe, ProbeCandidate};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::KernelBackend;

use crate::backend::IntelLevelZeroBackend;
use crate::l0::enumerate_intel_devices;
use crate::INTEL_BACKEND_NAME;

/// Intel 微基准固定随机种子（确定性输入生成）。
pub const INTEL_BENCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Intel 微基准 warmup 次数。
pub const INTEL_BENCH_WARMUP: usize = 1;
/// Intel 微基准重复计时次数。
pub const INTEL_BENCH_REPEAT: usize = 3;
/// Intel 微基准代表 GEMM `(M, K, N)`。
pub const INTEL_BENCH_GEMM_SHAPE: (usize, usize, usize) = (256, 512, 256);

fn backend_unavailable(reason: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, reason)
}

/// 枚举可用 Intel Level Zero GPU 数量；无驱动/无 Intel GPU/非支持平台返回 `BackendUnavailable`。
pub fn availability() -> Result<usize, GscDecisionError> {
    let devices = enumerate_intel_devices()?;
    if devices.is_empty() {
        Err(backend_unavailable(
            "no Intel Level Zero GPU (PCI vendor 0x8086) available; install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU",
        ))
    } else {
        Ok(devices.len())
    }
}

/// Intel 设备 probe（`backend() == DeviceBackend::Intel`，`name() == "intel"`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct IntelDeviceProbe;

impl IntelDeviceProbe {
    /// 构造无状态 probe。
    pub const fn new() -> Self {
        Self
    }

    fn benchmark_candidate(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        if let Some(reason) = &cand.reason {
            return Err(format!("intel:{} is unavailable: {reason}", cand.index));
        }
        let backend = IntelLevelZeroBackend::new(cand.index).map_err(|err| err.message)?;
        let (m, k, n) = INTEL_BENCH_GEMM_SHAPE;
        let a = deterministic_values(m * k, INTEL_BENCH_SEED);
        let b = deterministic_values(k * n, INTEL_BENCH_SEED ^ 0xA5A5_5A5A);
        let mut checksum = 0.0f32;
        for _ in 0..INTEL_BENCH_WARMUP {
            let out = backend.matmul(&a, m, k, &b, n).map_err(|err| err.message)?;
            checksum += out.iter().copied().sum::<f32>();
        }
        let start = Instant::now();
        for _ in 0..INTEL_BENCH_REPEAT {
            let out = backend.matmul(&a, m, k, &b, n).map_err(|err| err.message)?;
            if out.iter().any(|value| !value.is_finite()) {
                return Err("Intel Level Zero benchmark GEMM produced non-finite values".into());
            }
            checksum += out.iter().copied().sum::<f32>();
        }
        let elapsed = start.elapsed().as_secs_f64().max(1e-12);
        std::hint::black_box(checksum);
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64) * (INTEL_BENCH_REPEAT as f64);
        Ok(flops / elapsed)
    }

    /// 设备/驱动/后端版本指纹（供设备排序缓存失效判定）。
    pub fn gpu_fingerprint(&self) -> String {
        match enumerate_intel_devices() {
            Ok(devices) if !devices.is_empty() => {
                let list = devices
                    .iter()
                    .map(|d| format!("{}:{:04x}:{:04x}", d.name, d.vendor_id, d.device_id))
                    .collect::<Vec<_>>()
                    .join(",");
                format!(
                    "intel|backend={}|bench=v1|devices={}",
                    env!("CARGO_PKG_VERSION"),
                    list
                )
            }
            Ok(_) => format!(
                "intel|backend={}|unavailable(no Intel GPU)",
                env!("CARGO_PKG_VERSION")
            ),
            Err(err) => format!(
                "intel|backend={}|unavailable({})",
                env!("CARGO_PKG_VERSION"),
                err.message
            ),
        }
    }
}

impl DeviceProbe for IntelDeviceProbe {
    fn backend(&self) -> DeviceBackend {
        DeviceBackend::Intel
    }

    fn name(&self) -> &'static str {
        INTEL_BACKEND_NAME
    }

    fn probe(&self) -> Vec<ProbeCandidate> {
        match enumerate_intel_devices() {
            Ok(devices) if devices.is_empty() => vec![ProbeCandidate::failed(
                0,
                "intel:0",
                "no Intel Level Zero GPU (PCI vendor 0x8086) detected; install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU",
            )],
            Ok(devices) => devices
                .into_iter()
                .enumerate()
                .map(|(idx, _dev)| ProbeCandidate::available(idx, format!("intel:{idx}")))
                .collect(),
            Err(err) => vec![ProbeCandidate::failed(
                0,
                "intel:0",
                format!("Intel Level Zero probe failed: {}", err.message),
            )],
        }
    }

    fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        self.benchmark_candidate(cand)
    }
}

fn deterministic_values(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        // SplitMix64 生成确定性 [-0.5, 0.5) 输入；纯 host 测试/基准输入生成，非模型算子。
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = ((z >> 40) as f64) / ((1u64 << 24) as f64);
        out.push((unit - 0.5) as f32);
    }
    out
}

/// 构造 Intel 设备 probe（供 `DeviceRegistry` 与 `EncoderBackendFactory` 使用）。
pub fn create_probe() -> Box<dyn DeviceProbe> {
    Box::new(IntelDeviceProbe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn availability_and_probe_are_mutually_consistent() {
        let probe = IntelDeviceProbe;
        assert_eq!(probe.backend(), DeviceBackend::Intel);
        assert_eq!(probe.name(), "intel");
        let candidates = probe.probe();
        assert!(!candidates.is_empty());
        let available_count = candidates.iter().filter(|c| c.is_available()).count();
        match availability() {
            Ok(count) => {
                assert!(count >= 1);
                assert_eq!(count, available_count);
            }
            Err(err) => {
                assert_eq!(err.code, ErrorCode::BackendUnavailable);
                assert_eq!(available_count, 0);
            }
        }
    }

    #[test]
    fn benchmark_rejects_failed_candidate_without_panicking() {
        let probe = IntelDeviceProbe;
        let cand = ProbeCandidate::failed(0, "intel:0", "simulated missing driver");
        assert!(probe.benchmark(&cand).is_err());
    }

    #[test]
    fn deterministic_generator_is_reproducible() {
        assert_eq!(deterministic_values(32, 7), deterministic_values(32, 7));
    }
}
