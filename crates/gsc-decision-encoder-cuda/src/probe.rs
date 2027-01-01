//! CUDA 设备探测、性能微基准与 GPU 指纹（REQ-GPU-DEVICE-1-AC01/AC02/AC03）。
//!
//! 探测与基准全部经 `cudarc` dynamic-loading 完成：驱动库缺失、无设备、
//! compute capability < 5.0 或探测 panic 均转成带 reason 的
//! [`ProbeCandidate::failed`]，不 panic、不静默回退；显式 `DECISION_DEVICE=cuda[:N]`
//! 的不可用由 core 的 `select_device` 报启动错误。

use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use gsc_decision_core::config::{DeviceBackend, DeviceProbe, ProbeCandidate};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::KernelBackend;

use crate::backend::CudaEncoderBackend;

/// CUDA 微基准随机种子（固定以保证可复现）。
pub const CUDA_BENCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// CUDA 微基准热身迭代次数（固定）。
pub const CUDA_BENCH_WARMUP: usize = 1;

/// CUDA 微基准计时迭代次数（固定）。
pub const CUDA_BENCH_REPEAT: usize = 3;

/// CUDA 微基准 GEMM 代表形状 `(M, K, N)`。
pub const CUDA_BENCH_GEMM_SHAPE: (usize, usize, usize) = (256, 512, 256);

/// 最低支持的 CUDA compute capability 主版本（sm_50）。
/// Maxwell（5.x）与 Pascal/Volta 由 CUDA 12 NVRTC 按原生架构编译；
/// Turing 及之后由默认 NVRTC 按原生架构编译。Kepler（3.x）两侧工具链都已删除。
pub const MIN_CUDA_COMPUTE_MAJOR: i32 = 5;

/// 驱动动态库（`libcuda`）是否可加载（dynamic-loading 下 libloading 探测）。
pub(crate) fn cuda_driver_present() -> bool {
    catch_unwind(|| unsafe { cudarc::driver::sys::is_culib_present() }).unwrap_or(false)
}

/// NVRTC 动态库（`libnvrtc`）是否可加载。
pub(crate) fn nvrtc_present() -> bool {
    catch_unwind(|| unsafe { cudarc::nvrtc::sys::is_culib_present() }).unwrap_or(false)
}

/// cuBLASLt 动态库是否可加载。
pub(crate) fn cublaslt_present() -> bool {
    catch_unwind(|| unsafe { cudarc::cublaslt::sys::is_culib_present() }).unwrap_or(false)
}

/// 当前环境是否存在至少一块可用且 compute capability >= 5.0 的 CUDA 设备。
pub fn cuda_backend_available() -> bool {
    CudaDeviceProbe
        .probe()
        .iter()
        .any(ProbeCandidate::is_available)
}

/// 探测 CUDA 后端可用性：驱动可加载且至少一块 sm_50+ 设备时返回 `Ok(可用设备数)`，
/// 否则返回 `Err(ErrorCode::BackendUnavailable)`（含原因与运行依赖提示，不静默降级）。
pub fn availability() -> Result<usize, GscDecisionError> {
    let candidates = CudaDeviceProbe.probe();
    let count = candidates
        .iter()
        .filter(|candidate| candidate.is_available())
        .count();
    if count >= 1 {
        return Ok(count);
    }
    let reasons: Vec<String> = candidates
        .iter()
        .filter_map(|candidate| candidate.reason.clone())
        .collect();
    let reason = if reasons.is_empty() {
        "no sm_50+ CUDA devices detected".to_string()
    } else {
        reasons.join("; ")
    };
    Err(GscDecisionError::new(
        ErrorCode::BackendUnavailable,
        format!(
            "CUDA backend is unavailable: {reason}; requires NVIDIA driver, libcuda, NVRTC and an sm_50+ GPU"
        ),
    ))
}

/// 不可用原因（可用时返回 `None`）。
pub(crate) fn cuda_unavailable_reason() -> Option<String> {
    let candidates = CudaDeviceProbe.probe();
    if candidates.iter().any(ProbeCandidate::is_available) {
        return None;
    }
    let reasons: Vec<String> = candidates
        .iter()
        .filter_map(|candidate| candidate.reason.clone())
        .collect();
    Some(if reasons.is_empty() {
        "no CUDA devices detected".to_string()
    } else {
        reasons.join("; ")
    })
}

/// CUDA 设备 probe（实现 [`DeviceProbe`]：`backend() -> Cuda`、`name() -> "cuda"`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaDeviceProbe;

impl CudaDeviceProbe {
    /// 构造 probe。
    pub fn new() -> Self {
        Self
    }

    /// GPU/驱动/后端/基准版本指纹（REQ-GPU-DEVICE-1-AC03 设备缓存失效依据）。
    ///
    /// 永不 panic：驱动缺失或探测失败返回带 `unavailable(...)` 的稳定字符串。
    pub fn gpu_fingerprint(&self) -> String {
        let driver = driver_version_string();
        let devices = match catch_unwind(AssertUnwindSafe(enumerate_device_descriptions)) {
            Ok(Ok(list)) => list,
            Ok(Err(reason)) => format!("unavailable({reason})"),
            Err(_) => "unavailable(probe panic)".to_string(),
        };
        format!(
            "cuda|backend={}|bench=v1|driver={}|devices={}",
            env!("CARGO_PKG_VERSION"),
            driver,
            devices
        )
    }

    /// 对单个候选执行确定性 GEMM 代表形状微基准，返回 FLOP/s 评分（越高越好）。
    fn benchmark_candidate(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        if let Some(reason) = &cand.reason {
            return Err(format!("cuda:{} is unavailable: {reason}", cand.index));
        }
        let backend = CudaEncoderBackend::new(cand.index).map_err(|err| err.message)?;
        let (m, k, n) = CUDA_BENCH_GEMM_SHAPE;
        let a = deterministic_matrix(m * k, CUDA_BENCH_SEED);
        let b = deterministic_matrix(k * n, CUDA_BENCH_SEED ^ 0x9E37_79B9_7F4A_7C15);
        let mut checksum = 0.0f32;
        for _ in 0..CUDA_BENCH_WARMUP {
            let out = backend.matmul(&a, m, k, &b, n).map_err(|err| err.message)?;
            checksum += out.iter().copied().sum::<f32>();
        }
        let start = Instant::now();
        for _ in 0..CUDA_BENCH_REPEAT {
            let out = backend.matmul(&a, m, k, &b, n).map_err(|err| err.message)?;
            checksum += out.iter().copied().sum::<f32>();
        }
        let elapsed = start.elapsed().as_secs_f64().max(1e-12);
        std::hint::black_box(checksum);
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64) * (CUDA_BENCH_REPEAT as f64);
        Ok(flops / elapsed)
    }
}

impl DeviceProbe for CudaDeviceProbe {
    fn backend(&self) -> DeviceBackend {
        DeviceBackend::Cuda
    }

    fn name(&self) -> &'static str {
        "cuda"
    }

    fn probe(&self) -> Vec<ProbeCandidate> {
        probe_candidates()
    }

    fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        CudaDeviceProbe::benchmark_candidate(self, cand)
    }
}

/// 构造 CUDA 设备 probe（供 core `DeviceRegistry::register` 使用）。
pub fn create_probe() -> Box<dyn DeviceProbe> {
    Box::new(CudaDeviceProbe)
}

fn probe_candidates() -> Vec<ProbeCandidate> {
    if !cuda_driver_present() {
        return vec![ProbeCandidate::failed(
            0,
            "cuda:0",
            "CUDA driver library (libcuda) is not available; install the NVIDIA driver",
        )];
    }
    match catch_unwind(AssertUnwindSafe(enumerate_cuda_devices)) {
        Ok(Ok(candidates)) => candidates,
        Ok(Err(reason)) => vec![ProbeCandidate::failed(0, "cuda:0", reason)],
        Err(_) => vec![ProbeCandidate::failed(
            0,
            "cuda:0",
            "CUDA driver probe panicked during driver/library initialization",
        )],
    }
}

fn enumerate_cuda_devices() -> Result<Vec<ProbeCandidate>, String> {
    let count = cudarc::driver::CudaContext::device_count()
        .map_err(|err| format!("CUDA device enumeration failed: {err:?}"))?;
    if count <= 0 {
        return Ok(vec![ProbeCandidate::failed(
            0,
            "cuda:0",
            "no CUDA devices detected",
        )]);
    }
    let mut candidates = Vec::with_capacity(count as usize);
    for index in 0..count as usize {
        let name = format!("cuda:{index}");
        match cudarc::driver::CudaContext::new(index) {
            Ok(ctx) => match ctx.compute_capability() {
                Ok((major, minor)) => {
                    if major < MIN_CUDA_COMPUTE_MAJOR {
                        candidates.push(ProbeCandidate::failed(
                            index,
                            name,
                            format!(
                                "CUDA compute capability {major}.{minor} is below required sm_50 (5.0)"
                            ),
                        ));
                    } else {
                        candidates.push(ProbeCandidate::available(index, name));
                    }
                }
                Err(err) => candidates.push(ProbeCandidate::failed(
                    index,
                    name,
                    format!("CUDA compute capability query failed: {err:?}"),
                )),
            },
            Err(err) => candidates.push(ProbeCandidate::failed(
                index,
                name,
                format!("CUDA device {index} unavailable: {err:?}"),
            )),
        }
    }
    Ok(candidates)
}

fn enumerate_device_descriptions() -> Result<String, String> {
    if !cuda_driver_present() {
        return Ok("none".to_string());
    }
    let count = cudarc::driver::CudaContext::device_count()
        .map_err(|err| format!("enumeration failed: {err:?}"))?;
    if count <= 0 {
        return Ok("none".to_string());
    }
    let mut parts = Vec::with_capacity(count as usize);
    for index in 0..count as usize {
        let ctx = cudarc::driver::CudaContext::new(index)
            .map_err(|err| format!("device {index} unavailable: {err:?}"))?;
        let name = ctx
            .name()
            .map_err(|err| format!("device {index} name query failed: {err:?}"))?;
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|err| format!("device {index} cc query failed: {err:?}"))?;
        parts.push(format!("{index}:{name}:sm_{major}{minor}"));
    }
    Ok(parts.join(","))
}

fn driver_version_string() -> String {
    if !cuda_driver_present() {
        return "absent".to_string();
    }
    catch_unwind(|| {
        let mut version: c_int = 0;
        // SAFETY: `cuDriverGetVersion` 写回一个 c_int；驱动库存在性已探测。
        let rc = unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) };
        if rc.result().is_ok() {
            version.to_string()
        } else {
            "error".to_string()
        }
    })
    .unwrap_or_else(|_| "panic".to_string())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn availability_and_cuda_backend_available_are_consistent() {
        if cuda_backend_available() {
            let count = availability().expect("sm_50+ GPU reported available");
            assert!(count >= 1, "available device count must be >= 1");
        } else {
            let err = availability().expect_err("availability must fail without an sm_50+ GPU");
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
            assert!(err.message.contains("sm_50"), "unexpected message: {err}");
            assert!(err.message.contains("NVRTC"), "unexpected message: {err}");
        }
    }

    #[test]
    fn cuda_device_probe_trait_and_boxed_factory() {
        let probe = CudaDeviceProbe;
        assert_eq!(probe.backend(), DeviceBackend::Cuda);
        assert_eq!(probe.name(), "cuda");
        assert!(probe.gpu_fingerprint().starts_with("cuda|"));
        let boxed: Box<dyn DeviceProbe> = create_probe();
        assert_eq!(boxed.backend(), DeviceBackend::Cuda);
        let candidates = boxed.probe();
        assert!(!candidates.is_empty(), "probe always returns candidates");
        if !cuda_backend_available() {
            assert!(!candidates.iter().any(ProbeCandidate::is_available));
        }
    }
}
