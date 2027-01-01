//! CUDA 自研算子内核后端（REQ-ENC-BACKENDS-4-AC03、REQ-KERNEL-STACK-5-AC01/AC02/AC07）。
//!
//! 通过 `cudarc` 0.19 dynamic-loading 加载 CUDA Driver API 与 NVRTC：内嵌 CUDA C
//! 内核源码（[`crate::kernels::CUDA_KERNEL_SOURCE`]）在启动期按设备 compute
//! capability 编译为 PTX 并加载，由 Driver API 启动执行。驱动库缺失、设备不可用、
//! compute capability < 5.0、NVRTC 编译失败均为启动错误
//! （[`ErrorCode::BackendUnavailable`]），不回退 CPU（REQ-GPU-DEVICE-1-AC02）。
//! 编译目标永远是该设备自己的 `sm_{major}{minor}`。sm_50–sm_72 用 CUDA 12 NVRTC
//! （CUDA 13 已删除这些架构，把更高 SM 的 PTX 加载到旧卡上会被驱动拒绝）；
//! sm_75 及以上用默认 NVRTC，架构不被该库接受时再试 `libnvrtc.so.13`，仍不改架构。
//!
//! GEMM 默认走自研 shared-memory tiled 内核（`gemm_f32`）；设置
//! `DECISION_CUDA_GEMM=cublaslt` 或以 [`CudaEncoderBackend::with_gemm_impl`] 显式
//! 指定 [`GemmImpl::CublasLt`] 才启用 cuBLASLt（不静默切换）。注意 cudarc 0.19 的
//! `Matmul<f32>` 固定使用 `CUBLAS_COMPUTE_32F_FAST_TF32`（TF32 张量核心），
//! cublaslt 路径不满足 fp32 的 1e-5 容差，仅作显式性能开关；默认 tiled 路径为
//! 纯 f32 累加。
//!
//! 精度（REQ-GPU-PRECISION-2）：全部内核以 f32 计算（norm/softmax/pool 用 f64
//! 部分和），f16/bf16 权重在加载期转为 f32；编码器输出恒为 CPU f32
//! `[batch, feature_dim]`。张量级 f16/bf16 存储内核尚未实现（见 `CudaStateEncoder`
//! 文档），`supports_dtype` 表示输入/权重的取值类型可被接受并转换。

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::cublaslt::result::CublasError;
use cudarc::cublaslt::{CudaBlasLT, Matmul, MatmulConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::{DType, KernelBackend};

use crate::kernels::CUDA_KERNEL_SOURCE;
use crate::nvrtc_legacy::{
    compile_with_cuda12_nvrtc, compile_with_cuda13_nvrtc, needs_cuda12_nvrtc,
};
use crate::probe::{cublaslt_present, cuda_driver_present, nvrtc_present, MIN_CUDA_COMPUTE_MAJOR};

/// `DECISION_CUDA_GEMM` 环境变量名（显式 GEMM 实现开关）。
pub const GEMM_IMPL_ENV: &str = "DECISION_CUDA_GEMM";

/// 每个调用 stage 的 CUDA block 线程数（元素级/规约内核；需为 2 的幂）。
const BLOCK_THREADS: usize = 256;

/// 全部内嵌 CUDA 内核函数名（NVRTC 编译单元中声明的 `extern "C" __global__`）。
pub const KERNEL_NAMES: [&str; 19] = [
    "gemm_f32",
    "linear_f32",
    "add_bias_f32",
    "bilinear_f32",
    "embedding_f32",
    "softmax_rows_f32",
    "sigmoid_f32",
    "layer_norm_f32",
    "rms_norm_f32",
    "gelu_f32",
    "gelu_tanh_f32",
    "silu_f32",
    "swiglu_f32",
    "geglu_f32",
    "rope_f32",
    "attention_f32",
    "masked_mean_pool_f32",
    "project_features_f32",
    "residual_add_f32",
];

/// GEMM 实现选择（REQ-KERNEL-STACK-5-AC02：默认自研内核，cublasLt 为显式开关）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmImpl {
    /// 自研 shared-memory tiled `gemm_f32` 内核（默认；纯 f32 累加）。
    Tiled,
    /// 显式 cuBLASLt 加速路径（cudarc 安全封装，TF32 计算，不满足 fp32 1e-5 容差）。
    CublasLt,
}

impl GemmImpl {
    /// 线缆名称：`"tiled"` / `"cublaslt"`。
    pub const fn as_str(&self) -> &'static str {
        match self {
            GemmImpl::Tiled => "tiled",
            GemmImpl::CublasLt => "cublaslt",
        }
    }

    /// 解析 `DECISION_CUDA_GEMM`：空串/`tiled`/`kernel`/`self` → [`GemmImpl::Tiled`]，
    /// `cublaslt` → [`GemmImpl::CublasLt`]，其余值为配置错误（fail-closed）。
    pub fn parse(raw: &str) -> Result<Self, GscDecisionError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "tiled" | "kernel" | "self" => Ok(GemmImpl::Tiled),
            "cublaslt" => Ok(GemmImpl::CublasLt),
            other => Err(invalid(format!(
                "{GEMM_IMPL_ENV} must be one of ('tiled', 'cublaslt'), got '{other}'"
            ))),
        }
    }

    /// 读取 `DECISION_CUDA_GEMM`；未设置时返回 [`GemmImpl::Tiled`]。
    pub fn from_env() -> Result<Self, GscDecisionError> {
        match std::env::var(GEMM_IMPL_ENV) {
            Ok(raw) => Self::parse(&raw),
            Err(std::env::VarError::NotPresent) => Ok(GemmImpl::Tiled),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err(invalid(format!("{GEMM_IMPL_ENV} must be valid UTF-8")))
            }
        }
    }
}

/// 解析 `DECISION_CUDA_GEMM` 的便捷函数。
pub fn parse_gemm_impl(raw: &str) -> Result<GemmImpl, GscDecisionError> {
    GemmImpl::parse(raw)
}

/// 按设备自己的 compute capability 选 NVRTC，编译目标始终是 `sm_{major}{minor}`。
///
/// 低于 sm_75 时 CUDA 13 会直接拒绝该架构，所以用 CUDA 12 NVRTC。
/// sm_75 及以上先用进程默认 NVRTC；只有在该库不认识这个架构时才改试
/// `libnvrtc.so.13`（默认库偏旧、GPU 更新的情况）。不会把目标改成另一档 SM。
fn compile_kernels_for_device(major: i32, minor: i32) -> Result<cudarc::nvrtc::Ptx, GscDecisionError> {
    let arch = format!("sm_{major}{minor}");
    if needs_cuda12_nvrtc(major, minor) {
        let ptx = compile_with_cuda12_nvrtc(CUDA_KERNEL_SOURCE, &arch)?;
        return Ok(cudarc::nvrtc::Ptx::from_src(ptx));
    }
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={arch}")],
        ..Default::default()
    };
    match compile_ptx_with_opts(CUDA_KERNEL_SOURCE, opts) {
        Ok(ptx) => Ok(ptx),
        Err(err) if nvrtc_rejected_architecture(&err.to_string()) => {
            let ptx = compile_with_cuda13_nvrtc(CUDA_KERNEL_SOURCE, &arch).map_err(|fallback| {
                backend_error(format!(
                    "NVRTC kernel compilation failed for {arch} (device sm_{major}{minor}): {err}; CUDA 13 NVRTC: {fallback}"
                ))
            })?;
            Ok(cudarc::nvrtc::Ptx::from_src(ptx))
        }
        Err(err) => Err(backend_error(format!(
            "NVRTC kernel compilation failed for {arch} (device sm_{major}{minor}): {err}"
        ))),
    }
}

fn nvrtc_rejected_architecture(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("gpu-architecture") || lower.contains("gpu architecture")
}

fn invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn backend_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

fn driver_error(what: &str, err: impl std::fmt::Debug) -> GscDecisionError {
    backend_error(format!("CUDA {what} failed: {err:?}"))
}

fn to_i32(what: &str, value: usize) -> Result<i32, GscDecisionError> {
    i32::try_from(value)
        .map_err(|_| invalid(format!("{what}: value {value} exceeds CUDA i32 limit")))
}

fn block_grid_1d(n: usize, what: &str) -> Result<u32, GscDecisionError> {
    let blocks = n.div_ceil(BLOCK_THREADS);
    u32::try_from(blocks).map_err(|_| invalid(format!("{what}: grid dimension overflow")))
}

fn check_2d(
    name: &str,
    rows: usize,
    cols: usize,
    actual_len: usize,
) -> Result<usize, GscDecisionError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid(format!("{name}: dimension overflow ({rows} x {cols})")))?;
    if actual_len != expected {
        return Err(invalid(format!(
            "{name}: expected {expected} elements ({rows} x {cols}), got {actual_len}"
        )));
    }
    Ok(expected)
}

fn check_vector(name: &str, expected: usize, actual: usize) -> Result<(), GscDecisionError> {
    if expected != actual {
        return Err(invalid(format!(
            "{name}: expected {expected} elements, got {actual}"
        )));
    }
    Ok(())
}

fn check_eps(name: &str, eps: f32) -> Result<(), GscDecisionError> {
    if !(eps.is_finite() && eps > 0.0) {
        return Err(invalid(format!(
            "{name}: eps must be positive finite, got {eps}"
        )));
    }
    Ok(())
}

fn panic_on_backend_error<T>(what: &str, result: Result<T, GscDecisionError>) -> T {
    match result {
        Ok(value) => value,
        // `KernelBackend` 中返回 `()`/`Vec` 的原语没有 Result 通道；驱动失败按
        // fail-closed 语义显式 panic（与 CPU 内核的前置条件 assert 一致），不吞错。
        Err(err) => panic!("CUDA backend {what} failed: {}", err.message),
    }
}

/// CUDA 自研算子内核后端：持有一份 CUDA 上下文/流与已编译加载的内核表。
///
/// 构造即完成驱动/设备/sm_50+/NVRTC 编译/模块加载全部校验，构造失败为启动错误
/// （REQ-GPU-DEVICE-1-AC02），不存在构造成功但不可用的实例。
pub struct CudaEncoderBackend {
    device_index: usize,
    device_name: String,
    compute_capability: (i32, i32),
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: HashMap<&'static str, CudaFunction>,
    gemm_impl: GemmImpl,
    cublaslt: Option<CudaBlasLT>,
}

impl std::fmt::Debug for CudaEncoderBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaEncoderBackend")
            .field("device_index", &self.device_index)
            .field("device_name", &self.device_name)
            .field("compute_capability", &self.compute_capability)
            .field("kernel_count", &self.kernels.len())
            .field("gemm_impl", &self.gemm_impl)
            .field("has_cublaslt", &self.cublaslt.is_some())
            .finish()
    }
}

impl CudaEncoderBackend {
    /// 在 `device_index` 上构造 CUDA 后端；GEMM 实现从 `DECISION_CUDA_GEMM` 读取
    /// （未设置 = 自研 tiled 内核）。
    ///
    /// 错误：驱动/NVRTC 库缺失、设备不可用、compute capability < 5.0、NVRTC 编译失败、
    /// 模块/函数加载失败均为 [`ErrorCode::BackendUnavailable`]（启动错误，不回退 CPU）。
    pub fn new(device_index: usize) -> Result<Self, GscDecisionError> {
        Self::with_gemm_impl(device_index, GemmImpl::from_env()?)
    }

    /// 以显式 GEMM 实现构造后端（`cublaslt` 需 cuBLASLt 动态库可用，否则启动错误）。
    pub fn with_gemm_impl(
        device_index: usize,
        gemm_impl: GemmImpl,
    ) -> Result<Self, GscDecisionError> {
        if !cuda_driver_present() {
            return Err(backend_error(
                "CUDA driver library (libcuda) is not available; install the NVIDIA driver",
            ));
        }
        if !nvrtc_present() {
            return Err(backend_error(
                "NVRTC library (libnvrtc) is not available; install the CUDA 13.3+ runtime",
            ));
        }
        let ctx = CudaContext::new(device_index).map_err(|err| {
            backend_error(format!("CUDA device {device_index} unavailable: {err:?}"))
        })?;
        let (major, minor) = ctx.compute_capability().map_err(|err| {
            backend_error(format!(
                "CUDA device {device_index} compute capability query failed: {err:?}"
            ))
        })?;
        if major < MIN_CUDA_COMPUTE_MAJOR {
            return Err(backend_error(format!(
                "CUDA device {device_index} compute capability {major}.{minor} is below required sm_50 (5.0)"
            )));
        }
        let device_name = ctx.name().map_err(|err| {
            backend_error(format!(
                "CUDA device {device_index} name query failed: {err:?}"
            ))
        })?;
        let stream = ctx.default_stream();
        let ptx = compile_kernels_for_device(major, minor)?;
        let module = ctx
            .load_module(ptx)
            .map_err(|err| backend_error(format!("CUDA module load failed: {err:?}")))?;
        let mut kernels = HashMap::with_capacity(KERNEL_NAMES.len());
        for name in KERNEL_NAMES {
            let function = module.load_function(name).map_err(|err| {
                backend_error(format!("CUDA kernel '{name}' load failed: {err:?}"))
            })?;
            kernels.insert(name, function);
        }
        let cublaslt = match gemm_impl {
            GemmImpl::Tiled => None,
            GemmImpl::CublasLt => {
                if !cublaslt_present() {
                    return Err(backend_error(
                        "cuBLASLt library is not available; cannot enable DECISION_CUDA_GEMM=cublaslt",
                    ));
                }
                let handle: Result<CudaBlasLT, CublasError> = CudaBlasLT::new(stream.clone());
                Some(handle.map_err(|err| {
                    backend_error(format!("cuBLASLt initialization failed: {err:?}"))
                })?)
            }
        };
        Ok(Self {
            device_index,
            device_name,
            compute_capability: (major, minor),
            ctx,
            stream,
            kernels,
            gemm_impl,
            cublaslt,
        })
    }

    /// 设备索引。
    pub fn device_index(&self) -> usize {
        self.device_index
    }

    /// 设备名称（驱动查询）。
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// 设备 compute capability `(major, minor)`（>= 8.0）。
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// 底层 CUDA 上下文（保活）。
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// 生效的 GEMM 实现。
    pub fn gemm_impl(&self) -> GemmImpl {
        self.gemm_impl
    }

    fn kernel(&self, name: &str) -> Result<&CudaFunction, GscDecisionError> {
        self.kernels
            .get(name)
            .ok_or_else(|| backend_error(format!("CUDA kernel '{name}' is not loaded")))
    }

    fn upload(&self, data: &[f32]) -> Result<CudaSlice<f32>, GscDecisionError> {
        self.stream
            .clone_htod(data)
            .map_err(|err| driver_error("host-to-device copy", err))
    }

    fn download(&self, device: &CudaSlice<f32>) -> Result<Vec<f32>, GscDecisionError> {
        self.stream
            .clone_dtoh(device)
            .map_err(|err| driver_error("device-to-host copy", err))
    }

    fn alloc_zeros(&self, len: usize, what: &str) -> Result<CudaSlice<f32>, GscDecisionError> {
        self.stream
            .alloc_zeros::<f32>(len)
            .map_err(|err| driver_error(what, err))
    }

    fn launch_elementwise(
        &self,
        kernel: &str,
        x: &mut CudaSlice<f32>,
        len: usize,
    ) -> Result<(), GscDecisionError> {
        if len == 0 {
            return Ok(());
        }
        let n = to_i32("elementwise len", len)?;
        let grid = block_grid_1d(len, kernel)?;
        let func = self.kernel(kernel)?;
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (BLOCK_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(func);
        builder.arg(&mut *x).arg(&n);
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|err| driver_error(kernel, err))
    }

    fn launch_gate(
        &self,
        kernel: &str,
        gate: &mut CudaSlice<f32>,
        up: &CudaSlice<f32>,
        len: usize,
        extra: Option<i32>,
    ) -> Result<(), GscDecisionError> {
        if len == 0 {
            return Ok(());
        }
        let n = to_i32("gate len", len)?;
        let grid = block_grid_1d(len, kernel)?;
        let func = self.kernel(kernel)?;
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (BLOCK_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(func);
        builder.arg(&mut *gate).arg(up).arg(&n);
        let extra_value = extra.unwrap_or(0);
        if extra.is_some() {
            builder.arg(&extra_value);
        }
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|err| driver_error(kernel, err))
    }

    fn matmul_tiled(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let a_dev = self.upload(a)?;
        let b_dev = self.upload(b)?;
        let out_len = m
            .checked_mul(n)
            .ok_or_else(|| invalid("matmul C: dimension overflow"))?;
        let mut c_dev = self.alloc_zeros(out_len, "allocate GEMM output")?;
        {
            let m_i = to_i32("matmul m", m)?;
            let k_i = to_i32("matmul k", k)?;
            let n_i = to_i32("matmul n", n)?;
            let grid_x = u32::try_from(n.div_ceil(16))
                .map_err(|_| invalid("matmul: grid dimension overflow"))?;
            let grid_y = u32::try_from(m.div_ceil(16))
                .map_err(|_| invalid("matmul: grid dimension overflow"))?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("gemm_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(&mut c_dev)
                .arg(&m_i)
                .arg(&k_i)
                .arg(&n_i);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("gemm_f32", err))?;
        }
        self.download(&c_dev)
    }

    fn matmul_cublaslt(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let blas = self.cublaslt.as_ref().ok_or_else(|| {
            backend_error("cuBLASLt GEMM requested but the cuBLASLt handle is not initialized")
        })?;
        let a_dev = self.upload(a)?;
        let b_dev = self.upload(b)?;
        let out_len = m
            .checked_mul(n)
            .ok_or_else(|| invalid("matmul C: dimension overflow"))?;
        let mut c_dev = self.alloc_zeros(out_len, "allocate GEMM output")?;
        // cudarc 的 CudaBlasLT 以列主序解释行主序缓冲：首个操作数传 `B`（k x n）、
        // 第二个传 `A`（m x k），输出即行主序 `A * B`（m x n）。
        let cfg = MatmulConfig {
            transa: false,
            transb: false,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha: 1.0,
            lda: n as i64,
            ldb: k as i64,
            beta: 0.0,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        let bias: Option<&CudaSlice<f32>> = None;
        // SAFETY: 所有设备缓冲长度经 check_2d 校验，布局参数与缓冲一致。
        unsafe { blas.matmul(cfg, &b_dev, &a_dev, &mut c_dev, bias, None) }
            .map_err(|err| backend_error(format!("cuBLASLt matmul failed: {err:?}")))?;
        self.download(&c_dev)
    }

    fn linear_impl(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        weight: &[f32],
        out_dim: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_2d("linear x", rows, in_dim, x.len())?;
        let weight_len = check_2d("linear weight", out_dim, in_dim, weight.len())?;
        if let Some(b) = bias {
            check_vector("linear bias", out_dim, b.len())?;
        }
        if rows == 0 || out_dim == 0 {
            return Ok(Vec::new());
        }
        if in_dim == 0 {
            let mut y = vec![0.0f32; rows * out_dim];
            if let Some(b) = bias {
                for row in y.chunks_mut(out_dim) {
                    row.copy_from_slice(b);
                }
            }
            return Ok(y);
        }
        let _ = weight_len;
        let x_dev = self.upload(x)?;
        let w_dev = self.upload(weight)?;
        let bias_dev = match bias {
            Some(b) => self.upload(b)?,
            None => self.alloc_zeros(1, "allocate dummy bias")?,
        };
        let out_len = rows
            .checked_mul(out_dim)
            .ok_or_else(|| invalid("linear: output dimension overflow"))?;
        let mut y_dev = self.alloc_zeros(out_len, "allocate linear output")?;
        {
            let rows_i = to_i32("linear rows", rows)?;
            let in_i = to_i32("linear in_dim", in_dim)?;
            let out_i = to_i32("linear out_dim", out_dim)?;
            let has_bias = if bias.is_some() { 1i32 } else { 0i32 };
            let grid_x = u32::try_from(out_dim.div_ceil(32))
                .map_err(|_| invalid("linear: grid dimension overflow"))?;
            let grid_y = u32::try_from(rows.div_ceil(8))
                .map_err(|_| invalid("linear: grid dimension overflow"))?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("linear_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&x_dev)
                .arg(&w_dev)
                .arg(&bias_dev)
                .arg(&mut y_dev)
                .arg(&rows_i)
                .arg(&in_i)
                .arg(&out_i)
                .arg(&has_bias);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("linear_f32", err))?;
        }
        self.download(&y_dev)
    }

    fn softmax_rows_impl(
        &self,
        x: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), GscDecisionError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| invalid("softmax_rows: dimension overflow"))?;
        if x.len() != expected {
            return Err(invalid(format!(
                "softmax_rows: x length must equal rows * cols ({expected}), got {}",
                x.len()
            )));
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut x_dev = self.upload(x)?;
        {
            let rows_i = to_i32("softmax rows", rows)?;
            let cols_i = to_i32("softmax cols", cols)?;
            let grid = u32::try_from(rows)
                .map_err(|_| invalid("softmax_rows: grid dimension overflow"))?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: (BLOCK_THREADS * std::mem::size_of::<f32>()) as u32,
            };
            let func = self.kernel("softmax_rows_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&mut x_dev).arg(&rows_i).arg(&cols_i);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("softmax_rows_f32", err))?;
        }
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn sigmoid_impl(&self, x: &mut [f32]) -> Result<(), GscDecisionError> {
        if x.is_empty() {
            return Ok(());
        }
        let mut x_dev = self.upload(x)?;
        self.launch_elementwise("sigmoid_f32", &mut x_dev, x.len())?;
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn layer_norm_impl(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError> {
        check_2d("layer_norm x", rows, dim, x.len())?;
        check_vector("layer_norm weight", dim, weight.len())?;
        check_vector("layer_norm bias", dim, bias.len())?;
        check_eps("layer_norm", eps)?;
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_dev = self.upload(x)?;
        let w_dev = self.upload(weight)?;
        let b_dev = self.upload(bias)?;
        {
            let rows_i = to_i32("layer_norm rows", rows)?;
            let dim_i = to_i32("layer_norm dim", dim)?;
            let grid =
                u32::try_from(rows).map_err(|_| invalid("layer_norm: grid dimension overflow"))?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: (BLOCK_THREADS * std::mem::size_of::<f32>()) as u32,
            };
            let func = self.kernel("layer_norm_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&mut x_dev)
                .arg(&w_dev)
                .arg(&b_dev)
                .arg(&rows_i)
                .arg(&dim_i)
                .arg(&eps);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("layer_norm_f32", err))?;
        }
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn rms_norm_impl(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError> {
        check_2d("rms_norm x", rows, dim, x.len())?;
        check_vector("rms_norm weight", dim, weight.len())?;
        check_eps("rms_norm", eps)?;
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_dev = self.upload(x)?;
        let w_dev = self.upload(weight)?;
        {
            let rows_i = to_i32("rms_norm rows", rows)?;
            let dim_i = to_i32("rms_norm dim", dim)?;
            let grid =
                u32::try_from(rows).map_err(|_| invalid("rms_norm: grid dimension overflow"))?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: (BLOCK_THREADS * std::mem::size_of::<f32>()) as u32,
            };
            let func = self.kernel("rms_norm_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&mut x_dev)
                .arg(&w_dev)
                .arg(&rows_i)
                .arg(&dim_i)
                .arg(&eps);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("rms_norm_f32", err))?;
        }
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn elementwise_inplace(&self, kernel: &str, x: &mut [f32]) -> Result<(), GscDecisionError> {
        if x.is_empty() {
            return Ok(());
        }
        let mut x_dev = self.upload(x)?;
        self.launch_elementwise(kernel, &mut x_dev, x.len())?;
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn gate_inplace(
        &self,
        kernel: &str,
        gate: &mut [f32],
        up: &[f32],
        extra: Option<i32>,
    ) -> Result<(), GscDecisionError> {
        check_vector(&format!("{kernel} up"), gate.len(), up.len())?;
        if gate.is_empty() {
            return Ok(());
        }
        let mut gate_dev = self.upload(gate)?;
        let up_dev = self.upload(up)?;
        self.launch_gate(kernel, &mut gate_dev, &up_dev, gate.len(), extra)?;
        let out = self.download(&gate_dev)?;
        gate.copy_from_slice(&out);
        Ok(())
    }

    fn rope_impl(
        &self,
        x: &mut [f32],
        position: usize,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<(), GscDecisionError> {
        assert!(num_heads > 0, "rope: num_heads must be > 0");
        assert!(
            head_dim > 0 && head_dim.is_multiple_of(2),
            "rope: head_dim must be positive and even"
        );
        assert!(
            theta.is_finite() && theta > 0.0,
            "rope: theta must be positive finite"
        );
        assert_eq!(
            x.len(),
            num_heads * head_dim,
            "rope: input length must equal num_heads * head_dim"
        );
        let mut x_dev = self.upload(x)?;
        {
            let half_pairs = num_heads * (head_dim / 2);
            let total = to_i32("rope total", half_pairs)?;
            let position_i = to_i32("rope position", position)?;
            let heads_i = to_i32("rope num_heads", num_heads)?;
            let dim_i = to_i32("rope head_dim", head_dim)?;
            let grid = block_grid_1d(half_pairs, "rope_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("rope_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&mut x_dev)
                .arg(&position_i)
                .arg(&heads_i)
                .arg(&dim_i)
                .arg(&theta);
            let _ = total;
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("rope_f32", err))?;
        }
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_impl(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(invalid(
                "attention: num_heads, num_kv_heads and head_dim must be > 0",
            ));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(invalid(format!(
                "attention: num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
            )));
        }
        if causal && seq_q > seq_k {
            return Err(invalid(format!(
                "attention: causal mask requires seq_q <= seq_k, got {seq_q} > {seq_k}"
            )));
        }
        let q_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("attention: q stride overflow"))?;
        let kv_stride = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("attention: kv stride overflow"))?;
        check_2d("attention q", seq_q, q_stride, q.len())?;
        check_2d("attention k", seq_k, kv_stride, k.len())?;
        check_2d("attention v", seq_k, kv_stride, v.len())?;
        if !scale.is_finite() {
            return Err(invalid(format!(
                "attention: scale must be finite, got {scale}"
            )));
        }
        if seq_q == 0 || seq_k == 0 {
            return Ok(Vec::new());
        }
        let q_dev = self.upload(q)?;
        let k_dev = self.upload(k)?;
        let v_dev = self.upload(v)?;
        let out_len = seq_q
            .checked_mul(q_stride)
            .ok_or_else(|| invalid("attention: output dimension overflow"))?;
        let mut out_dev = self.alloc_zeros(out_len, "allocate attention output")?;
        {
            let seq_q_i = to_i32("attention seq_q", seq_q)?;
            let seq_k_i = to_i32("attention seq_k", seq_k)?;
            let heads_i = to_i32("attention num_heads", num_heads)?;
            let kv_heads_i = to_i32("attention num_kv_heads", num_kv_heads)?;
            let dim_i = to_i32("attention head_dim", head_dim)?;
            let causal_i = if causal { 1i32 } else { 0i32 };
            let blocks = seq_q
                .checked_mul(num_heads)
                .ok_or_else(|| invalid("attention: grid dimension overflow"))?;
            let grid =
                u32::try_from(blocks).map_err(|_| invalid("attention: grid dimension overflow"))?;
            let shared = (BLOCK_THREADS + head_dim)
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| invalid("attention: shared memory overflow"))?;
            let shared_u32 =
                u32::try_from(shared).map_err(|_| invalid("attention: shared memory overflow"))?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: shared_u32,
            };
            let func = self.kernel("attention_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&q_dev)
                .arg(&k_dev)
                .arg(&v_dev)
                .arg(&mut out_dev)
                .arg(&seq_q_i)
                .arg(&seq_k_i)
                .arg(&heads_i)
                .arg(&kv_heads_i)
                .arg(&dim_i)
                .arg(&causal_i)
                .arg(&scale);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("attention_f32", err))?;
        }
        self.download(&out_dev)
    }

    fn masked_mean_pool_impl(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let expected = seq
            .checked_mul(hidden_size)
            .ok_or_else(|| invalid("masked_mean_pool: dimension overflow"))?;
        if hidden.len() != expected {
            return Err(invalid(format!(
                "masked_mean_pool: hidden length must equal seq * hidden_size ({expected}), got {}",
                hidden.len()
            )));
        }
        if let Some(m) = mask {
            check_vector("masked_mean_pool mask", seq, m.len())?;
        }
        if hidden_size == 0 {
            return Ok(Vec::new());
        }
        if seq == 0 {
            return Ok(vec![0.0f32; hidden_size]);
        }
        let hidden_dev = self.upload(hidden)?;
        let (mask_dev, has_mask) = match mask {
            Some(m) => (self.upload(m)?, 1i32),
            None => (self.alloc_zeros(1, "allocate dummy mask")?, 0i32),
        };
        let out_dev = self.alloc_zeros(hidden_size, "allocate pooled output")?;
        {
            let seq_i = to_i32("masked_mean_pool seq", seq)?;
            let size_i = to_i32("masked_mean_pool hidden_size", hidden_size)?;
            let grid = block_grid_1d(hidden_size, "masked_mean_pool_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("masked_mean_pool_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&hidden_dev)
                .arg(&mask_dev)
                .arg(&out_dev)
                .arg(&seq_i)
                .arg(&size_i)
                .arg(&has_mask);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("masked_mean_pool_f32", err))?;
        }
        self.download(&out_dev)
    }

    fn project_features_impl(
        &self,
        hidden: &[f32],
        hidden_dim: usize,
        feature_dim: usize,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_vector("project_features hidden", hidden_dim, hidden.len())?;
        if feature_dim == 0 {
            return Ok(Vec::new());
        }
        let copy_len = hidden_dim.min(feature_dim);
        if copy_len == 0 {
            return Ok(vec![0.0f32; feature_dim]);
        }
        let hidden_dev = self.upload(hidden)?;
        let out_dev = self.alloc_zeros(feature_dim, "allocate projected output")?;
        {
            let copy_i = to_i32("project_features copy_len", copy_len)?;
            let feature_i = to_i32("project_features feature_dim", feature_dim)?;
            let grid = block_grid_1d(feature_dim, "project_features_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("project_features_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&hidden_dev)
                .arg(&out_dev)
                .arg(&copy_i)
                .arg(&feature_i);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("project_features_f32", err))?;
        }
        self.download(&out_dev)
    }

    fn bilinear_impl(
        &self,
        a: &[f32],
        b: &[f32],
        k: usize,
        dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_vector("bilinear a", dim, a.len())?;
        check_2d("bilinear b", k, dim, b.len())?;
        if !scale.is_finite() {
            return Err(invalid(format!(
                "bilinear scale must be finite, got {scale}"
            )));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        if dim == 0 {
            return Ok(vec![0.0f32; k]);
        }
        let a_dev = self.upload(a)?;
        let b_dev = self.upload(b)?;
        let out_dev = self.alloc_zeros(k, "allocate bilinear output")?;
        {
            let k_i = to_i32("bilinear k", k)?;
            let dim_i = to_i32("bilinear dim", dim)?;
            let grid = block_grid_1d(k, "bilinear_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("bilinear_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(&out_dev)
                .arg(&k_i)
                .arg(&dim_i)
                .arg(&scale);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("bilinear_f32", err))?;
        }
        self.download(&out_dev)
    }

    fn embedding_impl(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        if dim == 0 {
            return Err(invalid("embedding: dim must be > 0"));
        }
        if !table.len().is_multiple_of(dim) {
            return Err(invalid(format!(
                "embedding table length {} is not divisible by dim {dim}",
                table.len()
            )));
        }
        let vocab = table.len() / dim;
        let idx = index as usize;
        if idx >= vocab {
            return Err(invalid(format!(
                "embedding index {index} out of range for vocab size {vocab}"
            )));
        }
        let table_dev = self.upload(table)?;
        let out_dev = self.alloc_zeros(dim, "allocate embedding output")?;
        {
            let dim_i = to_i32("embedding dim", dim)?;
            let index_i = to_i32("embedding index", idx)?;
            let grid = block_grid_1d(dim, "embedding_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("embedding_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder
                .arg(&table_dev)
                .arg(&out_dev)
                .arg(&dim_i)
                .arg(&index_i);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("embedding_f32", err))?;
        }
        self.download(&out_dev)
    }

    fn residual_add_impl(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("residual_add residual", x.len(), residual.len())?;
        if x.is_empty() {
            return Ok(());
        }
        let mut x_dev = self.upload(x)?;
        let residual_dev = self.upload(residual)?;
        {
            let n_i = to_i32("residual_add len", x.len())?;
            let grid = block_grid_1d(x.len(), "residual_add_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = self.kernel("residual_add_f32")?;
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&mut x_dev).arg(&residual_dev).arg(&n_i);
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|err| driver_error("residual_add_f32", err))?;
        }
        let out = self.download(&x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }
}

impl KernelBackend for CudaEncoderBackend {
    fn name(&self) -> &str {
        "cuda"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
    }

    fn supports_device(&self) -> bool {
        true
    }

    fn matmul(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, GscDecisionError> {
        check_2d("matmul A", m, k, a.len())?;
        check_2d("matmul B", k, n, b.len())?;
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; m * n]);
        }
        match self.gemm_impl {
            GemmImpl::Tiled => self.matmul_tiled(a, m, k, b, n),
            GemmImpl::CublasLt => self.matmul_cublaslt(a, m, k, b, n),
        }
    }

    fn linear(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        weight: &[f32],
        out_dim: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>, GscDecisionError> {
        self.linear_impl(x, rows, in_dim, weight, out_dim, bias)
    }

    fn bilinear(
        &self,
        a: &[f32],
        b: &[f32],
        k: usize,
        dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        self.bilinear_impl(a, b, k, dim, scale)
    }

    fn embedding(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        self.embedding_impl(table, dim, index)
    }

    fn softmax_rows(&self, x: &mut [f32], rows: usize, cols: usize) {
        panic_on_backend_error("softmax_rows", self.softmax_rows_impl(x, rows, cols));
    }

    fn sigmoid_inplace(&self, x: &mut [f32]) {
        panic_on_backend_error("sigmoid_inplace", self.sigmoid_impl(x));
    }

    fn layer_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError> {
        self.layer_norm_impl(x, rows, dim, weight, bias, eps)
    }

    fn rms_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<(), GscDecisionError> {
        self.rms_norm_impl(x, rows, dim, weight, eps)
    }

    fn gelu(&self, x: &mut [f32]) {
        panic_on_backend_error("gelu", self.elementwise_inplace("gelu_f32", x));
    }

    fn gelu_tanh(&self, x: &mut [f32]) {
        panic_on_backend_error("gelu_tanh", self.elementwise_inplace("gelu_tanh_f32", x));
    }

    fn silu(&self, x: &mut [f32]) {
        panic_on_backend_error("silu", self.elementwise_inplace("silu_f32", x));
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError> {
        self.gate_inplace("swiglu_f32", gate, up, None)
    }

    fn geglu(
        &self,
        gate: &mut [f32],
        up: &[f32],
        tanh_approximate: bool,
    ) -> Result<(), GscDecisionError> {
        let flag = if tanh_approximate { 1i32 } else { 0i32 };
        self.gate_inplace("geglu_f32", gate, up, Some(flag))
    }

    fn rope(&self, x: &mut [f32], position: usize, num_heads: usize, head_dim: usize, theta: f32) {
        panic_on_backend_error(
            "rope",
            self.rope_impl(x, position, num_heads, head_dim, theta),
        );
    }

    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        self.attention_impl(
            q,
            k,
            v,
            seq_q,
            seq_k,
            num_heads,
            num_kv_heads,
            head_dim,
            causal,
            scale,
        )
    }

    fn masked_mean_pool(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Vec<f32> {
        panic_on_backend_error(
            "masked_mean_pool",
            self.masked_mean_pool_impl(hidden, seq, hidden_size, mask),
        )
    }

    fn project_features(&self, hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
        panic_on_backend_error(
            "project_features",
            self.project_features_impl(hidden, hidden_dim, feature_dim),
        )
    }

    fn residual_add(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
        self.residual_add_impl(x, residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::cuda_backend_available;

    #[test]
    fn cuda_backend_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CudaEncoderBackend>();
    }

    #[test]
    fn gemm_impl_parse_is_explicit_and_fail_closed() {
        assert_eq!(GemmImpl::parse("").unwrap(), GemmImpl::Tiled);
        assert_eq!(GemmImpl::parse("tiled").unwrap(), GemmImpl::Tiled);
        assert_eq!(GemmImpl::parse("cublaslt").unwrap(), GemmImpl::CublasLt);
        assert_eq!(
            GemmImpl::parse("cutile").unwrap_err().code,
            ErrorCode::RequestInvalid
        );
    }

    #[test]
    fn out_of_range_device_index_fails_closed_backend_unavailable() {
        let err = CudaEncoderBackend::new(9999).expect_err("device 9999 must be unavailable");
        assert_eq!(err.code, ErrorCode::BackendUnavailable, "{err}");
    }

    #[test]
    fn device_zero_fails_closed_on_non_sm80_or_driverless_machine() {
        if !cuda_backend_available() {
            let err = CudaEncoderBackend::new(0)
                .expect_err("no sm_50+ GPU must make CUDA backend construction fail");
            assert_eq!(err.code, ErrorCode::BackendUnavailable, "{err}");
            assert!(!err.message.is_empty());
        } else {
            let backend = CudaEncoderBackend::new(0).expect("sm_50+ device must construct");
            assert!(backend.compute_capability().0 >= MIN_CUDA_COMPUTE_MAJOR);
            assert!(backend.supports_device());
            assert!(backend.supports_dtype(DType::F32));
            let out = backend
                .matmul(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[1.0, 0.0, 0.0, 1.0], 2)
                .expect("identity GEMM must run on the constructed CUDA device");
            for (got, expect) in out.iter().zip([1.0, 2.0, 3.0, 4.0]) {
                assert!((got - expect).abs() < 1e-4, "gemm {out:?}");
            }
        }
    }
}
