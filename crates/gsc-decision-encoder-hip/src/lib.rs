#![allow(
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision
)]
//! `gsc-decision-encoder-hip`：ROCm/HIP 编码器后端（hiprc 0.3：HIP Driver API /
//! hiprtc / hipBLASLt，dynamic-loading）+ 自研 HIP 融合内核（REQ-ENC-BACKENDS-4-AC07、
//! REQ-KERNEL-STACK-5-AC06/AC07、REQ-GPU-DEVICE-1-AC02、REQ-GPU-PRECISION-2-AC01/AC02）。
//!
//! 结构：
//! - [`HipEncoderBackend`]：实现 `KernelBackend`，全部原语（GEMM/Linear/Bilinear/
//!   Embedding/Softmax/Sigmoid/LayerNorm/RMSNorm/GELU/GeGLU/SwiGLU/RoPE/GQA-MHA
//!   attention/masked mean pool/固定投影/残差）经 hiprtc 运行期编译内嵌 HIP 内核
//!   （[`kernels_hip`]）为 hsaco，经 HIP Driver API 加载执行。GEMM 默认自研 tiled
//!   kernel，hipBLASLt 仅在显式 [`HipBackendConfig::use_hipblaslt`] 开关启用
//!   （不静默切换）。
//! - [`HipStateEncoder`]：实现 `StateEncoder`，读取 HF 模型目录 `config.json` +
//!   `tokenizer.json` + `*.safetensors`，经 `gsc_decision_core::kernels::graph::forward`
//!   在 [`HipEncoderBackend`] 上执行，输出恒为 CPU f32 `[batch, feature_dim]`。
//! - [`HipDeviceProbe`]：实现 `DeviceProbe`，探测 AMD GPU 候选并执行确定性微基准。
//! - [`register`] / [`create_probe`]：后端注册与 probe 工厂。
//!
//! 失败语义（fail-closed，REQ-GPU-DEVICE-1-AC02 / REQ-ENC-BACKENDS-4-AC07）：hiprc
//! 动态加载 HIP/hiprtc/hipBLASLt 失败、无 AMD 设备、设备索引越界、hiprtc 编译失败、
//! 模型缺失/架构不支持/张量形状不符均为显式启动错误（`ErrorCode::BackendUnavailable`
//! 或 `ErrorCode::RequestInvalid`），不回退其他后端。

#![cfg(feature = "hip")]

pub mod factory;
pub mod kernels_hip;

pub use factory::{register_core, register_global, HipBackendFactory};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gsc_decision_core::config::device::{
    CPU_BENCH_ATTENTION_SHAPE, CPU_BENCH_GEMM_SHAPE, CPU_BENCH_REPEAT, CPU_BENCH_SEED,
    CPU_BENCH_WARMUP,
};
use gsc_decision_core::config::{DeviceBackend, DeviceProbe, DeviceRegistry, ProbeCandidate};
use gsc_decision_core::encoder::StateEncoder;
use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::graph::{forward, ModelConfig, WeightSource};
use gsc_decision_core::kernels::{DType, KernelBackend};
use hiprc::hip::result::HipError;
use hiprc::hip::{
    HipContext, HipFunction, HipModule, HipSlice, HipStream, LaunchConfig, PushKernelArg,
};
use hiprc::hipblaslt::result::HipblasLtError;
use hiprc::hipblaslt::{HipBlasLt, Matmul, MatmulConfig};
use hiprc::hiprtc::safe::CompileError;
use parking_lot::Mutex;
use safetensors::tensor::TensorView;
use safetensors::{Dtype as SafeDtype, SafeTensors};
use tokenizers::tokenizer::{
    PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams,
    TruncationStrategy,
};

/// 后端名称（`DECISION_ENCODER_BACKEND=hip`、`/info config.encoder_backend`）。
pub const HIP_BACKEND_NAME: &str = "hip";

/// HIP 探针名称（日志用）。
pub const HIP_PROBE_NAME: &str = "hip";

/// 默认 feature_dim（与 `gsc_decision_core::config::DEFAULT_FEATURE_DIM` 一致）。
pub const DEFAULT_FEATURE_DIM: usize = 768;

/// hiprtc 编译选项：显式 C++17（内核源码使用 `__device__` inline 与重载）。
const HIPRTC_OPTIONS: [&str; 1] = ["-std=c++17"];

fn backend_unavailable(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn hip_error(context: &str, error: HipError) -> GscDecisionError {
    backend_unavailable(format!("HIP {context} failed: {error}"))
}

fn hiprtc_error(error: CompileError) -> GscDecisionError {
    backend_unavailable(format!("hiprtc compilation failed: {error}"))
}

fn hipblaslt_error(context: &str, error: HipblasLtError) -> GscDecisionError {
    backend_unavailable(format!("hipBLASLt {context} failed: {error}"))
}

// ────────────────────────────────────────────────────────────────────────────
// 运行期库探测与设备枚举
// ────────────────────────────────────────────────────────────────────────────

/// 检查 HIP 运行库、hiprtc 与（可选）hiplBLASLt 是否可动态加载；不可用时返回原因。
///
/// 只调用 hiprc `sys::is_lib_present`（运行期 dlopen），不触发 panic 的 `lib()`。
pub fn hip_libraries_status(require_hipblaslt: bool) -> Result<(), String> {
    // SAFETY: is_lib_present 只尝试 dlopen 候选库并返回 bool，不调用任何符号。
    let hip_ok = unsafe { hiprc::hip::sys::is_lib_present() };
    if !hip_ok {
        return Err("HIP runtime library (libamdhip64) is not loadable".to_string());
    }
    let rtc_ok = unsafe { hiprc::hiprtc::sys::is_lib_present() };
    if !rtc_ok {
        return Err("hiprtc library (libhiprtc) is not loadable".to_string());
    }
    if require_hipblaslt {
        let blas_ok = unsafe { hiprc::hipblaslt::sys::is_lib_present() };
        if !blas_ok {
            return Err("hipBLASLt library (libhipblaslt) is not loadable".to_string());
        }
    }
    Ok(())
}

/// HIP 运行期可用设备计数；失败返回原因（不 panic）。
pub(crate) fn count_devices() -> Result<i32, String> {
    hip_libraries_status(false)?;
    let count = HipContext::device_count().map_err(|error| error.to_string())?;
    if count <= 0 {
        return Err("no AMD HIP devices found".to_string());
    }
    Ok(count)
}

/// 打开指定索引的 HIP 上下文；索引越界或初始化失败返回显式错误。
pub(crate) fn open_context(index: usize) -> Result<Arc<HipContext>, GscDecisionError> {
    let count = count_devices()
        .map_err(|reason| backend_unavailable(format!("HIP is not available: {reason}")))?;
    if index >= count as usize {
        return Err(backend_unavailable(format!(
            "HIP device index {index} is out of range: only {count} AMD device(s) available"
        )));
    }
    HipContext::new(index).map_err(|error| hip_error("context creation", error))
}

// ────────────────────────────────────────────────────────────────────────────
// 配置
// ────────────────────────────────────────────────────────────────────────────

/// HIP 后端构造配置。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct HipBackendConfig {
    /// 设备索引（默认 0）。
    pub device_index: usize,
    /// GEMM 是否显式走 hipBLASLt（默认 `false`，用自研 tiled kernel；不静默切换，
    /// REQ-KERNEL-STACK-5-AC06）。
    pub use_hipblaslt: bool,
}

impl HipBackendConfig {
    /// 显式设备索引配置。
    pub fn with_device_index(mut self, index: usize) -> Self {
        self.device_index = index;
        self
    }

    /// 显式开启/关闭 hipBLASLt GEMM。
    pub fn with_hipblaslt(mut self, enabled: bool) -> Self {
        self.use_hipblaslt = enabled;
        self
    }
}

// ────────────────────────────────────────────────────────────────────────────
// HipEncoderBackend
// ────────────────────────────────────────────────────────────────────────────

/// 已加载的 HIP 内核模块与函数表。
struct HipKernels {
    /// 持有模块以延长所有函数生命周期。
    _module: Arc<HipModule>,
    gemm: HipFunction,
    linear: HipFunction,
    bilinear: HipFunction,
    embedding: HipFunction,
    softmax_rows: HipFunction,
    sigmoid: HipFunction,
    layer_norm: HipFunction,
    rms_norm: HipFunction,
    gelu: HipFunction,
    gelu_tanh: HipFunction,
    silu: HipFunction,
    swiglu: HipFunction,
    geglu: HipFunction,
    rope: HipFunction,
    attention: HipFunction,
    masked_mean_pool: HipFunction,
    project_features: HipFunction,
    residual_add: HipFunction,
}

/// 可变的 HIP 执行状态（同一时间只允许一个线程在 GPU 上提交/回收，保证独占
/// worker 语义；REQ-ENC-BACKENDS-4-AC01）。
struct HipRuntime {
    ctx: Arc<HipContext>,
    stream: Arc<HipStream>,
    kernels: HipKernels,
    hipblaslt: Option<HipBlasLt>,
}

/// ROCm/HIP 自研内核后端（实现 [`KernelBackend`]，REQ-ENC-BACKENDS-4-AC07 /
/// REQ-KERNEL-STACK-5-AC06）。
///
/// 构造时完成：HIP 库探测 → 上下文/流初始化 → hiprtc 运行期编译内嵌内核源码为
/// hsaco → 加载模块与全部 `extern "C"` 函数 → 可选 hipBLASLt 句柄。任一步失败
/// 返回启动错误（fail-closed，不回退 CPU）。
pub struct HipEncoderBackend {
    runtime: Mutex<HipRuntime>,
    supports_hipblaslt: bool,
}

impl std::fmt::Debug for HipEncoderBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipEncoderBackend")
            .field("supports_hipblaslt", &self.supports_hipblaslt)
            .finish_non_exhaustive()
    }
}

impl HipEncoderBackend {
    /// 以配置构造后端；所有失败均为启动错误。
    pub fn new(config: HipBackendConfig) -> Result<Self, GscDecisionError> {
        let ctx = open_context(config.device_index)?;
        let stream = ctx.default_stream();
        let code =
            hiprc::hiprtc::compile_for_device(&ctx, kernels_hip::KERNEL_SOURCE, &HIPRTC_OPTIONS)
                .map_err(hiprtc_error)?;
        let module = ctx
            .load_module(code)
            .map_err(|error| hip_error("module load", error))?;
        let kernels = load_kernels(&module)?;
        let hipblaslt = if config.use_hipblaslt {
            if let Err(reason) = hip_libraries_status(true) {
                return Err(backend_unavailable(format!(
                    "hipBLASLt requested but unavailable: {reason}"
                )));
            }
            let handle = HipBlasLt::new(stream.clone())
                .map_err(|error| hipblaslt_error("handle creation", error))?;
            Some(handle)
        } else {
            None
        };
        Ok(Self {
            runtime: Mutex::new(HipRuntime {
                ctx,
                stream,
                kernels,
                hipblaslt,
            }),
            supports_hipblaslt: config.use_hipblaslt,
        })
    }

    /// 以默认配置（设备 0、自研 GEMM 内核）构造。
    pub fn from_default() -> Result<Self, GscDecisionError> {
        Self::new(HipBackendConfig::default())
    }

    /// 设备索引（由上下文确定）。
    pub fn device_index(&self) -> usize {
        self.runtime.lock().ctx.ordinal()
    }

    /// 是否显式启用 hipBLASLt。
    pub fn uses_hipblaslt(&self) -> bool {
        self.supports_hipblaslt
    }

    /// 收集当前已加载内核的符号名（自检用；与 [`kernels_hip::KERNEL_NAMES`] 一致）。
    pub fn kernel_symbols() -> &'static [&'static str] {
        &kernels_hip::KERNEL_NAMES
    }

    fn lock(&self) -> parking_lot::MutexGuard<'_, HipRuntime> {
        self.runtime.lock()
    }
}

fn load_kernels(module: &Arc<HipModule>) -> Result<HipKernels, GscDecisionError> {
    let load = |name: &str| -> Result<HipFunction, GscDecisionError> {
        module
            .load_function(name)
            .map_err(|error| hip_error(&format!("load kernel {name}"), error))
    };
    Ok(HipKernels {
        _module: module.clone(),
        gemm: load("gemm_f32")?,
        linear: load("linear_f32")?,
        bilinear: load("bilinear_f32")?,
        embedding: load("embedding_f32")?,
        softmax_rows: load("softmax_rows_f32")?,
        sigmoid: load("sigmoid_f32")?,
        layer_norm: load("layer_norm_f32")?,
        rms_norm: load("rms_norm_f32")?,
        gelu: load("gelu_f32")?,
        gelu_tanh: load("gelu_tanh_f32")?,
        silu: load("silu_f32")?,
        swiglu: load("swiglu_f32")?,
        geglu: load("geglu_f32")?,
        rope: load("rope_f32")?,
        attention: load("attention_f32")?,
        masked_mean_pool: load("masked_mean_pool_f32")?,
        project_features: load("project_features_f32")?,
        residual_add: load("residual_add_f32")?,
    })
}

/// 把 host 数据拷入设备；空切片返回合法的零长度设备缓冲（避免 null 指针参数）。
fn htod(runtime: &HipRuntime, data: &[f32]) -> Result<HipSlice<f32>, GscDecisionError> {
    if data.is_empty() {
        runtime
            .stream
            .null::<f32>()
            .map_err(|error| hip_error("allocate empty device buffer", error))
    } else {
        runtime
            .stream
            .clone_htod(data)
            .map_err(|error| hip_error("host-to-device copy", error))
    }
}

/// 从设备拷回 host 数据并同步流。
fn dtoh(runtime: &HipRuntime, slice: &HipSlice<f32>) -> Result<Vec<f32>, GscDecisionError> {
    runtime
        .stream
        .synchronize()
        .map_err(|error| hip_error("stream synchronize", error))?;
    let out = runtime
        .stream
        .clone_dtoh(slice)
        .map_err(|error| hip_error("device-to-host copy", error))?;
    runtime
        .ctx
        .check_err()
        .map_err(|error| hip_error("deferred error", error))?;
    Ok(out)
}

/// 按 256 线程块计算一维 grid（至少 1 块，避免 launch 0 块）。
fn grid_1d(total: usize) -> u32 {
    total.max(1).div_ceil(256) as u32
}

/// 一维 grid + 256 线程/块启动配置（保证 blockDim.x 为 2 的幂以适配块内规约）。
fn config_1d(total: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (grid_1d(total), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn check_2d(
    name: &str,
    rows: usize,
    cols: usize,
    actual_len: usize,
) -> Result<usize, GscDecisionError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| request_invalid(format!("{name}: dimension overflow ({rows} x {cols})")))?;
    if actual_len != expected {
        return Err(request_invalid(format!(
            "{name}: expected {expected} elements ({rows} x {cols}), got {actual_len}"
        )));
    }
    Ok(expected)
}

fn check_vector(name: &str, expected: usize, actual: usize) -> Result<(), GscDecisionError> {
    if expected != actual {
        return Err(request_invalid(format!(
            "{name}: expected {expected} elements, got {actual}"
        )));
    }
    Ok(())
}

fn check_eps(name: &str, eps: f32) -> Result<(), GscDecisionError> {
    if !(eps.is_finite() && eps > 0.0) {
        return Err(request_invalid(format!(
            "{name}: eps must be positive finite, got {eps}"
        )));
    }
    Ok(())
}

impl KernelBackend for HipEncoderBackend {
    fn name(&self) -> &str {
        HIP_BACKEND_NAME
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        // 权重加载层把 f16/bf16/f64 统一提升为 f32，设备计算与输出均为 f32
        // （REQ-GPU-PRECISION-2-AC01：与 torch bf16/fp16 容差 1e-3、fp32 1e-5）。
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
        let c_len = m
            .checked_mul(n)
            .ok_or_else(|| request_invalid("matmul C: dimension overflow"))?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(vec![0.0f32; c_len]);
        }
        let runtime = self.lock();
        if let Some(blas) = runtime.hipblaslt.as_ref() {
            return matmul_hipblaslt(&runtime.stream, blas, a, m, k, b, n);
        }
        let a_dev = htod(&runtime, a)?;
        let b_dev = htod(&runtime, b)?;
        let mut c_dev = runtime
            .stream
            .alloc_zeros::<f32>(c_len)
            .map_err(|error| hip_error("allocate matmul output", error))?;
        let (m_i, k_i, n_i) = (
            i32::try_from(m).map_err(|_| request_invalid("matmul M overflow"))?,
            i32::try_from(k).map_err(|_| request_invalid("matmul K overflow"))?,
            i32::try_from(n).map_err(|_| request_invalid("matmul N overflow"))?,
        );
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: 内核参数顺序/类型与 kernels_hip::gemm_f32 签名一致；切片长度已校验。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.gemm)
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(&mut c_dev)
                .arg(&m_i)
                .arg(&k_i)
                .arg(&n_i)
                .launch(cfg)
                .map_err(|error| hip_error("gemm launch", error))?
        };
        dtoh(&runtime, &c_dev)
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
        check_2d("linear x", rows, in_dim, x.len())?;
        check_2d("linear weight", out_dim, in_dim, weight.len())?;
        if let Some(b) = bias {
            check_vector("linear bias", out_dim, b.len())?;
        }
        if out_dim == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        let runtime = self.lock();
        let x_dev = htod(&runtime, x)?;
        let w_dev = htod(&runtime, weight)?;
        let bias_dev = match bias {
            Some(b) => htod(&runtime, b)?,
            None => runtime
                .stream
                .null::<f32>()
                .map_err(|error| hip_error("allocate empty bias buffer", error))?,
        };
        let total = rows
            .checked_mul(out_dim)
            .ok_or_else(|| request_invalid("linear output: dimension overflow"))?;
        let mut out_dev = runtime
            .stream
            .alloc_zeros::<f32>(total)
            .map_err(|error| hip_error("allocate linear output", error))?;
        let (rows_i, in_i, out_i, has_bias_i) = (
            i32::try_from(rows).map_err(|_| request_invalid("linear rows overflow"))?,
            i32::try_from(in_dim).map_err(|_| request_invalid("linear in_dim overflow"))?,
            i32::try_from(out_dim).map_err(|_| request_invalid("linear out_dim overflow"))?,
            i32::from(bias.is_some()),
        );
        let cfg = config_1d(total);
        // SAFETY: 参数顺序/类型与 kernels_hip::linear_f32 一致；形状与长度已校验。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.linear)
                .arg(&x_dev)
                .arg(&w_dev)
                .arg(&bias_dev)
                .arg(&mut out_dev)
                .arg(&rows_i)
                .arg(&in_i)
                .arg(&out_i)
                .arg(&has_bias_i)
                .launch(cfg)
                .map_err(|error| hip_error("linear launch", error))?
        };
        dtoh(&runtime, &out_dev)
    }

    fn bilinear(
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
            return Err(request_invalid(format!(
                "bilinear scale must be finite, got {scale}"
            )));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let runtime = self.lock();
        let a_dev = htod(&runtime, a)?;
        let b_dev = htod(&runtime, b)?;
        let mut out_dev = runtime
            .stream
            .alloc_zeros::<f32>(k)
            .map_err(|error| hip_error("allocate bilinear output", error))?;
        let (k_i, dim_i) = (
            i32::try_from(k).map_err(|_| request_invalid("bilinear k overflow"))?,
            i32::try_from(dim).map_err(|_| request_invalid("bilinear dim overflow"))?,
        );
        let cfg = config_1d(k);
        // SAFETY: 参数顺序/类型与 kernels_hip::bilinear_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.bilinear)
                .arg(&a_dev)
                .arg(&b_dev)
                .arg(&mut out_dev)
                .arg(&k_i)
                .arg(&dim_i)
                .arg(&scale)
                .launch(cfg)
                .map_err(|error| hip_error("bilinear launch", error))?
        };
        dtoh(&runtime, &out_dev)
    }

    fn embedding(
        &self,
        table: &[f32],
        dim: usize,
        index: u32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        if dim == 0 {
            return Err(request_invalid("embedding: dim must be > 0"));
        }
        if !table.len().is_multiple_of(dim) {
            return Err(request_invalid(format!(
                "embedding table length {} is not divisible by dim {dim}",
                table.len()
            )));
        }
        let vocab = table.len() / dim;
        let idx = index as usize;
        if idx >= vocab {
            return Err(request_invalid(format!(
                "embedding index {index} out of range for vocab size {vocab}"
            )));
        }
        let runtime = self.lock();
        let table_dev = htod(&runtime, table)?;
        let mut out_dev = runtime
            .stream
            .alloc_zeros::<f32>(dim)
            .map_err(|error| hip_error("allocate embedding output", error))?;
        let (dim_i, idx_i) = (
            i32::try_from(dim).map_err(|_| request_invalid("embedding dim overflow"))?,
            i32::try_from(idx).map_err(|_| request_invalid("embedding index overflow"))?,
        );
        let cfg = config_1d(dim);
        // SAFETY: 参数顺序/类型与 kernels_hip::embedding_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.embedding)
                .arg(&table_dev)
                .arg(&mut out_dev)
                .arg(&dim_i)
                .arg(&idx_i)
                .launch(cfg)
                .map_err(|error| hip_error("embedding launch", error))?
        };
        dtoh(&runtime, &out_dev)
    }

    fn softmax_rows(&self, x: &mut [f32], rows: usize, cols: usize) {
        let expected = rows
            .checked_mul(cols)
            .expect("softmax_rows: dimension overflow");
        assert_eq!(
            x.len(),
            expected,
            "softmax_rows: x length must equal rows * cols"
        );
        if rows == 0 || cols == 0 {
            return;
        }
        let runtime = self.lock();
        let input: &[f32] = x;
        let mut dev = runtime
            .stream
            .clone_htod(input)
            .expect("HIP softmax_rows: upload input");
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: 参数顺序/类型与 kernels_hip::softmax_rows_f32 一致；每行一块。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.softmax_rows)
                .arg(&mut dev)
                .arg(&rows_i)
                .arg(&cols_i)
                .launch(cfg)
                .expect("HIP softmax_rows: launch")
        };
        let out = dtoh(&runtime, &dev).expect("HIP softmax_rows: download output");
        x.copy_from_slice(&out);
    }

    fn sigmoid_inplace(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let runtime = self.lock();
        let input: &[f32] = x;
        let mut dev = runtime
            .stream
            .clone_htod(input)
            .expect("HIP sigmoid_inplace: upload input");
        let n = x.len() as i32;
        let cfg = config_1d(x.len());
        // SAFETY: 参数顺序/类型与 kernels_hip::sigmoid_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.sigmoid)
                .arg(&mut dev)
                .arg(&n)
                .launch(cfg)
                .expect("HIP sigmoid_inplace: launch")
        };
        let out = dtoh(&runtime, &dev).expect("HIP sigmoid_inplace: download output");
        x.copy_from_slice(&out);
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
        check_2d("layer_norm x", rows, dim, x.len())?;
        check_vector("layer_norm weight", dim, weight.len())?;
        check_vector("layer_norm bias", dim, bias.len())?;
        check_eps("layer_norm", eps)?;
        if dim == 0 || rows == 0 {
            return Ok(());
        }
        let runtime = self.lock();
        let mut x_dev = htod(&runtime, x)?;
        let w_dev = htod(&runtime, weight)?;
        let b_dev = htod(&runtime, bias)?;
        let (rows_i, dim_i) = (
            i32::try_from(rows).map_err(|_| request_invalid("layer_norm rows overflow"))?,
            i32::try_from(dim).map_err(|_| request_invalid("layer_norm dim overflow"))?,
        );
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: 参数顺序/类型与 kernels_hip::layer_norm_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.layer_norm)
                .arg(&mut x_dev)
                .arg(&w_dev)
                .arg(&b_dev)
                .arg(&rows_i)
                .arg(&dim_i)
                .arg(&eps)
                .launch(cfg)
                .map_err(|error| hip_error("layer_norm launch", error))?
        };
        let out = dtoh(&runtime, &x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn rms_norm(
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
        if dim == 0 || rows == 0 {
            return Ok(());
        }
        let runtime = self.lock();
        let mut x_dev = htod(&runtime, x)?;
        let w_dev = htod(&runtime, weight)?;
        let (rows_i, dim_i) = (
            i32::try_from(rows).map_err(|_| request_invalid("rms_norm rows overflow"))?,
            i32::try_from(dim).map_err(|_| request_invalid("rms_norm dim overflow"))?,
        );
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: 参数顺序/类型与 kernels_hip::rms_norm_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.rms_norm)
                .arg(&mut x_dev)
                .arg(&w_dev)
                .arg(&rows_i)
                .arg(&dim_i)
                .arg(&eps)
                .launch(cfg)
                .map_err(|error| hip_error("rms_norm launch", error))?
        };
        let out = dtoh(&runtime, &x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    fn gelu(&self, x: &mut [f32]) {
        unary_device_op(self, x, UnaryOp::Gelu);
    }

    fn gelu_tanh(&self, x: &mut [f32]) {
        unary_device_op(self, x, UnaryOp::GeluTanh);
    }

    fn silu(&self, x: &mut [f32]) {
        unary_device_op(self, x, UnaryOp::Silu);
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("swiglu up", gate.len(), up.len())?;
        if gate.is_empty() {
            return Ok(());
        }
        let runtime = self.lock();
        let mut gate_dev = htod(&runtime, gate)?;
        let up_dev = htod(&runtime, up)?;
        let n = i32::try_from(gate.len()).map_err(|_| request_invalid("swiglu len overflow"))?;
        let cfg = config_1d(gate.len());
        // SAFETY: 参数顺序/类型与 kernels_hip::swiglu_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.swiglu)
                .arg(&mut gate_dev)
                .arg(&up_dev)
                .arg(&n)
                .launch(cfg)
                .map_err(|error| hip_error("swiglu launch", error))?
        };
        let out = dtoh(&runtime, &gate_dev)?;
        gate.copy_from_slice(&out);
        Ok(())
    }

    fn geglu(
        &self,
        gate: &mut [f32],
        up: &[f32],
        tanh_approximate: bool,
    ) -> Result<(), GscDecisionError> {
        check_vector("geglu up", gate.len(), up.len())?;
        if gate.is_empty() {
            return Ok(());
        }
        let runtime = self.lock();
        let mut gate_dev = htod(&runtime, gate)?;
        let up_dev = htod(&runtime, up)?;
        let n = i32::try_from(gate.len()).map_err(|_| request_invalid("geglu len overflow"))?;
        let tanh_i = i32::from(tanh_approximate);
        let cfg = config_1d(gate.len());
        // SAFETY: 参数顺序/类型与 kernels_hip::geglu_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.geglu)
                .arg(&mut gate_dev)
                .arg(&up_dev)
                .arg(&n)
                .arg(&tanh_i)
                .launch(cfg)
                .map_err(|error| hip_error("geglu launch", error))?
        };
        let out = dtoh(&runtime, &gate_dev)?;
        gate.copy_from_slice(&out);
        Ok(())
    }

    fn rope(&self, x: &mut [f32], position: usize, num_heads: usize, head_dim: usize, theta: f32) {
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
        if x.is_empty() {
            return;
        }
        let runtime = self.lock();
        let input: &[f32] = x;
        let mut x_dev = runtime
            .stream
            .clone_htod(input)
            .expect("HIP rope: upload input");
        let position_i64 = position as i64;
        let (heads_i, dim_i) = (num_heads as i32, head_dim as i32);
        let total = num_heads * (head_dim / 2);
        let cfg = config_1d(total);
        // SAFETY: 参数顺序/类型与 kernels_hip::rope_f32 一致（long long position）。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.rope)
                .arg(&mut x_dev)
                .arg(&position_i64)
                .arg(&heads_i)
                .arg(&dim_i)
                .arg(&theta)
                .launch(cfg)
                .expect("HIP rope: launch")
        };
        let out = dtoh(&runtime, &x_dev).expect("HIP rope: download output");
        x.copy_from_slice(&out);
    }

    #[allow(clippy::too_many_arguments)]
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
        if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(request_invalid(
                "attention: num_heads, num_kv_heads and head_dim must be > 0",
            ));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(request_invalid(format!(
                "attention: num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
            )));
        }
        if causal && seq_q > seq_k {
            return Err(request_invalid(format!(
                "attention: causal mask requires seq_q <= seq_k, got {seq_q} > {seq_k}"
            )));
        }
        let q_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| request_invalid("attention: q stride overflow"))?;
        let kv_stride = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| request_invalid("attention: kv stride overflow"))?;
        check_2d("attention q", seq_q, q_stride, q.len())?;
        check_2d("attention k", seq_k, kv_stride, k.len())?;
        check_2d("attention v", seq_k, kv_stride, v.len())?;
        if !scale.is_finite() {
            return Err(request_invalid(format!(
                "attention: scale must be finite, got {scale}"
            )));
        }
        if seq_q == 0 || seq_k == 0 {
            return Ok(Vec::new());
        }
        if head_dim > 256 * 8 {
            return Err(request_invalid(format!(
                "attention: head_dim {head_dim} exceeds kernel limit 2048"
            )));
        }
        let runtime = self.lock();
        let q_dev = htod(&runtime, q)?;
        let k_dev = htod(&runtime, k)?;
        let v_dev = htod(&runtime, v)?;
        let out_len = seq_q
            .checked_mul(q_stride)
            .ok_or_else(|| request_invalid("attention: output overflow"))?;
        let mut out_dev = runtime
            .stream
            .alloc_zeros::<f32>(out_len)
            .map_err(|error| hip_error("allocate attention output", error))?;
        let (seq_q_i, seq_k_i) = (
            i32::try_from(seq_q).map_err(|_| request_invalid("attention seq_q overflow"))?,
            i32::try_from(seq_k).map_err(|_| request_invalid("attention seq_k overflow"))?,
        );
        let (heads_i, kv_heads_i) = (
            i32::try_from(num_heads).map_err(|_| request_invalid("attention heads overflow"))?,
            i32::try_from(num_kv_heads)
                .map_err(|_| request_invalid("attention kv heads overflow"))?,
        );
        let (head_dim_i, causal_i) = (
            i32::try_from(head_dim).map_err(|_| request_invalid("attention head_dim overflow"))?,
            i32::from(causal),
        );
        let cfg = LaunchConfig {
            grid_dim: (seq_q as u32, num_heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: 参数顺序/类型与 kernels_hip::attention_f32 一致；grid=(seq_q, heads)。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.attention)
                .arg(&q_dev)
                .arg(&k_dev)
                .arg(&v_dev)
                .arg(&mut out_dev)
                .arg(&seq_q_i)
                .arg(&seq_k_i)
                .arg(&heads_i)
                .arg(&kv_heads_i)
                .arg(&head_dim_i)
                .arg(&causal_i)
                .arg(&scale)
                .launch(cfg)
                .map_err(|error| hip_error("attention launch", error))?
        };
        dtoh(&runtime, &out_dev)
    }

    fn masked_mean_pool(
        &self,
        hidden: &[f32],
        seq: usize,
        hidden_size: usize,
        mask: Option<&[f32]>,
    ) -> Vec<f32> {
        let expected = seq
            .checked_mul(hidden_size)
            .expect("masked_mean_pool: dimension overflow");
        assert_eq!(
            hidden.len(),
            expected,
            "masked_mean_pool: hidden length must equal seq * hidden_size"
        );
        if let Some(m) = mask {
            assert_eq!(m.len(), seq, "masked_mean_pool: mask length must equal seq");
        }
        if hidden_size == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; hidden_size];
        if seq == 0 {
            return out;
        }
        let runtime = self.lock();
        let hidden_dev = htod(&runtime, hidden).expect("HIP masked_mean_pool: upload hidden");
        let mask_dev = match mask {
            Some(m) => htod(&runtime, m).expect("HIP masked_mean_pool: upload mask"),
            None => runtime
                .stream
                .null::<f32>()
                .expect("HIP masked_mean_pool: empty mask buffer"),
        };
        let mut out_dev = runtime
            .stream
            .alloc_zeros::<f32>(hidden_size)
            .expect("HIP masked_mean_pool: allocate output");
        let (seq_i, hidden_i) = (seq as i32, hidden_size as i32);
        let has_mask_i = i32::from(mask.is_some());
        let cfg = config_1d(hidden_size);
        // SAFETY: 参数顺序/类型与 kernels_hip::masked_mean_pool_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.masked_mean_pool)
                .arg(&hidden_dev)
                .arg(&mask_dev)
                .arg(&mut out_dev)
                .arg(&seq_i)
                .arg(&hidden_i)
                .arg(&has_mask_i)
                .launch(cfg)
                .expect("HIP masked_mean_pool: launch")
        };
        let result = dtoh(&runtime, &out_dev).expect("HIP masked_mean_pool: download output");
        out.copy_from_slice(&result);
        out
    }

    fn project_features(&self, hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
        assert_eq!(
            hidden.len(),
            hidden_dim,
            "project_features: hidden length must equal hidden_dim"
        );
        if feature_dim == 0 {
            return Vec::new();
        }
        let runtime = self.lock();
        let hidden_dev = htod(&runtime, hidden).expect("HIP project_features: upload hidden");
        let mut out_dev = runtime
            .stream
            .alloc_zeros::<f32>(feature_dim)
            .expect("HIP project_features: allocate output");
        let (hidden_i, feature_i) = (hidden_dim as i32, feature_dim as i32);
        let cfg = config_1d(feature_dim);
        // SAFETY: 参数顺序/类型与 kernels_hip::project_features_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.project_features)
                .arg(&hidden_dev)
                .arg(&mut out_dev)
                .arg(&hidden_i)
                .arg(&feature_i)
                .launch(cfg)
                .expect("HIP project_features: launch")
        };
        dtoh(&runtime, &out_dev).expect("HIP project_features: download output")
    }

    fn residual_add(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("residual_add residual", x.len(), residual.len())?;
        if x.is_empty() {
            return Ok(());
        }
        let runtime = self.lock();
        let mut x_dev = htod(&runtime, x)?;
        let r_dev = htod(&runtime, residual)?;
        let n = i32::try_from(x.len()).map_err(|_| request_invalid("residual_add len overflow"))?;
        let cfg = config_1d(x.len());
        // SAFETY: 参数顺序/类型与 kernels_hip::residual_add_f32 一致。
        unsafe {
            runtime
                .stream
                .launch_builder(&runtime.kernels.residual_add)
                .arg(&mut x_dev)
                .arg(&r_dev)
                .arg(&n)
                .launch(cfg)
                .map_err(|error| hip_error("residual_add launch", error))?
        };
        let out = dtoh(&runtime, &x_dev)?;
        x.copy_from_slice(&out);
        Ok(())
    }
}

/// 一元逐元素激活类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnaryOp {
    Gelu,
    GeluTanh,
    Silu,
}

/// 一元逐元素激活（gelu/gelu_tanh/silu）公共设备往返。
fn unary_device_op(backend: &HipEncoderBackend, x: &mut [f32], op: UnaryOp) {
    if x.is_empty() {
        return;
    }
    let runtime = backend.lock();
    let input: &[f32] = x;
    let mut dev = runtime
        .stream
        .clone_htod(input)
        .expect("HIP unary op: upload input");
    let n = x.len() as i32;
    let cfg = config_1d(x.len());
    let function = match op {
        UnaryOp::Gelu => &runtime.kernels.gelu,
        UnaryOp::GeluTanh => &runtime.kernels.gelu_tanh,
        UnaryOp::Silu => &runtime.kernels.silu,
    };
    // SAFETY: 内核参数为 (float*, int)，与 kernels_hip 的 gelu_f32/gelu_tanh_f32/silu_f32 一致。
    unsafe {
        runtime
            .stream
            .launch_builder(function)
            .arg(&mut dev)
            .arg(&n)
            .launch(cfg)
            .expect("HIP unary op: launch")
    };
    let out = dtoh(&runtime, &dev).expect("HIP unary op: download output");
    x.copy_from_slice(&out);
}

/// 显式 hipBLASLt GEMM：行主序 `C[m, n] = A[m, k] * B[k, n]`，按列主序转置视图
/// 映射（hipBLASLt 列主序；`C_col = B_col * A_col`，即 `(B^T * A^T)^T`）。
fn matmul_hipblaslt(
    stream: &Arc<HipStream>,
    blas: &HipBlasLt,
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    let a_dev = stream
        .clone_htod(a)
        .map_err(|error| hip_error("hipBLASLt upload A", error))?;
    let b_dev = stream
        .clone_htod(b)
        .map_err(|error| hip_error("hipBLASLt upload B", error))?;
    let mut c_dev = stream
        .alloc_zeros::<f32>(m * n)
        .map_err(|error| hip_error("hipBLASLt allocate C", error))?;
    // 行主序缓冲按列主序视图映射：row-major A[m,k] = col-major A^T[k,m]（lda=k），
    // row-major B[k,n] = col-major B^T[n,k]（ldb=n）。列主序下 C^T[n,m] = B^T[n,k] *
    // A^T[k,m]，即 hipBLASLt 的 (m,n,k) = (n,m,k)，A 传 B 缓冲、B 传 A 缓冲，
    // C 为 n×m 列主序，与行主序 C[m,n] 逐元素一致。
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
    // SAFETY: 缓冲长度与上述列主序布局一致（b_dev: k*n，a_dev: m*k，c_dev: m*n）；
    // 数值与 CPU 参考 GEMM 的等价性需在真实 ROCm 设备上对拍验证。
    unsafe {
        blas.matmul(
            cfg,
            &b_dev,
            &a_dev,
            &mut c_dev,
            None::<&HipSlice<f32>>,
            None,
        )
        .map_err(|error| hipblaslt_error("matmul", error))?;
    }
    stream
        .synchronize()
        .map_err(|error| hip_error("hipBLASLt synchronize", error))?;
    stream
        .clone_dtoh(&c_dev)
        .map_err(|error| hip_error("hipBLASLt download C", error))
}

// ────────────────────────────────────────────────────────────────────────────
// 模型权重加载（HF 目录：config.json + tokenizer.json + *.safetensors）
// ────────────────────────────────────────────────────────────────────────────

/// 内存中的 f32 权重集（名字 → `[out, in]` 行主序 f32 数据）。
#[derive(Clone, Debug, Default)]
pub struct SafetensorsWeights {
    tensors: HashMap<String, Vec<f32>>,
}

impl SafetensorsWeights {
    /// 从 HF 模型目录读取所有 `*.safetensors`（缺失/非法/dtype 不支持为错误）。
    pub fn from_model_dir(dir: &Path) -> Result<Self, GscDecisionError> {
        if !dir.is_dir() {
            return Err(request_invalid(format!(
                "model directory does not exist: {}",
                dir.display()
            )));
        }
        let entries = std::fs::read_dir(dir).map_err(|error| {
            request_invalid(format!(
                "cannot list model directory {}: {error}",
                dir.display()
            ))
        })?;
        let mut files: Vec<PathBuf> = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| {
                request_invalid(format!(
                    "cannot read model directory entry in {}: {error}",
                    dir.display()
                ))
            })?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
                files.push(path);
            }
        }
        if files.is_empty() {
            return Err(request_invalid(format!(
                "model directory {} has no *.safetensors files",
                dir.display()
            )));
        }
        files.sort();
        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        for path in files {
            let bytes = std::fs::read(&path).map_err(|error| {
                request_invalid(format!(
                    "cannot read safetensors file {}: {error}",
                    path.display()
                ))
            })?;
            let safe = SafeTensors::deserialize(&bytes).map_err(|error| {
                request_invalid(format!(
                    "invalid safetensors file {}: {error}",
                    path.display()
                ))
            })?;
            for name in safe.names() {
                let view = safe.tensor(name).map_err(|error| {
                    request_invalid(format!(
                        "safetensors tensor {name:?} in {}: {error}",
                        path.display()
                    ))
                })?;
                let values = tensor_view_to_f32(&view)?;
                let expected = view
                    .shape()
                    .iter()
                    .copied()
                    .try_fold(1usize, |acc, dim| acc.checked_mul(dim))
                    .ok_or_else(|| request_invalid(format!("tensor {name:?} shape overflows")))?;
                if expected != values.len() {
                    return Err(request_invalid(format!(
                        "tensor {name:?} declares {expected} values in shape {:?}, got {}",
                        view.shape(),
                        values.len()
                    )));
                }
                tensors.insert(name.to_string(), values);
            }
        }
        Ok(Self { tensors })
    }

    /// 已加载张量数。
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// 全部张量名（排序）。
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensors.keys().cloned().collect();
        names.sort();
        names
    }
}

impl WeightSource for SafetensorsWeights {
    fn get(&self, name: &str) -> Option<&[f32]> {
        self.tensors.get(name).map(Vec::as_slice)
    }
}

fn tensor_view_to_f32(view: &TensorView<'_>) -> Result<Vec<f32>, GscDecisionError> {
    let bytes = view.data();
    match view.dtype() {
        SafeDtype::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(request_invalid(
                    "safetensors F32 tensor length is not a multiple of 4",
                ));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect())
        }
        SafeDtype::F64 => {
            if bytes.len() % 8 != 0 {
                return Err(request_invalid(
                    "safetensors F64 tensor length is not a multiple of 8",
                ));
            }
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| {
                    f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]) as f32
                })
                .collect())
        }
        SafeDtype::F16 => {
            if bytes.len() % 2 != 0 {
                return Err(request_invalid(
                    "safetensors F16 tensor length is not a multiple of 2",
                ));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect())
        }
        SafeDtype::BF16 => {
            if bytes.len() % 2 != 0 {
                return Err(request_invalid(
                    "safetensors BF16 tensor length is not a multiple of 2",
                ));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect())
        }
        other => Err(request_invalid(format!(
            "unsupported safetensors dtype {other:?} in model weights"
        ))),
    }
}

// ────────────────────────────────────────────────────────────────────────────
// HipStateEncoder
// ────────────────────────────────────────────────────────────────────────────

/// HIP 文本状态编码器（实现 [`StateEncoder`]；REQ-ENC-BACKENDS-4-AC07、
/// REQ-KERNEL-STACK-5-AC04、REQ-GPU-PRECISION-2）。
///
/// 加载 HF 模型目录 `config.json` + `tokenizer.json` + `*.safetensors`，
/// 前向经 `gsc_decision_core::kernels::graph::forward` 在 [`HipEncoderBackend`] 上执行；
/// masked mean pool + 固定投影到 `feature_dim`，输出恒为 CPU f32 `[batch, feature_dim]`。
pub struct HipStateEncoder {
    backend: Arc<HipEncoderBackend>,
    config: ModelConfig,
    weights: SafetensorsWeights,
    tokenizer: Tokenizer,
    feature_dim: usize,
    max_length: Option<usize>,
    causal: bool,
    pad_token: String,
    pad_id: u32,
}

impl std::fmt::Debug for HipStateEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipStateEncoder")
            .field("config", &self.config)
            .field("feature_dim", &self.feature_dim)
            .field("max_length", &self.max_length)
            .field("causal", &self.causal)
            .finish_non_exhaustive()
    }
}

impl HipStateEncoder {
    /// 从 HF 模型目录加载。缺失/架构不支持/形状不符/hiprtc 编译失败均为启动错误。
    ///
    /// `encoder_kind`：`"causal"`（`DECISION_ENCODER_KIND=causal`，因果 LM）或
    /// `"encoder"`（双向编码器）；其他值报错（不静默回退）。
    pub fn from_model_dir(
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        backend_config: HipBackendConfig,
    ) -> Result<Self, GscDecisionError> {
        if feature_dim == 0 {
            return Err(request_invalid("HipStateEncoder: feature_dim must be > 0"));
        }
        let causal = match encoder_kind.trim().to_ascii_lowercase().as_str() {
            "causal" => true,
            "encoder" => false,
            other => {
                return Err(request_invalid(format!(
                    "DECISION_ENCODER_KIND must be one of ('causal', 'encoder'), got '{other}'"
                )));
            }
        };
        let config_path = model_dir.join("config.json");
        let config_text = std::fs::read_to_string(&config_path).map_err(|error| {
            request_invalid(format!(
                "cannot read model config {}: {error}",
                config_path.display()
            ))
        })?;
        let config_json: serde_json::Value =
            serde_json::from_str(&config_text).map_err(|error| {
                request_invalid(format!(
                    "cannot parse model config {}: {error}",
                    config_path.display()
                ))
            })?;
        let config = ModelConfig::from_hf_json(&config_json)?;
        // encoder_kind 与架构注意力模式必须一致（fail-closed，不静默更换架构）。
        let is_encoder_only = config.arch == gsc_decision_core::kernels::Arch::Bert;
        if causal && is_encoder_only {
            return Err(request_invalid(format!(
                "DECISION_ENCODER_KIND=causal is incompatible with encoder-only architecture {:?}; \
                 use DECISION_ENCODER_KIND=encoder",
                config.arch
            )));
        }
        if !causal && !is_encoder_only {
            return Err(request_invalid(format!(
                "DECISION_ENCODER_KIND=encoder requires an encoder-only architecture (bert-like), \
                 got {:?}",
                config.arch
            )));
        }
        let weights = SafetensorsWeights::from_model_dir(model_dir)?;
        if weights.is_empty() {
            return Err(request_invalid(format!(
                "model directory {} has no safetensors tensors",
                model_dir.display()
            )));
        }
        let tokenizer_path = model_dir.join("tokenizer.json");
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            request_invalid(format!(
                "cannot load tokenizer {}: {error}",
                tokenizer_path.display()
            ))
        })?;
        // 参考实现：pad_token 为空时复用 eos（REQ-ENC-TEXT-2-AC01）。
        let pad_token = if let Some(params) = tokenizer.get_padding() {
            params.pad_token.clone()
        } else {
            const PAD_OR_EOS_CANDIDATES: [&str; 7] = [
                "[PAD]",
                "<pad>",
                "</s>",
                "<eos>",
                "<|endoftext|>",
                "<|eot_id|>",
                "[eos]",
            ];
            let found = PAD_OR_EOS_CANDIDATES
                .iter()
                .find(|name| tokenizer.token_to_id(name).is_some())
                .map(|name| (*name).to_string());
            match found {
                Some(token) => token,
                None => {
                    return Err(request_invalid(
                        "tokenizer.json has no pad token and no eos token to reuse as pad",
                    ));
                }
            }
        };
        let pad_id = tokenizer.token_to_id(&pad_token).ok_or_else(|| {
            request_invalid(format!(
                "tokenizer pad token {pad_token:?} is not present in the vocabulary"
            ))
        })?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id,
            pad_type_id: 0,
            pad_token: pad_token.clone(),
        }));
        if let Some(limit) = max_length {
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: limit,
                    strategy: TruncationStrategy::LongestFirst,
                    stride: 0,
                    ..Default::default()
                }))
                .map_err(|error| {
                    request_invalid(format!("cannot configure tokenizer truncation: {error}"))
                })?;
        } else {
            tokenizer.with_truncation(None).map_err(|error| {
                request_invalid(format!("cannot disable tokenizer truncation: {error}"))
            })?;
        }
        let backend = Arc::new(HipEncoderBackend::new(backend_config)?);
        Ok(Self {
            backend,
            config,
            weights,
            tokenizer,
            feature_dim,
            max_length,
            causal,
            pad_token,
            pad_id,
        })
    }

    /// 以默认 HIP 配置（设备 0、自研 GEMM）加载模型目录。
    pub fn load(
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
    ) -> Result<Self, GscDecisionError> {
        Self::from_model_dir(
            model_dir,
            feature_dim,
            encoder_kind,
            max_length,
            HipBackendConfig::default(),
        )
    }

    /// 底层 HIP 内核后端（供算子直接调用/测试）。
    pub fn backend(&self) -> &Arc<HipEncoderBackend> {
        &self.backend
    }

    /// 解析后的模型结构配置。
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// 加载的权重表。
    pub fn weights(&self) -> &SafetensorsWeights {
        &self.weights
    }

    /// 截断上限（`None` 表示不截断）。
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// 是否为因果（`true`）或双向（`false`）编码器模式。
    pub fn is_causal(&self) -> bool {
        self.causal
    }

    /// pad token 文本与 id。
    pub fn pad_token(&self) -> (&str, u32) {
        (&self.pad_token, self.pad_id)
    }

    /// 单条文本编码（CPU f32 `[feature_dim]`）。
    pub fn encode_one(&self, state: &str) -> Result<Vec<f32>, GscDecisionError> {
        let rows = self.encode(&[state.to_string()])?;
        rows.into_iter()
            .next()
            .ok_or_else(|| request_invalid("encoder produced no rows for one input"))
    }
}

impl StateEncoder for HipStateEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<&str> = states.iter().map(String::as_str).collect();
        let encodings = self
            .tokenizer
            .encode_batch(inputs, true)
            .map_err(|error| request_invalid(format!("tokenizer failed: {error}")))?;
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(states.len());
        for encoding in encodings {
            let ids = encoding.get_ids();
            if ids.is_empty() {
                return Err(request_invalid(
                    "tokenizer produced an empty token sequence",
                ));
            }
            let mask: Vec<f32> = encoding
                .get_attention_mask()
                .iter()
                .map(|value| *value as f32)
                .collect();
            if mask.len() != ids.len() {
                return Err(request_invalid(format!(
                    "tokenizer mask length {} does not match ids length {}",
                    mask.len(),
                    ids.len()
                )));
            }
            let hidden = forward(&self.config, &self.weights, ids, self.backend.as_ref())?;
            let seq = ids.len();
            let hidden_size = self.config.hidden_size;
            let pooled = self
                .backend
                .masked_mean_pool(&hidden, seq, hidden_size, Some(&mask));
            let projected = self
                .backend
                .project_features(&pooled, hidden_size, self.feature_dim);
            if projected.len() != self.feature_dim {
                return Err(request_invalid(format!(
                    "encoder projected {} features, expected {}",
                    projected.len(),
                    self.feature_dim
                )));
            }
            out.push(projected);
        }
        Ok(out)
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn name(&self) -> &str {
        "HipStateEncoder"
    }
}

// ────────────────────────────────────────────────────────────────────────────
// HipDeviceProbe
// ────────────────────────────────────────────────────────────────────────────

/// AMD/ROCm 设备探测与确定性微基准（REQ-GPU-DEVICE-1-AC01/AC02/AC03）。
///
/// `probe()` 仅在 HIP 库可加载且 `hipGetDeviceCount > 0` 时返回可用候选；
/// 否则返回单条带 `reason` 的失败候选（不 panic），供 auto 模式记录原因并跳过。
#[derive(Clone, Copy, Debug, Default)]
pub struct HipDeviceProbe;

impl HipDeviceProbe {
    /// 构造 probe（无状态）。
    pub fn new() -> Self {
        Self
    }

    /// GPU 指纹片段（型号/ROCm ABI/基准版本），供 `select_device` 缓存失效判断。
    pub fn gpu_fingerprint(&self) -> String {
        let mut parts = vec![
            format!("hiprc:{}", hiprc::ABI_NODE),
            format!("proto:{HIP_BACKEND_NAME}"),
            format!("bench:{CPU_BENCH_SEED:x}"),
        ];
        if let Ok(count) = count_devices() {
            for index in 0..count {
                let name = HipContext::new(index as usize)
                    .and_then(|ctx| ctx.device_name())
                    .unwrap_or_else(|_| format!("hip:{index}"));
                parts.push(format!("{index}:{name}"));
            }
        }
        parts.join("|")
    }
}

impl DeviceProbe for HipDeviceProbe {
    fn backend(&self) -> DeviceBackend {
        DeviceBackend::Hip
    }

    fn name(&self) -> &'static str {
        HIP_PROBE_NAME
    }

    fn probe(&self) -> Vec<ProbeCandidate> {
        if let Err(reason) = hip_libraries_status(false) {
            return vec![ProbeCandidate::failed(0, "hip:0", reason)];
        }
        match count_devices() {
            Ok(count) => (0..count as usize)
                .map(|index| {
                    let name = HipContext::new(index)
                        .and_then(|ctx| ctx.device_name())
                        .unwrap_or_else(|_| format!("hip:{index}"));
                    ProbeCandidate::available(index, name)
                })
                .collect(),
            Err(reason) => vec![ProbeCandidate::failed(0, "hip:0", reason)],
        }
    }

    fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        if let Some(reason) = &cand.reason {
            return Err(format!("{} is unavailable: {reason}", cand.name));
        }
        let config = HipBackendConfig {
            device_index: cand.index,
            use_hipblaslt: false,
        };
        let backend = HipEncoderBackend::new(config).map_err(|error| error.message)?;
        hip_benchmark_score(&backend)
    }
}

/// HIP 确定性微基准：与 CPU 探针同形状（`CPU_BENCH_GEMM_SHAPE` +
/// `CPU_BENCH_ATTENTION_SHAPE`）、同 warmup/repeat/seed，返回 FLOP/s 评分。
pub fn hip_benchmark_score(backend: &HipEncoderBackend) -> Result<f64, String> {
    let (m, k, n) = CPU_BENCH_GEMM_SHAPE;
    let (seq, dim) = CPU_BENCH_ATTENTION_SHAPE;
    let a = bench_matrix(m * k, CPU_BENCH_SEED ^ 0x11);
    let b = bench_matrix(k * n, CPU_BENCH_SEED ^ 0x22);
    let q = bench_matrix(seq * dim, CPU_BENCH_SEED ^ 0x33);
    let k_mat = bench_matrix(seq * dim, CPU_BENCH_SEED ^ 0x44);
    let v = bench_matrix(seq * dim, CPU_BENCH_SEED ^ 0x55);

    let run = |backend: &HipEncoderBackend| -> Result<f32, String> {
        let c = backend
            .matmul(&a, m, k, &b, n)
            .map_err(|error| error.message)?;
        let scale = 1.0 / (dim as f32).sqrt();
        let attn = backend
            .attention(&q, &k_mat, &v, seq, seq, 1, 1, dim, false, scale)
            .map_err(|error| error.message)?;
        Ok(c.iter().sum::<f32>() + attn.iter().sum::<f32>())
    };

    let mut checksum = 0.0f32;
    for _ in 0..CPU_BENCH_WARMUP {
        checksum += run(backend)?;
    }
    let start = std::time::Instant::now();
    for _ in 0..CPU_BENCH_REPEAT {
        checksum += run(backend)?;
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-12);
    let _ = std::hint::black_box(checksum);
    let flops = (2 * m * k * n) as f64 + (4 * seq * seq * dim) as f64;
    Ok(flops * CPU_BENCH_REPEAT as f64 / elapsed)
}

fn bench_matrix(len: usize, seed: u64) -> Vec<f32> {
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

// ────────────────────────────────────────────────────────────────────────────
// 注册入口
// ────────────────────────────────────────────────────────────────────────────

/// 单个编码器后端的注册项。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderBackendEntry {
    /// 后端名称（`DECISION_ENCODER_BACKEND` 取值，如 `"hip"`）。
    pub name: String,
    /// 后端是否可构造（驱动/库/设备齐备）。
    pub available: bool,
    /// 不可用原因（`available=false` 时必有值）。
    pub reason: Option<String>,
    /// 注册的 probe 名称（若该后端带设备 probe）。
    pub probe_name: Option<String>,
}

/// 编码器后端注册表（运行期按名称选择后端与设备 probe；REQ-ENC-BACKENDS-4-AC01）。
///
/// 本 crate 仅提供 HIP 成员注册；集成层（核心/服务装配）可持有本注册表并调用
/// [`register`]，再经 [`EncoderBackendRegistry::is_available`] 做显式后端可用性
/// 校验。设备选择使用 [`EncoderBackendRegistry::device_registry`] 传入
/// `select_device`。
pub struct EncoderBackendRegistry {
    entries: HashMap<String, EncoderBackendEntry>,
    device_registry: DeviceRegistry,
}

impl Default for EncoderBackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderBackendRegistry {
    /// 空注册表。
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            device_registry: DeviceRegistry::new(),
        }
    }

    /// 注册/覆盖一个后端条目。
    pub fn register_entry(&mut self, entry: EncoderBackendEntry) {
        self.entries.insert(entry.name.clone(), entry);
    }

    /// 注册设备 probe（供 `select_device` 使用）。
    pub fn register_probe(&mut self, probe: Box<dyn DeviceProbe>) {
        self.device_registry.register(probe);
    }

    /// 后端条目查询。
    pub fn entry(&self, name: &str) -> Option<&EncoderBackendEntry> {
        self.entries.get(name)
    }

    /// 后端是否可用（未注册视为不可用）。
    pub fn is_available(&self, name: &str) -> bool {
        self.entries.get(name).map(|e| e.available).unwrap_or(false)
    }

    /// 已注册的全部后端名（排序）。
    pub fn registered_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.entries.keys().cloned().collect();
        names.sort();
        names
    }

    /// 设备 probe 注册表（传给 `gsc_decision_core::config::select_device`）。
    pub fn device_registry(&self) -> &DeviceRegistry {
        &self.device_registry
    }
}

/// 注册 HIP 后端与设备 probe 到注册表（REQ-ENC-BACKENDS-4-AC01/AC02）。
///
/// 无 ROCm/无卡/hiprtc 不可用时仍注册条目并记录原因（`is_available("hip") ==
/// false`），显式选择 HIP 后端时由 [`HipEncoderBackend::new`] 返回启动错误，
/// 不回退其他后端（fail-closed）。
pub fn register(registry: &mut EncoderBackendRegistry) {
    let (available, reason) = match availability() {
        Ok(_count) => (true, None),
        Err(error) => (false, Some(error.message)),
    };
    registry.register_entry(EncoderBackendEntry {
        name: HIP_BACKEND_NAME.to_string(),
        available,
        reason,
        probe_name: Some(HIP_PROBE_NAME.to_string()),
    });
    registry.register_probe(create_probe());
}

/// 注册 HIP 设备 probe 到 `DeviceRegistry`（供设备探测/选择）。
pub fn register_device_probe(registry: &mut DeviceRegistry) {
    registry.register(create_probe());
}

/// 构造 HIP 设备 probe（`DeviceProbe` trait 对象）。
pub fn create_probe() -> Box<dyn DeviceProbe> {
    Box::new(HipDeviceProbe::new())
}

/// 探测 HIP 是否可用；可用返回 `Ok(device_count)`，否则返回带可操作提示的错误。
pub fn availability() -> Result<usize, GscDecisionError> {
    if let Err(reason) = hip_libraries_status(false) {
        return Err(backend_unavailable(format!(
            "HIP backend is unavailable: {reason}; install ROCm 6.4+ and set LD_LIBRARY_PATH \
             or HIPRC_ROCM_LIB_PATH"
        )));
    }
    let count = count_devices()
        .map_err(|reason| backend_unavailable(format!("HIP backend is unavailable: {reason}")))?;
    Ok(count as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_config_defaults_are_self_hosted_gemm() {
        let cfg = HipBackendConfig::default();
        assert_eq!(cfg.device_index, 0);
        assert!(!cfg.use_hipblaslt);
        let cfg = cfg.with_device_index(2).with_hipblaslt(true);
        assert_eq!(cfg.device_index, 2);
        assert!(cfg.use_hipblaslt);
        // 一维 launch grid 永不为 0 块。
        assert_eq!(grid_1d(0), 1);
        assert_eq!(grid_1d(1), 1);
        assert_eq!(grid_1d(256), 1);
        assert_eq!(grid_1d(257), 2);
    }

    #[test]
    fn probe_backend_and_name_match_spec() {
        let probe = HipDeviceProbe::new();
        assert_eq!(probe.backend(), DeviceBackend::Hip);
        assert_eq!(probe.name(), "hip");
        assert_eq!(create_probe().backend(), DeviceBackend::Hip);
    }

    #[test]
    fn probe_without_rocm_returns_failed_candidate_with_reason() {
        let probe = HipDeviceProbe::new();
        let candidates = probe.probe();
        assert!(
            !candidates.is_empty(),
            "probe must report at least one candidate"
        );
        assert_eq!(candidates[0].index, 0);
        if candidates.iter().all(|c| !c.is_available()) {
            for candidate in &candidates {
                let reason = candidate.reason.as_deref().unwrap_or("");
                assert!(!reason.is_empty(), "failed candidate must carry a reason");
            }
        }
    }

    #[test]
    fn probe_benchmark_rejects_failed_candidate_without_panicking() {
        let probe = HipDeviceProbe::new();
        let failed = ProbeCandidate::failed(0, "hip:0", "libamdhip64 not loadable");
        let error = probe
            .benchmark(&failed)
            .expect_err("failed candidate benchmark");
        assert!(
            error.contains("libamdhip64"),
            "reason should be surfaced: {error}"
        );
    }

    #[test]
    fn availability_reports_error_without_rocm() {
        // 无 ROCm 的测试环境：availability 必须是显式错误（不 panic、不静默 Ok）。
        match availability() {
            Ok(count) => assert!(count >= 1, "available HIP must report >= 1 device"),
            Err(error) => {
                assert_eq!(error.code, ErrorCode::BackendUnavailable);
                assert!(error.message.contains("HIP backend is unavailable"));
            }
        }
    }

    #[test]
    fn register_marks_hip_availability_and_adds_probe() {
        let mut registry = EncoderBackendRegistry::new();
        assert!(!registry.is_available("hip"));
        register(&mut registry);
        assert!(registry.entry("hip").is_some());
        assert_eq!(registry.registered_names(), vec!["hip".to_string()]);
        assert!(registry
            .device_registry()
            .probe_for(DeviceBackend::Hip)
            .is_some());
        let expected_available = count_devices().map(|count| count > 0).unwrap_or(false);
        assert_eq!(registry.is_available("hip"), expected_available);
        let entry = registry.entry("hip").expect("hip entry");
        if expected_available {
            assert!(entry.available);
            assert!(entry.reason.is_none());
        } else {
            assert!(!entry.available);
            assert!(entry
                .reason
                .as_deref()
                .unwrap_or("")
                .contains("HIP backend is unavailable"));
            // 显式构造不可用后端必须报错（fail-closed，不回退其他后端）。
            let error = HipEncoderBackend::from_default().expect_err("explicit hip must fail");
            assert_eq!(error.code, ErrorCode::BackendUnavailable);
        }
    }

    #[test]
    fn backend_construction_fails_closed_without_rocm() {
        if hip_libraries_status(false).is_err() {
            let error = HipEncoderBackend::from_default().expect_err("must fail closed");
            assert_eq!(error.code, ErrorCode::BackendUnavailable);
            assert!(error.message.contains("HIP"));
        }
    }

    #[test]
    fn out_of_range_device_index_is_explicit_error() {
        match count_devices() {
            Ok(count) => {
                let error = HipEncoderBackend::new(
                    HipBackendConfig::default().with_device_index(count as usize + 1),
                )
                .expect_err("out of range index");
                assert_eq!(error.code, ErrorCode::BackendUnavailable);
                assert!(error.message.contains("out of range"));
            }
            Err(_) => {
                let error =
                    HipEncoderBackend::new(HipBackendConfig::default().with_device_index(7))
                        .expect_err("no ROCm");
                assert_eq!(error.code, ErrorCode::BackendUnavailable);
            }
        }
    }

    #[test]
    fn kernel_source_contains_all_symbols() {
        for name in kernels_hip::KERNEL_NAMES {
            assert!(
                kernels_hip::KERNEL_SOURCE.contains(&format!("void {name}(")),
                "kernel source missing {name}"
            );
        }
        assert_eq!(HipEncoderBackend::kernel_symbols().len(), 18);
    }

    #[test]
    fn encoder_kind_validation_is_explicit() {
        // 不存在的目录也需先报 kind 校验错误（kind 在 IO 之前校验）。
        let dir =
            std::env::temp_dir().join(format!("gsc-hip-missing-model-{}", std::process::id()));
        let error = HipStateEncoder::load(&dir, 8, "bogus", Some(16))
            .expect_err("unknown encoder kind must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("DECISION_ENCODER_KIND"));
    }

    #[test]
    fn feature_dim_zero_is_rejected() {
        let error = HipStateEncoder::load(Path::new("/nonexistent"), 0, "causal", None)
            .expect_err("zero feature_dim must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("feature_dim"));
    }

    #[test]
    fn missing_model_dir_is_explicit_error() {
        let dir = std::env::temp_dir().join(format!("gsc-hip-missing-dir-{}", std::process::id()));
        let error = HipStateEncoder::load(&dir, 8, "causal", None)
            .expect_err("missing model dir must fail");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("config.json"));
    }

    #[test]
    fn tensor_view_f32_f16_bf16_decode_matches_values() {
        // 直接用字节构造：F32 [1.5, -2.0]，F16 1.5，BF16 1.5
        let f32_bytes: Vec<u8> = [1.5f32, -2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f32_view =
            TensorView::new(SafeDtype::F32, vec![2], f32_bytes.as_slice()).expect("view");
        let decoded = tensor_view_to_f32(&f32_view).expect("f32 decode");
        assert_eq!(decoded, vec![1.5f32, -2.0f32]);

        let f16_bytes: Vec<u8> = [half::f16::from_f32(1.5), half::f16::from_f32(-0.25)]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f16_view =
            TensorView::new(SafeDtype::F16, vec![2], f16_bytes.as_slice()).expect("view");
        let decoded = tensor_view_to_f32(&f16_view).expect("f16 decode");
        assert_eq!(decoded, vec![1.5f32, -0.25f32]);

        let bf16_bytes: Vec<u8> = [half::bf16::from_f32(2.0), half::bf16::from_f32(-1.0)]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_view =
            TensorView::new(SafeDtype::BF16, vec![2], bf16_bytes.as_slice()).expect("view");
        let decoded = tensor_view_to_f32(&bf16_view).expect("bf16 decode");
        assert_eq!(decoded, vec![2.0f32, -1.0f32]);
    }

    #[test]
    fn weight_source_lookup_and_shape_checks() {
        let mut tensors = HashMap::new();
        tensors.insert("w".to_string(), vec![1.0f32, 2.0, 3.0, 4.0]);
        let weights = SafetensorsWeights { tensors };
        assert_eq!(weights.len(), 1);
        assert!(!weights.is_empty());
        assert_eq!(weights.names(), vec!["w".to_string()]);
        assert_eq!(weights.get("w"), Some(&[1.0f32, 2.0, 3.0, 4.0][..]));
        assert_eq!(weights.get("missing"), None);
    }
}
