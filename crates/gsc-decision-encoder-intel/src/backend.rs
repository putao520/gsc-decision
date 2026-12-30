//! Intel Level Zero `KernelBackend` 实现（REQ-ENC-BACKENDS-4-AC09、REQ-KERNEL-STACK-5-AC08）。
//!
//! SPIR-V 内核直接复用 `oxicuda-levelzero` 0.5.5 公开生成器（`spirv::gemm_compute_shader`、
//! `unary_compute_shader`、`binary_compute_shader`、`reduce_compute_shader`、
//! `ext_math_compute_shader(ExtMathFn::Erf)`），并由本 crate 的 [`crate::l0`] `libloading`
//! Level Zero runtime 在 Intel GPU 上 launch。Attention 采用经 `oxicuda_levelzero::spirv::SpvModule`
//! 发射的自研融合 kernel（见 [`crate::spv_attention`]），原生支持 GQA 与 `seq_k - seq_q` 因果偏移。
//!
//! 关于 XMX：`oxicuda_levelzero::spirv_xmx` 生成的 kernel 使用 `GLCompute` + `Logical` +
//! `StorageBuffer`（DescriptorSet/Binding）ABI，Level Zero 无 descriptor-set 绑定接口且上游
//! `backend.rs` 本身也从未 dispatch 这些模块（仅单测做静态检查）。因此这里用公开
//! `device_supports_xmx`/`best_xmx_tile` 如实探测和报告 XMX 硬件能力与 tile 配置，实际 GEMM
//! 在 Level Zero 上通过 USM/CrossWorkgroup ABI 的 `gemm_compute_shader` 真实在 GPU 执行，
//! 不尝试不可绑定的 descriptor kernel，也不回退 CPU。
//!
//! 约定：
//! - GEMM/Linear/Bilinear/attention/norm/softmax/激活/池化中的浮点算术全部在 Level Zero
//!   SPIR-V kernel 上执行；行均值/标准差等标量行的广播复制（纯内存布局变换，无算术）在
//!   host 侧展开后再上传，Embedding 行查找与 `project_features` 截断/补零是纯内存拷贝。
//! - `KernelBackend` 中返回 `()`/`Vec` 的原语没有 `Result` 通道：运行时 Level Zero 驱动错误
//!   fail-closed 显式 panic（与 CPU/CUDA 后端前置失败策略一致），绝不吞错或改走 CPU。

use std::collections::HashMap;
use std::ffi::c_void;

use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::{DType, KernelBackend};
use oxicuda_backend::{BinaryOp, ReduceOp, UnaryOp};
use oxicuda_levelzero::spirv::{self, ExtMathFn};
use oxicuda_levelzero::spirv_xmx::{self, XmxTileConfig};
use parking_lot::Mutex;

use crate::l0::{ArgValue, DeviceBatch, L0Context};
use crate::spv_attention::gqa_attention_spirv;

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn panic_on_gpu_error<T>(what: &str, result: Result<T, GscDecisionError>) -> T {
    result.unwrap_or_else(|err| {
        panic!(
            "Intel Level Zero {what} failed ({}): {}",
            err.code.code_str(),
            err.message
        )
    })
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

fn to_u32(name: &str, value: usize) -> Result<u32, GscDecisionError> {
    u32::try_from(value).map_err(|_| request_invalid(format!("{name} value {value} exceeds u32")))
}

/// 将 `outer` 行的标量复制为长度为 `outer * inner` 的行主序广播向量（纯内存重复）。
fn broadcast_rows(values: &[f32], inner: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len() * inner);
    for &value in values {
        out.resize(out.len() + inner, value);
    }
    out
}

fn repeat_vector(vector: &[f32], times: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(vector.len() * times);
    for _ in 0..times {
        out.extend_from_slice(vector);
    }
    out
}

/// `[rows, cols]` 行主序 → `[cols, rows]` 行主序纯布局转置（无算术）。
fn transpose_row_major(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum KernelKey {
    Gemm,
    Unary(UnaryOp),
    Binary(BinaryOp),
    Reduce(ReduceOp),
    Erf,
    Attention,
}

fn kernel_words(key: KernelKey) -> Vec<u32> {
    match key {
        KernelKey::Gemm => spirv::gemm_compute_shader(),
        KernelKey::Unary(op) => spirv::unary_compute_shader(op),
        KernelKey::Binary(op) => spirv::binary_compute_shader(op),
        KernelKey::Reduce(op) => spirv::reduce_compute_shader(op),
        KernelKey::Erf => spirv::ext_math_compute_shader(ExtMathFn::Erf),
        KernelKey::Attention => gqa_attention_spirv(),
    }
}

struct IntelInner {
    ctx: L0Context,
    kernels: HashMap<KernelKey, usize>,
    modules: Vec<usize>,
}

impl IntelInner {
    fn new(ctx: L0Context) -> Result<Self, GscDecisionError> {
        let mut inner = Self {
            ctx,
            kernels: HashMap::new(),
            modules: Vec::new(),
        };
        // 启动期预编译全部固定形状内核：SPIR-V 编译失败必须在构造期显式失败（INV-14）。
        let preload = [
            KernelKey::Gemm,
            KernelKey::Unary(UnaryOp::Sigmoid),
            KernelKey::Unary(UnaryOp::Exp),
            KernelKey::Unary(UnaryOp::Sqrt),
            KernelKey::Unary(UnaryOp::Tanh),
            KernelKey::Binary(BinaryOp::Add),
            KernelKey::Binary(BinaryOp::Sub),
            KernelKey::Binary(BinaryOp::Mul),
            KernelKey::Binary(BinaryOp::Div),
            KernelKey::Reduce(ReduceOp::Sum),
            KernelKey::Reduce(ReduceOp::Mean),
            KernelKey::Reduce(ReduceOp::Max),
            KernelKey::Erf,
            KernelKey::Attention,
        ];
        for key in preload {
            inner.kernel(key)?;
        }
        Ok(inner)
    }

    fn kernel(&mut self, key: KernelKey) -> Result<usize, GscDecisionError> {
        if let Some(&handle) = self.kernels.get(&key) {
            return Ok(handle);
        }
        let words = kernel_words(key);
        let module = self.ctx.create_module(&words)?;
        let kernel = match self.ctx.create_kernel(module, "main") {
            Ok(handle) => handle,
            Err(err) => {
                // SAFETY: module 已创建成功但 kernel 创建失败；此处立即释放且不再登记。
                unsafe {
                    (self.ctx.api.ze_module_destroy)(module as *mut c_void);
                }
                return Err(err);
            }
        };
        self.modules.push(module);
        self.kernels.insert(key, kernel);
        Ok(kernel)
    }

    fn record_unary(
        &mut self,
        batch: &mut DeviceBatch,
        key: KernelKey,
        src: usize,
        count: usize,
    ) -> Result<usize, GscDecisionError> {
        let kernel = self.kernel(key)?;
        let out = batch.alloc_output_f32(count)?;
        batch.launch(
            kernel,
            &[
                ArgValue::Ptr(src),
                ArgValue::Ptr(out),
                ArgValue::U32(to_u32("count", count)?),
            ],
            count,
        )?;
        Ok(out)
    }

    fn record_binary(
        &mut self,
        batch: &mut DeviceBatch,
        op: BinaryOp,
        a: usize,
        b: usize,
        count: usize,
    ) -> Result<usize, GscDecisionError> {
        let kernel = self.kernel(KernelKey::Binary(op))?;
        let out = batch.alloc_output_f32(count)?;
        batch.launch(
            kernel,
            &[
                ArgValue::Ptr(a),
                ArgValue::Ptr(b),
                ArgValue::Ptr(out),
                ArgValue::U32(to_u32("count", count)?),
            ],
            count,
        )?;
        Ok(out)
    }

    fn record_reduce(
        &mut self,
        batch: &mut DeviceBatch,
        op: ReduceOp,
        src: usize,
        outer: usize,
        reduce: usize,
        inner: usize,
    ) -> Result<usize, GscDecisionError> {
        let kernel = self.kernel(KernelKey::Reduce(op))?;
        let out_count = outer
            .checked_mul(inner)
            .ok_or_else(|| request_invalid("reduce output shape overflow"))?;
        let out = batch.alloc_output_f32(out_count)?;
        batch.launch(
            kernel,
            &[
                ArgValue::Ptr(src),
                ArgValue::Ptr(out),
                ArgValue::U32(to_u32("reduce outer", outer)?),
                ArgValue::U32(to_u32("reduce size", reduce)?),
                ArgValue::U32(to_u32("reduce inner", inner)?),
            ],
            out_count,
        )?;
        Ok(out)
    }

    fn record_gelu(
        &mut self,
        batch: &mut DeviceBatch,
        x_ptr: usize,
        n: usize,
        tanh_approx: bool,
    ) -> Result<usize, GscDecisionError> {
        if !tanh_approx {
            // gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))，erf 由 OpenCL.std ERF 在 GPU 上计算。
            let d_scale = batch.upload_f32(&vec![std::f32::consts::FRAC_1_SQRT_2; n])?;
            let d_scaled = self.record_binary(batch, BinaryOp::Mul, x_ptr, d_scale, n)?;
            let d_erf = self.record_unary(batch, KernelKey::Erf, d_scaled, n)?;
            let d_ones = batch.upload_f32(&vec![1.0f32; n])?;
            let d_one_plus = self.record_binary(batch, BinaryOp::Add, d_erf, d_ones, n)?;
            let d_half_c = batch.upload_f32(&vec![0.5f32; n])?;
            let d_half_x = self.record_binary(batch, BinaryOp::Mul, x_ptr, d_half_c, n)?;
            self.record_binary(batch, BinaryOp::Mul, d_half_x, d_one_plus, n)
        } else {
            // gelu_tanh(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
            let d_x2 = self.record_binary(batch, BinaryOp::Mul, x_ptr, x_ptr, n)?;
            let d_x3 = self.record_binary(batch, BinaryOp::Mul, d_x2, x_ptr, n)?;
            let d_a = batch.upload_f32(&vec![0.044715f32; n])?;
            let d_term = self.record_binary(batch, BinaryOp::Mul, d_x3, d_a, n)?;
            let d_poly = self.record_binary(batch, BinaryOp::Add, x_ptr, d_term, n)?;
            let c_sqrt = (2.0f32 / std::f32::consts::PI).sqrt();
            let d_c = batch.upload_f32(&vec![c_sqrt; n])?;
            let d_inner = self.record_binary(batch, BinaryOp::Mul, d_poly, d_c, n)?;
            let d_tanh = self.record_unary(batch, KernelKey::Unary(UnaryOp::Tanh), d_inner, n)?;
            let d_ones = batch.upload_f32(&vec![1.0f32; n])?;
            let d_one_plus = self.record_binary(batch, BinaryOp::Add, d_tanh, d_ones, n)?;
            let d_half_c = batch.upload_f32(&vec![0.5f32; n])?;
            let d_half_x = self.record_binary(batch, BinaryOp::Mul, x_ptr, d_half_c, n)?;
            self.record_binary(batch, BinaryOp::Mul, d_half_x, d_one_plus, n)
        }
    }

    fn record_silu(
        &mut self,
        batch: &mut DeviceBatch,
        x_ptr: usize,
        n: usize,
    ) -> Result<usize, GscDecisionError> {
        let d_sig = self.record_unary(batch, KernelKey::Unary(UnaryOp::Sigmoid), x_ptr, n)?;
        self.record_binary(batch, BinaryOp::Mul, x_ptr, d_sig, n)
    }

    fn unary_all(&mut self, key: KernelKey, x: &[f32]) -> Result<Vec<f32>, GscDecisionError> {
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let mut batch = self.ctx.create_batch()?;
        let d_x = batch.upload_f32(x)?;
        let d_out = self.record_unary(&mut batch, key, d_x, x.len())?;
        batch.read_f32(d_out, x.len())?;
        let mut out = batch.finish()?;
        Ok(out.remove(0))
    }

    fn matmul_gpu(
        &mut self,
        a: &[f32],
        m: usize,
        k: usize,
        b: &[f32],
        n: usize,
        c_init: &[f32],
        alpha: f32,
        beta: f32,
    ) -> Result<Vec<f32>, GscDecisionError> {
        let c_len = m
            .checked_mul(n)
            .ok_or_else(|| request_invalid("gemm C dimension overflow"))?;
        if c_len == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(c_init.to_vec());
        }
        if c_init.len() != c_len {
            return Err(request_invalid("gemm C init length mismatch"));
        }
        let kernel = self.kernel(KernelKey::Gemm)?;
        let mut batch = self.ctx.create_batch()?;
        let d_a = batch.upload_f32(a)?;
        let d_b = batch.upload_f32(b)?;
        let d_c = batch.upload_f32(c_init)?;
        batch.launch(
            kernel,
            &[
                ArgValue::Ptr(d_a),
                ArgValue::Ptr(d_b),
                ArgValue::Ptr(d_c),
                ArgValue::U32(to_u32("gemm m", m)?),
                ArgValue::U32(to_u32("gemm n", n)?),
                ArgValue::U32(to_u32("gemm k", k)?),
                ArgValue::F32(alpha),
                ArgValue::F32(beta),
            ],
            c_len,
        )?;
        batch.read_f32(d_c, c_len)?;
        let mut out = batch.finish()?;
        Ok(out.remove(0))
    }
}

impl Drop for IntelInner {
    fn drop(&mut self) {
        // SAFETY: 先销毁 kernel 再销毁 module（context 在字段 Drop 阶段才释放）。
        for &kernel in self.kernels.values() {
            unsafe {
                (self.ctx.api.ze_kernel_destroy)(kernel as *mut c_void);
            }
        }
        self.kernels.clear();
        for &module in &self.modules {
            unsafe {
                (self.ctx.api.ze_module_destroy)(module as *mut c_void);
            }
        }
        self.modules.clear();
    }
}

/// Intel Level Zero 后端构造配置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntelBackendConfig {
    /// Level Zero 枚举到的 Intel GPU 索引（仅统计 Intel GPU，忽略其它厂商设备）。
    pub device_index: usize,
}

/// Intel Level Zero 自研算子内核后端（`name() == "intel"`）。
///
/// 内部 `Mutex<IntelInner>` 串行化 USM 分配/拷贝/kernel launch/同步/释放与 kernel
/// 缓存，保证多线程共享 `&dyn KernelBackend` 时不发生句柄管理竞争。构造即完成
/// 驱动加载、`zeInit`、Intel GPU 枚举与固定 SPIR-V 内核模块编译；无 Intel 驱动/无
/// Intel GPU/索引越界/SPIR-V 编译失败一律返回 [`ErrorCode::BackendUnavailable`]。
pub struct IntelLevelZeroBackend {
    inner: Mutex<IntelInner>,
    device_index: usize,
    device_name: String,
    supports_fp16: bool,
    supports_xmx: bool,
    xmx_tile: XmxTileConfig,
}

impl IntelLevelZeroBackend {
    /// 在 `device_index` 指定的 Intel GPU 上初始化 Level Zero 后端。
    pub fn new(device_index: usize) -> Result<Self, GscDecisionError> {
        Self::with_config(IntelBackendConfig { device_index })
    }

    /// 以 [`IntelBackendConfig`] 初始化 Intel Level Zero 后端（fail-closed，不回退 CPU）。
    pub fn with_config(config: IntelBackendConfig) -> Result<Self, GscDecisionError> {
        let ctx = L0Context::open(config.device_index).map_err(|err| {
            if err.code == ErrorCode::BackendUnavailable {
                GscDecisionError::new(
                    ErrorCode::BackendUnavailable,
                    format!(
                        "{}; hint: install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU",
                        err.message
                    ),
                )
            } else {
                err
            }
        })?;
        let device_name = ctx.device_name.clone();
        let supports_fp16 = ctx.supports_fp16;
        let supports_xmx = spirv_xmx::device_supports_xmx(&device_name);
        let xmx_tile = spirv_xmx::best_xmx_tile(&device_name);
        let inner = IntelInner::new(ctx)?;
        Ok(Self {
            inner: Mutex::new(inner),
            device_index: config.device_index,
            device_name,
            supports_fp16,
            supports_xmx,
            xmx_tile,
        })
    }

    /// 选定的 Level Zero 设备索引。
    pub fn device_index(&self) -> usize {
        self.device_index
    }

    /// 设备名称（`ze_device_properties_t.name`）。
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// 设备是否具备 XMX 引擎（按设备名识别 Arc/Xe-HPC 等 XMX 家族）。
    pub fn supports_xmx(&self) -> bool {
        self.supports_xmx
    }

    /// 设备 XMX 推荐的 tile 配置。
    pub fn xmx_tile(&self) -> XmxTileConfig {
        self.xmx_tile
    }

    fn linear_gpu(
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
        let out_len = rows
            .checked_mul(out_dim)
            .ok_or_else(|| request_invalid("linear output shape overflow"))?;
        if rows == 0 || out_dim == 0 {
            return Ok(Vec::new());
        }
        // 权重 [out_dim, in_dim] → [in_dim, out_dim] 纯布局转置（无算术），GEMM 在 Level Zero 上跑。
        let wt = transpose_row_major(weight, out_dim, in_dim);
        let (c_init, beta) = match bias {
            Some(b) => (repeat_vector(b, rows), 1.0f32),
            None => (vec![0.0f32; out_len], 0.0f32),
        };
        self.inner
            .lock()
            .matmul_gpu(x, rows, in_dim, &wt, out_dim, &c_init, 1.0, beta)
    }

    fn attention_gpu(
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

        // 自研融合 attention kernel 直接消费 BSHD 行主序并按 group 索引 K/V（GQA 无需展开），
        // 所有维度作为运行时标量参数传入（单一模块缓存复用，不因序列长度重复编译）。
        let group = num_heads / num_kv_heads;
        let offset = if causal { seq_k - seq_q } else { 0 };
        let total_rows = seq_q
            .checked_mul(num_heads)
            .ok_or_else(|| request_invalid("attention row count overflow"))?;
        let o_len = total_rows
            .checked_mul(head_dim)
            .ok_or_else(|| request_invalid("attention output length overflow"))?;
        debug_assert_eq!(o_len, seq_q * q_stride);

        let mut inner = self.inner.lock();
        let kernel = inner.kernel(KernelKey::Attention)?;
        let mut batch = inner.ctx.create_batch()?;
        let d_q = batch.upload_f32(q)?;
        let d_k = batch.upload_f32(k)?;
        let d_v = batch.upload_f32(v)?;
        // kernel 内部先对每行 O 清零再累加加权 V，最后除以 sum 写出。
        let d_o = batch.alloc_output_f32(o_len)?;
        batch.launch(
            kernel,
            &[
                ArgValue::Ptr(d_q),
                ArgValue::Ptr(d_k),
                ArgValue::Ptr(d_v),
                ArgValue::Ptr(d_o),
                ArgValue::U32(to_u32("attention seq_q", seq_q)?),
                ArgValue::U32(to_u32("attention seq_k", seq_k)?),
                ArgValue::U32(to_u32("attention num_heads", num_heads)?),
                ArgValue::U32(to_u32("attention num_kv_heads", num_kv_heads)?),
                ArgValue::U32(to_u32("attention head_dim", head_dim)?),
                ArgValue::U32(to_u32("attention group", group)?),
                ArgValue::U32(to_u32("attention offset", offset)?),
                ArgValue::U32(if causal { 1 } else { 0 }),
                ArgValue::F32(scale),
            ],
            total_rows,
        )?;
        batch.read_f32(d_o, o_len)?;
        let mut out = batch.finish()?;
        Ok(out.remove(0))
    }
}

impl KernelBackend for IntelLevelZeroBackend {
    fn name(&self) -> &str {
        "intel"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        match dtype {
            DType::F32 => true,
            DType::F16 => self.supports_fp16,
            // 内核以 f32 计算；无独立 BF16 module flag 时不声称原生 BF16 支持（图执行全 f32 不受影响）。
            DType::BF16 => false,
        }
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
            .ok_or_else(|| request_invalid("matmul C dimension overflow"))?;
        if c_len == 0 {
            return Ok(Vec::new());
        }
        // `gemm_compute_shader` 读 C 后计算 `alpha*A*B + beta*C`，故 C 先清零避免 0*NaN。
        let zeros = vec![0.0f32; c_len];
        self.inner
            .lock()
            .matmul_gpu(a, m, k, b, n, &zeros, 1.0, 0.0)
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
        self.linear_gpu(x, rows, in_dim, weight, out_dim, bias)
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
        if dim == 0 {
            return Ok(vec![0.0f32; k]);
        }
        // b 是 [k, dim]，转成 [dim, k] 后 C[0, i] = sum_j a[j]*b[i, j]（alpha=scale）。
        let bt = transpose_row_major(b, k, dim);
        let zeros = vec![0.0f32; k];
        self.inner
            .lock()
            .matmul_gpu(a, 1, dim, &bt, k, &zeros, scale, 0.0)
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
        // 纯行查找内存切片（无浮点算术）。
        Ok(table[idx * dim..(idx + 1) * dim].to_vec())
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
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            // Pass 1: row max。
            let max_vals = {
                let mut batch = inner.ctx.create_batch()?;
                let d_x = batch.upload_f32(x)?;
                let d_max = inner.record_reduce(&mut batch, ReduceOp::Max, d_x, rows, cols, 1)?;
                batch.read_f32(d_max, rows)?;
                batch.finish()?.remove(0)
            };
            // Pass 2: exp(x - max) 与 row sum（均留在 GPU 计算）。
            let (exp_vals, sum_vals) = {
                let mut batch = inner.ctx.create_batch()?;
                let d_x = batch.upload_f32(x)?;
                let d_max_b = batch.upload_f32(&broadcast_rows(&max_vals, cols))?;
                let d_shift =
                    inner.record_binary(&mut batch, BinaryOp::Sub, d_x, d_max_b, x.len())?;
                let d_exp = inner.record_unary(
                    &mut batch,
                    KernelKey::Unary(UnaryOp::Exp),
                    d_shift,
                    x.len(),
                )?;
                let d_sum = inner.record_reduce(&mut batch, ReduceOp::Sum, d_exp, rows, cols, 1)?;
                batch.read_f32(d_exp, x.len())?;
                batch.read_f32(d_sum, rows)?;
                let mut out = batch.finish()?;
                let sums = out
                    .pop()
                    .ok_or_else(|| request_invalid("softmax internal batch missing sum output"))?;
                (out.remove(0), sums)
            };
            // Pass 3: exp / sum。
            let mut batch = inner.ctx.create_batch()?;
            let d_exp = batch.upload_f32(&exp_vals)?;
            let d_sum_b = batch.upload_f32(&broadcast_rows(&sum_vals, cols))?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Div, d_exp, d_sum_b, x.len())?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&panic_on_gpu_error("softmax_rows", result));
    }

    fn sigmoid_inplace(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let result = self
            .inner
            .lock()
            .unary_all(KernelKey::Unary(UnaryOp::Sigmoid), x);
        x.copy_from_slice(&panic_on_gpu_error("sigmoid_inplace", result));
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
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mean_vals = {
                let mut batch = inner.ctx.create_batch()?;
                let d_x = batch.upload_f32(x)?;
                let d_mean = inner.record_reduce(&mut batch, ReduceOp::Mean, d_x, rows, dim, 1)?;
                batch.read_f32(d_mean, rows)?;
                batch.finish()?.remove(0)
            };
            let (centered_vals, var_vals) = {
                let mut batch = inner.ctx.create_batch()?;
                let d_x = batch.upload_f32(x)?;
                let d_mean_b = batch.upload_f32(&broadcast_rows(&mean_vals, dim))?;
                let d_centered =
                    inner.record_binary(&mut batch, BinaryOp::Sub, d_x, d_mean_b, x.len())?;
                let d_sq = inner.record_binary(
                    &mut batch,
                    BinaryOp::Mul,
                    d_centered,
                    d_centered,
                    x.len(),
                )?;
                let d_var = inner.record_reduce(&mut batch, ReduceOp::Mean, d_sq, rows, dim, 1)?;
                batch.read_f32(d_centered, x.len())?;
                batch.read_f32(d_var, rows)?;
                let mut out = batch.finish()?;
                let vars = out.pop().ok_or_else(|| {
                    request_invalid("layer_norm internal batch missing var output")
                })?;
                (out.remove(0), vars)
            };
            let std_vals = {
                let mut batch = inner.ctx.create_batch()?;
                let d_var = batch.upload_f32(&var_vals)?;
                let d_eps = batch.upload_f32(&vec![eps; rows])?;
                let d_var_eps =
                    inner.record_binary(&mut batch, BinaryOp::Add, d_var, d_eps, rows)?;
                let d_std = inner.record_unary(
                    &mut batch,
                    KernelKey::Unary(UnaryOp::Sqrt),
                    d_var_eps,
                    rows,
                )?;
                batch.read_f32(d_std, rows)?;
                batch.finish()?.remove(0)
            };
            let mut batch = inner.ctx.create_batch()?;
            let d_centered = batch.upload_f32(&centered_vals)?;
            let d_std_b = batch.upload_f32(&broadcast_rows(&std_vals, dim))?;
            let d_w = batch.upload_f32(&repeat_vector(weight, rows))?;
            let d_b = batch.upload_f32(&repeat_vector(bias, rows))?;
            let d_normed =
                inner.record_binary(&mut batch, BinaryOp::Div, d_centered, d_std_b, x.len())?;
            let d_scaled =
                inner.record_binary(&mut batch, BinaryOp::Mul, d_normed, d_w, x.len())?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Add, d_scaled, d_b, x.len())?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&result?);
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
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let ms_vals = {
                let mut batch = inner.ctx.create_batch()?;
                let d_x = batch.upload_f32(x)?;
                let d_sq = inner.record_binary(&mut batch, BinaryOp::Mul, d_x, d_x, x.len())?;
                let d_ms = inner.record_reduce(&mut batch, ReduceOp::Mean, d_sq, rows, dim, 1)?;
                batch.read_f32(d_ms, rows)?;
                batch.finish()?.remove(0)
            };
            let rms_vals = {
                let mut batch = inner.ctx.create_batch()?;
                let d_ms = batch.upload_f32(&ms_vals)?;
                let d_eps = batch.upload_f32(&vec![eps; rows])?;
                let d_sum = inner.record_binary(&mut batch, BinaryOp::Add, d_ms, d_eps, rows)?;
                let d_rms =
                    inner.record_unary(&mut batch, KernelKey::Unary(UnaryOp::Sqrt), d_sum, rows)?;
                batch.read_f32(d_rms, rows)?;
                batch.finish()?.remove(0)
            };
            let mut batch = inner.ctx.create_batch()?;
            let d_x = batch.upload_f32(x)?;
            let d_rms_b = batch.upload_f32(&broadcast_rows(&rms_vals, dim))?;
            let d_w = batch.upload_f32(&repeat_vector(weight, rows))?;
            let d_normed = inner.record_binary(&mut batch, BinaryOp::Div, d_x, d_rms_b, x.len())?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Mul, d_normed, d_w, x.len())?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&result?);
        Ok(())
    }

    fn gelu(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_x = batch.upload_f32(x)?;
            let d_out = inner.record_gelu(&mut batch, d_x, x.len(), false)?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&panic_on_gpu_error("gelu", result));
    }

    fn gelu_tanh(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_x = batch.upload_f32(x)?;
            let d_out = inner.record_gelu(&mut batch, d_x, x.len(), true)?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&panic_on_gpu_error("gelu_tanh", result));
    }

    fn silu(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_x = batch.upload_f32(x)?;
            let d_out = inner.record_silu(&mut batch, d_x, x.len())?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&panic_on_gpu_error("silu", result));
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("swiglu up", gate.len(), up.len())?;
        if gate.is_empty() {
            return Ok(());
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_gate = batch.upload_f32(gate)?;
            let d_up = batch.upload_f32(up)?;
            let d_silu = inner.record_silu(&mut batch, d_gate, gate.len())?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Mul, d_silu, d_up, gate.len())?;
            batch.read_f32(d_out, gate.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        gate.copy_from_slice(&result?);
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
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_gate = batch.upload_f32(gate)?;
            let d_up = batch.upload_f32(up)?;
            let d_gelu = inner.record_gelu(&mut batch, d_gate, gate.len(), tanh_approximate)?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Mul, d_gelu, d_up, gate.len())?;
            batch.read_f32(d_out, gate.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        gate.copy_from_slice(&result?);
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
        // 旋转系数按 CPU f64 公式准备（精确角度 parity），旋转线性组合全部在 GPU 上计算：
        // out_first = x_first*cos + x_second*(-sin)，out_second = x_second*cos + x_first*sin。
        // 用 swapped 数组 + 带符号 sin 向量把 rotate-half 表达为纯逐元素乘加。
        let half = head_dim / 2;
        let pos = position as f64;
        let theta64 = theta as f64;
        let mut cos_vec = vec![0.0f32; x.len()];
        let mut sin_signed = vec![0.0f32; x.len()];
        let mut swapped = vec![0.0f32; x.len()];
        for h in 0..num_heads {
            let base = h * head_dim;
            for j in 0..half {
                let inv_freq = theta64.powf(-(2.0 * j as f64) / head_dim as f64);
                let (sin, cos) = (pos * inv_freq).sin_cos();
                cos_vec[base + j] = cos as f32;
                cos_vec[base + j + half] = cos as f32;
                sin_signed[base + j] = (-sin) as f32;
                sin_signed[base + j + half] = sin as f32;
                swapped[base + j] = x[base + j + half];
                swapped[base + j + half] = x[base + j];
            }
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_x = batch.upload_f32(x)?;
            let d_swapped = batch.upload_f32(&swapped)?;
            let d_cos = batch.upload_f32(&cos_vec)?;
            let d_sin = batch.upload_f32(&sin_signed)?;
            let n = x.len();
            let d_t1 = inner.record_binary(&mut batch, BinaryOp::Mul, d_x, d_cos, n)?;
            let d_t2 = inner.record_binary(&mut batch, BinaryOp::Mul, d_swapped, d_sin, n)?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Add, d_t1, d_t2, n)?;
            batch.read_f32(d_out, n)?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&panic_on_gpu_error("rope", result));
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
        self.attention_gpu(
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
        if seq == 0 {
            return vec![0.0f32; hidden_size];
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let (sums, denom) = {
                let mut batch = inner.ctx.create_batch()?;
                let d_h = batch.upload_f32(hidden)?;
                let (d_sum, count_ptr) = match mask {
                    Some(m) => {
                        let mut row_w = Vec::with_capacity(hidden.len());
                        for &w in m {
                            row_w.resize(row_w.len() + hidden_size, w);
                        }
                        let d_rw = batch.upload_f32(&row_w)?;
                        let d_weighted = inner.record_binary(
                            &mut batch,
                            BinaryOp::Mul,
                            d_h,
                            d_rw,
                            hidden.len(),
                        )?;
                        let d_sum = inner.record_reduce(
                            &mut batch,
                            ReduceOp::Sum,
                            d_weighted,
                            1,
                            seq,
                            hidden_size,
                        )?;
                        let d_m = batch.upload_f32(m)?;
                        let d_count =
                            inner.record_reduce(&mut batch, ReduceOp::Sum, d_m, 1, seq, 1)?;
                        (d_sum, Some(d_count))
                    }
                    None => {
                        let d_sum = inner.record_reduce(
                            &mut batch,
                            ReduceOp::Sum,
                            d_h,
                            1,
                            seq,
                            hidden_size,
                        )?;
                        (d_sum, None)
                    }
                };
                batch.read_f32(d_sum, hidden_size)?;
                if let Some(dc) = count_ptr {
                    batch.read_f32(dc, 1)?;
                    let mut out = batch.finish()?;
                    let count = out
                        .pop()
                        .ok_or_else(|| request_invalid("pool internal batch missing mask count"))?;
                    (out.remove(0), count[0].max(1.0))
                } else {
                    let sums = batch.finish()?.remove(0);
                    (sums, (seq as f32).max(1.0))
                }
            };
            let mut batch = inner.ctx.create_batch()?;
            let d_sum = batch.upload_f32(&sums)?;
            let d_denom = batch.upload_f32(&vec![denom; hidden_size])?;
            let d_out =
                inner.record_binary(&mut batch, BinaryOp::Div, d_sum, d_denom, hidden_size)?;
            batch.read_f32(d_out, hidden_size)?;
            Ok(batch.finish()?.remove(0))
        })();
        panic_on_gpu_error("masked_mean_pool", result)
    }

    fn project_features(&self, hidden: &[f32], hidden_dim: usize, feature_dim: usize) -> Vec<f32> {
        assert_eq!(
            hidden.len(),
            hidden_dim,
            "project_features: hidden length must equal hidden_dim"
        );
        // 固定投影为纯截断/右补零布局操作（无算术，与 ALGO-POOL-PROJECT 一致）。
        let mut out = vec![0.0f32; feature_dim];
        let copy_len = hidden_dim.min(feature_dim);
        out[..copy_len].copy_from_slice(&hidden[..copy_len]);
        out
    }

    fn residual_add(&self, x: &mut [f32], residual: &[f32]) -> Result<(), GscDecisionError> {
        check_vector("residual_add residual", x.len(), residual.len())?;
        if x.is_empty() {
            return Ok(());
        }
        let result = (|| -> Result<Vec<f32>, GscDecisionError> {
            let mut inner = self.inner.lock();
            let mut batch = inner.ctx.create_batch()?;
            let d_x = batch.upload_f32(x)?;
            let d_r = batch.upload_f32(residual)?;
            let d_out = inner.record_binary(&mut batch, BinaryOp::Add, d_x, d_r, x.len())?;
            batch.read_f32(d_out, x.len())?;
            Ok(batch.finish()?.remove(0))
        })();
        x.copy_from_slice(&result?);
        Ok(())
    }
}

impl std::fmt::Debug for IntelLevelZeroBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntelLevelZeroBackend")
            .field("device_index", &self.device_index)
            .field("device_name", &self.device_name)
            .field("supports_xmx", &self.supports_xmx)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gsc_decision_core::kernels::cpu::CpuKernelBackend;
    use oxicuda_levelzero::spirv_xmx::matmul_xmx_bf16_spirv;

    /// 遍历 SPIR-V word stream：校验 magic/version/bound/schema 以及每条指令 word_count
    /// 与实际切片边界一致，最后恰好落在 words.len()。
    fn assert_valid_spirv_stream(words: &[u32]) {
        assert!(words.len() >= 5, "SPIR-V module shorter than header");
        assert_eq!(words[0], 0x0723_0203, "SPIR-V magic mismatch");
        // oxicuda `SpvModule` 生成 1.2，`spirv_xmx` 生成器生成 1.6。
        assert!(
            matches!(words[1], 0x0001_0200 | 0x0001_0600),
            "unexpected SPIR-V version word"
        );
        assert_ne!(words[3], 0, "SPIR-V id bound must be non-zero");
        assert_eq!(words[4], 0, "SPIR-V schema must be zero");
        let mut cursor = 5usize;
        while cursor < words.len() {
            let word_count = (words[cursor] >> 16) as usize;
            assert!(word_count >= 1, "zero word_count at word offset {cursor}");
            cursor = cursor
                .checked_add(word_count)
                .expect("word_count cursor overflow");
            assert!(cursor <= words.len(), "instruction overruns module end");
        }
        assert_eq!(cursor, words.len());
    }

    #[test]
    fn all_backend_spirv_kernels_pass_structural_stream_walk() {
        let fixed = [
            KernelKey::Gemm,
            KernelKey::Unary(UnaryOp::Sigmoid),
            KernelKey::Unary(UnaryOp::Exp),
            KernelKey::Unary(UnaryOp::Sqrt),
            KernelKey::Unary(UnaryOp::Tanh),
            KernelKey::Binary(BinaryOp::Add),
            KernelKey::Binary(BinaryOp::Sub),
            KernelKey::Binary(BinaryOp::Mul),
            KernelKey::Binary(BinaryOp::Div),
            KernelKey::Reduce(ReduceOp::Sum),
            KernelKey::Reduce(ReduceOp::Mean),
            KernelKey::Reduce(ReduceOp::Max),
            KernelKey::Erf,
            KernelKey::Attention,
        ];
        for key in fixed {
            assert_valid_spirv_stream(&kernel_words(key));
        }
    }

    #[test]
    fn xmx_generators_static_spirv_and_bf16_unsupported_contract() {
        let tile = spirv_xmx::best_xmx_tile("Intel Arc A770 Graphics");
        let xmx_f32 = spirv_xmx::gemm_xmx_spirv(tile, 16, 16);
        assert_valid_spirv_stream(&xmx_f32);
        let xmx_f16 = spirv_xmx::gemm_xmx_f16_spirv(tile, 16, 16);
        assert_valid_spirv_stream(&xmx_f16);
        assert!(spirv_xmx::device_supports_xmx("Intel Arc A770 Graphics"));
        assert!(!spirv_xmx::device_supports_xmx("NVIDIA GeForce GTX 1060"));
        // 上游 BF16 XMX 生成器显式 fail-closed（不重解释 FP16 比特），本后端不静默替代。
        assert!(matmul_xmx_bf16_spirv(tile, 16, 16).is_err());
    }

    #[test]
    fn layout_helpers_are_exact_pure_rearrangements() {
        // [2, 3] 矩阵转置为 [3, 2]。
        let t = transpose_row_major(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        assert_eq!(t, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(
            broadcast_rows(&[10.0, 20.0], 3),
            vec![10.0, 10.0, 10.0, 20.0, 20.0, 20.0]
        );
        assert_eq!(repeat_vector(&[1.0, 2.0], 2), vec![1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn backend_new_never_panics_and_fails_closed_without_intel_gpu() {
        if crate::availability().is_err() {
            for index in [0usize, 1, 9999] {
                let err =
                    IntelLevelZeroBackend::new(index).expect_err("no Intel GPU must fail closed");
                assert_eq!(err.code, ErrorCode::BackendUnavailable, "{}", err.message);
            }
        } else {
            let backend = IntelLevelZeroBackend::new(0).expect("Intel GPU init");
            assert_eq!(backend.name(), "intel");
            assert!(backend.supports_device());
            assert!(backend.supports_dtype(DType::F32));
        }
    }

    #[test]
    fn gpu_primitives_match_cpu_reference_when_intel_gpu_present() {
        if crate::availability().is_err() {
            return;
        }
        let backend = IntelLevelZeroBackend::new(0).expect("Intel GPU init");
        let cpu = CpuKernelBackend::new(1);

        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let gpu_mm = backend.matmul(&a, 2, 3, &b, 2).expect("gpu matmul");
        let cpu_mm = cpu.matmul(&a, 2, 3, &b, 2).expect("cpu matmul");
        for (g, c) in gpu_mm.iter().zip(&cpu_mm) {
            assert!((g - c).abs() < 1e-4, "matmul {g} vs {c}");
        }

        let w = [1.0f32, 0.0, 2.0, -1.0, 1.0, 0.5, -2.0, 3.0];
        let bias = [0.25f32, -0.5];
        let gpu_lin = backend
            .linear(&a, 2, 3, &w, 2, Some(&bias))
            .expect("gpu linear");
        let cpu_lin = cpu
            .linear(&a, 2, 3, &w, 2, Some(&bias))
            .expect("cpu linear");
        for (g, c) in gpu_lin.iter().zip(&cpu_lin) {
            assert!((g - c).abs() < 1e-4, "linear {g} vs {c}");
        }

        let mut gx = vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, 0.0];
        let mut cx = gx.clone();
        backend
            .layer_norm(&mut gx, 2, 4, &[1.0; 4], &[0.1; 4], 1e-5)
            .expect("ln");
        cpu.layer_norm(&mut cx, 2, 4, &[1.0; 4], &[0.1; 4], 1e-5)
            .expect("cpu ln");
        for (g, c) in gx.iter().zip(&cx) {
            assert!((g - c).abs() < 1e-4, "ln {g} vs {c}");
        }

        let mut gs = vec![1000.0f32, 1001.0, 999.0, -50.0, 0.0, 50.0];
        let mut cs = gs.clone();
        backend.softmax_rows(&mut gs, 2, 3);
        cpu.softmax_rows(&mut cs, 2, 3);
        for (g, c) in gs.iter().zip(&cs) {
            assert!((g - c).abs() < 1e-5, "softmax {g} vs {c}");
        }

        let mut gg = vec![-1.5f32, -0.3, 0.2, 1.7, 3.0];
        let mut cg = gg.clone();
        backend.gelu(&mut gg);
        cpu.gelu(&mut cg);
        for (g, c) in gg.iter().zip(&cg) {
            assert!((g - c).abs() < 1e-4, "gelu {g} vs {c}");
        }

        // 自研融合 attention（GQA=2 组 + causal + 非因果 seq_q<seq_k）与 CPU 参考对照。
        for (seq_q, seq_k, causal) in [(5usize, 5usize, true), (3, 5, false)] {
            let (nh, nkv, hd) = (4usize, 2usize, 8usize);
            let q: Vec<f32> = (0..seq_q * nh * hd)
                .map(|i| ((i * 7 % 13) as f32) * 0.1 - 0.6)
                .collect();
            let k: Vec<f32> = (0..seq_k * nkv * hd)
                .map(|i| ((i * 5 % 11) as f32) * 0.1 - 0.5)
                .collect();
            let v: Vec<f32> = (0..seq_k * nkv * hd)
                .map(|i| ((i * 3 % 17) as f32) * 0.2 - 1.0)
                .collect();
            let ga = backend
                .attention(&q, &k, &v, seq_q, seq_k, nh, nkv, hd, causal, 0.35)
                .expect("gpu attention");
            let ca = cpu
                .attention(&q, &k, &v, seq_q, seq_k, nh, nkv, hd, causal, 0.35)
                .expect("cpu attention");
            assert_eq!(ga.len(), ca.len());
            for (g, c) in ga.iter().zip(&ca) {
                assert!((g - c).abs() < 1e-3, "attention {g} vs {c}");
            }
        }

        let mut gr = vec![1.0f32, -2.0, 0.5, 4.0, -1.0, 0.3, 2.0, 1.0];
        let mut cr = gr.clone();
        backend
            .rms_norm(&mut gr, 2, 4, &[1.2, 0.8, 1.0, 0.5], 1e-5)
            .expect("rms");
        cpu.rms_norm(&mut cr, 2, 4, &[1.2, 0.8, 1.0, 0.5], 1e-5)
            .expect("cpu rms");
        for (g, c) in gr.iter().zip(&cr) {
            assert!((g - c).abs() < 1e-4, "rms {g} vs {c}");
        }

        let mut ropg = vec![0.5f32; 2 * 8];
        let mut ropc = ropg.clone();
        backend.rope(&mut ropg, 7, 2, 8, 10000.0);
        cpu.rope(&mut ropc, 7, 2, 8, 10000.0);
        for (g, c) in ropg.iter().zip(&ropc) {
            assert!((g - c).abs() < 1e-4, "rope {g} vs {c}");
        }

        let pooled = backend.masked_mean_pool(&[1.0, 2.0, 4.0, 8.0], 2, 2, Some(&[1.0, 0.0]));
        assert_eq!(pooled, vec![1.0, 2.0]);
    }
}
