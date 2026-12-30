//! 设备规格解析、候选探测、确定性微基准排序与设备缓存。
//!
//! 契约锚：REQ-GPU-DEVICE-1（设备探测与性能优先选择）、
//! REQ-GPU-DEVICE-1-AC01/AC02/AC03、REQ-ENC-BACKENDS-4（后端与设备选择）。
//!
//! 选择规则：
//! - 显式设备（`cpu`/`cuda[:N]`/`hip[:N]`/`mps`/`intel[:N]`）跳过排序强制生效，
//!   不可用或索引越界是启动错误（`ErrorCode::Internal`）。
//! - `auto` + `DeviceRank::Performance`：枚举全部探测候选，逐候选执行确定性
//!   微基准（由 `DeviceProbe::benchmark` 提供，CPU probe 内置纯 Rust f32
//!   GEMM + attention 代表形状，固定 warmup/repeat/seed、单线程），按评分从高
//!   到低排序，同分按 `cuda > hip > mlx > intel > cpu` 与索引升序 tie-break。
//! - `auto` + `DeviceRank::Static`：不测分，按固定优先级
//!   `cuda → hip → mlx → intel → cpu` 且索引升序选择。
//! - 探测失败（`ProbeCandidate.reason = Some`）或微基准失败的候选记录原因并跳过，
//!   不影响整体启动；全部不可用是启动错误。
//! - 性能排序结果可缓存为 JSON `{version, gpu_fingerprint, candidates, selected}`
//!   （`DEVICE_RANK_VERSION = 1`）；`gpu_fingerprint` 由调用方传入（GPU 型号/驱动
//!   版本/后端版本/基准版本），指纹或版本不匹配则失效重测；文件损坏/JSON 非法
//!   忽略并告警（`eprintln!`），不崩溃。
//! - `dtypes` 为本次编码请求的 dtype 列表；CPU 不支持 `float16`（启动错误）。

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{ErrorCode, GscDecisionError};

/// 设备排序缓存格式版本（REQ-GPU-DEVICE-1-AC03）。
pub const DEVICE_RANK_VERSION: u32 = 1;

/// `DECISION_DEVICE_CACHE` 的默认路径（空串禁用缓存）。
pub const DEFAULT_DEVICE_CACHE: &str = "data/device_rank.json";

/// CPU 微基准随机种子（固定以保证可复现）。
pub const CPU_BENCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// CPU 微基准热身迭代次数（固定）。
pub const CPU_BENCH_WARMUP: usize = 1;

/// CPU 微基准计时迭代次数（固定）。
pub const CPU_BENCH_REPEAT: usize = 3;

/// CPU 微基准 GEMM 代表形状 `(M, K, N)`。
pub const CPU_BENCH_GEMM_SHAPE: (usize, usize, usize) = (48, 96, 48);

/// CPU 微基准 attention 代表形状 `(seq, head_dim)`。
pub const CPU_BENCH_ATTENTION_SHAPE: (usize, usize) = (48, 64);

/// 设备后端种类（与 `DECISION_ENCODER_BACKEND`、`DECISION_DEVICE` 对应）。
///
/// 枚举顺序即 tie-break / static 优先级：`cuda > hip > mlx > intel > cpu`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceBackend {
    /// NVIDIA CUDA（`cudarc` + `cutile`）。
    Cuda,
    /// AMD ROCm/HIP（`hiprc`）。
    Hip,
    /// Apple Silicon MLX（`mlx-rs`，对应 `DECISION_DEVICE=mps`）。
    Mlx,
    /// Intel GPU（`oxicuda-levelzero`）。
    Intel,
    /// CPU SIMD 后端。
    Cpu,
}

impl DeviceBackend {
    /// 全部后端，按固定优先级从高到低排列。
    pub const ALL: [DeviceBackend; 5] = [
        DeviceBackend::Cuda,
        DeviceBackend::Hip,
        DeviceBackend::Mlx,
        DeviceBackend::Intel,
        DeviceBackend::Cpu,
    ];

    /// 小写线缆名称（`cuda`/`hip`/`mlx`/`intel`/`cpu`）。
    pub const fn as_str(&self) -> &'static str {
        match self {
            DeviceBackend::Cuda => "cuda",
            DeviceBackend::Hip => "hip",
            DeviceBackend::Mlx => "mlx",
            DeviceBackend::Intel => "intel",
            DeviceBackend::Cpu => "cpu",
        }
    }

    /// 固定优先级（数值越小越优先）。
    pub const fn priority(&self) -> u8 {
        match self {
            DeviceBackend::Cuda => 0,
            DeviceBackend::Hip => 1,
            DeviceBackend::Mlx => 2,
            DeviceBackend::Intel => 3,
            DeviceBackend::Cpu => 4,
        }
    }
}

impl fmt::Display for DeviceBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `DECISION_DEVICE` 规格（REQ-GPU-DEVICE-1-AC01）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DeviceSpec {
    /// 探测全部已编译且驱动可用的候选设备并排序选择。
    #[default]
    Auto,
    /// 强制 CPU。
    Cpu,
    /// CUDA；`None` 表示默认设备（索引 0）。
    Cuda(Option<usize>),
    /// HIP/ROCm；`None` 表示默认设备（索引 0）。
    Hip(Option<usize>),
    /// Apple Silicon（MLX 后端）；无索引。
    Mps,
    /// Intel Level Zero；`None` 表示默认设备（索引 0）。
    Intel(Option<usize>),
}

impl DeviceSpec {
    /// 线缆/日志用规格字符串（`auto`/`cpu`/`cuda`/`cuda:N`/`hip[:N]`/`mps`/`intel[:N]`）。
    pub fn as_spec_string(&self) -> String {
        match self {
            DeviceSpec::Auto => "auto".to_string(),
            DeviceSpec::Cpu => "cpu".to_string(),
            DeviceSpec::Cuda(None) => "cuda".to_string(),
            DeviceSpec::Cuda(Some(index)) => format!("cuda:{index}"),
            DeviceSpec::Hip(None) => "hip".to_string(),
            DeviceSpec::Hip(Some(index)) => format!("hip:{index}"),
            DeviceSpec::Mps => "mps".to_string(),
            DeviceSpec::Intel(None) => "intel".to_string(),
            DeviceSpec::Intel(Some(index)) => format!("intel:{index}"),
        }
    }
}

impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_spec_string())
    }
}

impl Serialize for DeviceSpec {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.as_spec_string())
    }
}

impl<'de> Deserialize<'de> for DeviceSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        parse_device_spec(&raw).map_err(serde::de::Error::custom)
    }
}

/// 解析 `DECISION_DEVICE`：`auto|cpu|cuda|cuda:N|hip|hip:N|mps|intel|intel:N`。
///
/// 空串与 `auto` 等价；未知格式或负索引返回
/// `DECISION_DEVICE='...' is not a valid device`（REQ-GPU-DEVICE-1-AC01）。
pub fn parse_device_spec(raw: &str) -> Result<DeviceSpec, GscDecisionError> {
    let value = raw.trim().to_ascii_lowercase();
    if value.is_empty() || value == "auto" {
        return Ok(DeviceSpec::Auto);
    }
    if value == "cpu" {
        return Ok(DeviceSpec::Cpu);
    }
    if value == "mps" {
        return Ok(DeviceSpec::Mps);
    }
    match value.split_once(':') {
        Some((kind, index)) => {
            let parsed = index
                .parse::<usize>()
                .map_err(|_| invalid_device_spec(raw))?;
            match kind {
                "cuda" => Ok(DeviceSpec::Cuda(Some(parsed))),
                "hip" => Ok(DeviceSpec::Hip(Some(parsed))),
                "intel" => Ok(DeviceSpec::Intel(Some(parsed))),
                _ => Err(invalid_device_spec(raw)),
            }
        }
        None => match value.as_str() {
            "cuda" => Ok(DeviceSpec::Cuda(None)),
            "hip" => Ok(DeviceSpec::Hip(None)),
            "intel" => Ok(DeviceSpec::Intel(None)),
            _ => Err(invalid_device_spec(raw)),
        },
    }
}

fn invalid_device_spec(raw: &str) -> GscDecisionError {
    GscDecisionError::new(
        ErrorCode::RequestInvalid,
        format!("DECISION_DEVICE='{}' is not a valid device", raw.trim()),
    )
}

/// `DECISION_DEVICE_RANK` 排序模式（默认 `performance`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceRank {
    /// 执行确定性微基准并按评分选择（同分 tie-break）。
    #[default]
    Performance,
    /// 按固定优先级 `cuda → hip → mlx → intel → cpu`（索引升序）选择，不测分。
    Static,
}

impl DeviceRank {
    /// 小写名称（`performance`/`static`）。
    pub const fn as_str(&self) -> &'static str {
        match self {
            DeviceRank::Performance => "performance",
            DeviceRank::Static => "static",
        }
    }

    /// 解析 `DECISION_DEVICE_RANK`；空串按默认 `performance`。
    pub fn parse(raw: &str) -> Result<Self, GscDecisionError> {
        let value = raw.trim().to_ascii_lowercase();
        match value.as_str() {
            "" | "performance" => Ok(DeviceRank::Performance),
            "static" => Ok(DeviceRank::Static),
            _ => Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "DECISION_DEVICE_RANK must be one of ('performance', 'static'), got '{}'",
                    raw.trim()
                ),
            )),
        }
    }
}

/// 探测阶段返回的单个候选（`index` 为卡索引；`reason = Some` 表示不可用/探测失败）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeCandidate {
    /// 设备索引（CPU/MLX 恒为 0）。
    pub index: usize,
    /// 设备名称（如 `cuda:0`、`cpu`）。
    pub name: String,
    /// 不可用或探测失败的原因；`None` 表示可用。
    pub reason: Option<String>,
}

impl ProbeCandidate {
    /// 构造可用候选。
    pub fn available(index: usize, name: impl Into<String>) -> Self {
        Self {
            index,
            name: name.into(),
            reason: None,
        }
    }

    /// 构造不可用/探测失败候选（记录原因，排序时跳过）。
    pub fn failed(index: usize, name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            index,
            name: name.into(),
            reason: Some(reason.into()),
        }
    }

    /// 是否可用。
    pub fn is_available(&self) -> bool {
        self.reason.is_none()
    }
}

/// 排序后的设备候选（同时用于 `info()` 的候选设备列表 与缓存 JSON）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceCandidate {
    /// 设备后端。
    pub backend: DeviceBackend,
    /// 设备索引。
    pub index: usize,
    /// 确定性微基准评分（FLOP/s；`static` 模式或显式设备为 `None`）。
    #[serde(default)]
    pub score: Option<f64>,
    /// 是否为最终选中设备。
    #[serde(default)]
    pub selected: bool,
    /// 不可用/探测失败/微基准失败的原因。
    #[serde(default)]
    pub reason: Option<String>,
}

/// 设备探测与基准接口；每个已编译后端注册一个 probe。
pub trait DeviceProbe: Send + Sync {
    /// 该 probe 负责的后端。
    fn backend(&self) -> DeviceBackend;
    /// probe 名称（日志用）。
    fn name(&self) -> &'static str;
    /// 枚举候选；不可用卡以 `ProbeCandidate::failed` 返回（不 panic）。
    fn probe(&self) -> Vec<ProbeCandidate>;
    /// 对单个候选执行确定性微基准，返回评分（越高越好）；失败返回原因。
    fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String>;
}

/// probe 注册表（按优先级排序输出）。
#[derive(Default)]
pub struct DeviceRegistry {
    probes: Vec<Box<dyn DeviceProbe>>,
}

impl DeviceRegistry {
    /// 空注册表。
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册 probe。
    pub fn register(&mut self, probe: Box<dyn DeviceProbe>) {
        self.probes.push(probe);
    }

    /// 链式注册。
    pub fn with(mut self, probe: Box<dyn DeviceProbe>) -> Self {
        self.register(probe);
        self
    }

    /// 是否未注册任何 probe。
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
    }

    /// 查找负责指定后端的 probe。
    pub fn probe_for(&self, backend: DeviceBackend) -> Option<&dyn DeviceProbe> {
        self.probes
            .iter()
            .find(|probe| probe.backend() == backend)
            .map(|probe| &**probe)
    }

    /// 当前可用的后端（至少有一个可用候选），按固定优先级排序。
    pub fn available_backends(&self) -> Vec<DeviceBackend> {
        let mut backends: Vec<DeviceBackend> = Vec::new();
        for probe in &self.probes {
            let backend = probe.backend();
            let available = probe.probe().iter().any(ProbeCandidate::is_available);
            if available && !backends.contains(&backend) {
                backends.push(backend);
            }
        }
        backends.sort_by_key(DeviceBackend::priority);
        backends
    }
}

/// 设备选择结果（选中候选 + 全部候选，供 `info()` 的候选设备列表 输出）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDevice {
    /// 选中的设备候选。
    pub selected: DeviceCandidate,
    /// 全部候选（评分/优先级排序；失败候选附原因）。
    pub candidates: Vec<DeviceCandidate>,
}

impl ResolvedDevice {
    /// 选中设备的后端。
    pub fn backend(&self) -> DeviceBackend {
        self.selected.backend
    }
}

/// 设备排序缓存文件结构（`{version, gpu_fingerprint, candidates, selected}`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceRankCache {
    /// 缓存格式版本（`DEVICE_RANK_VERSION`）。
    pub version: u32,
    /// GPU 型号/驱动版本/后端版本/基准版本指纹（由调用方计算传入）。
    pub gpu_fingerprint: String,
    /// 全部候选。
    pub candidates: Vec<DeviceCandidate>,
    /// 选中候选。
    pub selected: DeviceCandidate,
}

impl DeviceRankCache {
    /// 构造缓存值。
    pub fn new(
        gpu_fingerprint: impl Into<String>,
        candidates: Vec<DeviceCandidate>,
        selected: DeviceCandidate,
    ) -> Self {
        Self {
            version: DEVICE_RANK_VERSION,
            gpu_fingerprint: gpu_fingerprint.into(),
            candidates,
            selected,
        }
    }

    /// 版本、指纹与选中/候选一致性校验。
    pub fn is_valid_for(&self, gpu_fingerprint: &str) -> bool {
        self.version == DEVICE_RANK_VERSION
            && self.gpu_fingerprint == gpu_fingerprint
            && !self.candidates.is_empty()
            && self.candidates.iter().any(|candidate| {
                candidate.backend == self.selected.backend
                    && candidate.index == self.selected.index
                    && candidate.reason.is_none()
            })
    }
}

static CACHE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_sibling(path: &Path) -> PathBuf {
    let counter = CACHE_TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let mut name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("device-rank.json"));
    name.push(format!(".tmp.{}.{}", std::process::id(), counter));
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// 读取设备排序缓存；文件不存在、JSON 非法或版本不支持时返回 `None`
/// （损坏/版本错误打印告警，不崩溃），由调用方重新探测。
pub fn load_device_cache(path: &Path) -> Option<DeviceRankCache> {
    let data = match std::fs::read(path) {
        Ok(data) => data,
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                eprintln!(
                    "warning: ignoring device cache {}: cannot read: {err}",
                    path.display()
                );
            }
            return None;
        }
    };
    match serde_json::from_slice::<DeviceRankCache>(&data) {
        Ok(cache) => {
            if cache.version != DEVICE_RANK_VERSION {
                eprintln!(
                    "warning: ignoring device cache {}: unsupported version {} (expected {})",
                    path.display(),
                    cache.version,
                    DEVICE_RANK_VERSION
                );
                return None;
            }
            Some(cache)
        }
        Err(err) => {
            eprintln!(
                "warning: ignoring device cache {}: invalid JSON: {err}",
                path.display()
            );
            None
        }
    }
}

/// 原子写出设备排序缓存（临时文件 + rename；目录自动创建）。
pub fn save_device_cache(path: &Path, cache: &DeviceRankCache) -> Result<(), GscDecisionError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|err| {
                GscDecisionError::new(
                    ErrorCode::Internal,
                    format!(
                        "cannot create device cache directory {}: {err}",
                        parent.display()
                    ),
                )
            })?;
        }
    }
    let data = serde_json::to_vec_pretty(cache).map_err(|err| {
        GscDecisionError::new(
            ErrorCode::Internal,
            format!("cannot serialize device cache: {err}"),
        )
    })?;
    let tmp = tmp_sibling(path);
    std::fs::write(&tmp, &data).map_err(|err| {
        GscDecisionError::new(
            ErrorCode::Internal,
            format!("cannot write device cache {}: {err}", tmp.display()),
        )
    })?;
    std::fs::rename(&tmp, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "cannot move device cache into place {}: {err}",
                path.display()
            ),
        )
    })
}

/// 设备选择入口（REQ-GPU-DEVICE-1）。
///
/// - 显式设备：跳过排序强制生效，校验可用性与索引；不可用/越界为启动错误。
/// - `auto`：探测全部候选，`Performance` 执行确定性微基准并排序（同分按
///   `cuda > hip > mlx > intel > cpu` + 索引升序），`Static` 按固定优先级不测分。
/// - `cache`：`Some(path)` 时性能排序读写缓存（仅 `Performance` 模式）；失效重测。
/// - `dtypes`：本次编码请求的 dtype 列表；选中 CPU 且请求 `float16` 为启动错误。
pub fn select_device(
    spec: &DeviceSpec,
    rank: DeviceRank,
    registry: &DeviceRegistry,
    dtypes: &[String],
    cache: Option<&Path>,
    gpu_fingerprint: &str,
) -> Result<ResolvedDevice, GscDecisionError> {
    match explicit_target(spec) {
        Some((backend, requested_index)) => {
            resolve_explicit(spec, backend, requested_index, registry, dtypes)
        }
        None => resolve_auto(rank, registry, dtypes, cache, gpu_fingerprint),
    }
}

fn explicit_target(spec: &DeviceSpec) -> Option<(DeviceBackend, Option<usize>)> {
    match spec {
        DeviceSpec::Auto => None,
        DeviceSpec::Cpu => Some((DeviceBackend::Cpu, None)),
        DeviceSpec::Cuda(index) => Some((DeviceBackend::Cuda, *index)),
        DeviceSpec::Hip(index) => Some((DeviceBackend::Hip, *index)),
        DeviceSpec::Mps => Some((DeviceBackend::Mlx, None)),
        DeviceSpec::Intel(index) => Some((DeviceBackend::Intel, *index)),
    }
}

fn resolve_explicit(
    spec: &DeviceSpec,
    backend: DeviceBackend,
    requested_index: Option<usize>,
    registry: &DeviceRegistry,
    dtypes: &[String],
) -> Result<ResolvedDevice, GscDecisionError> {
    let Some(probe) = registry.probe_for(backend) else {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            unavailable_message(spec, None),
        ));
    };
    let probed = probe.probe();
    let mut candidates: Vec<DeviceCandidate> = Vec::with_capacity(probed.len());
    for item in &probed {
        candidates.push(DeviceCandidate {
            backend,
            index: item.index,
            score: None,
            selected: false,
            reason: item.reason.clone(),
        });
    }
    let available: Vec<&DeviceCandidate> = candidates
        .iter()
        .filter(|candidate| candidate.reason.is_none())
        .collect();
    if available.is_empty() {
        let reasons = failure_reasons(&probed);
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            unavailable_message(spec, Some(reasons.as_str())),
        ));
    }
    let chosen = match requested_index {
        Some(index) => available
            .iter()
            .find(|candidate| candidate.index == index)
            .copied()
            .ok_or_else(|| {
                GscDecisionError::new(
                    ErrorCode::Internal,
                    out_of_range_message(spec, available.len()),
                )
            })?,
        None => available
            .iter()
            .min_by_key(|candidate| candidate.index)
            .copied()
            .expect("available is non-empty"),
    };
    validate_dtypes(backend, dtypes)?;
    let mut selected = (*chosen).clone();
    selected.selected = true;
    for candidate in &mut candidates {
        candidate.selected =
            candidate.backend == selected.backend && candidate.index == selected.index;
    }
    candidates.sort_by_key(|candidate| {
        (
            !candidate.selected,
            candidate.reason.is_some(),
            candidate.index,
        )
    });
    Ok(ResolvedDevice {
        selected,
        candidates,
    })
}

fn resolve_auto(
    rank: DeviceRank,
    registry: &DeviceRegistry,
    dtypes: &[String],
    cache: Option<&Path>,
    gpu_fingerprint: &str,
) -> Result<ResolvedDevice, GscDecisionError> {
    if rank == DeviceRank::Performance {
        if let Some(path) = cache {
            if let Some(cached) = load_device_cache(path) {
                if cached.is_valid_for(gpu_fingerprint) {
                    validate_dtypes(cached.selected.backend, dtypes)?;
                    return Ok(ResolvedDevice {
                        selected: cached.selected,
                        candidates: cached.candidates,
                    });
                }
                eprintln!(
                    "warning: ignoring device cache {}: stale (gpu fingerprint or candidates changed); re-probing",
                    path.display()
                );
            }
        }
    }

    let mut available: Vec<DeviceCandidate> = Vec::new();
    let mut failed: Vec<DeviceCandidate> = Vec::new();
    for probe in &registry.probes {
        let backend = probe.backend();
        for cand in probe.probe() {
            if cand.reason.is_some() {
                failed.push(DeviceCandidate {
                    backend,
                    index: cand.index,
                    score: None,
                    selected: false,
                    reason: cand.reason,
                });
                continue;
            }
            let score = match rank {
                DeviceRank::Performance => match probe.benchmark(&cand) {
                    Ok(score) if score.is_finite() => Some(score),
                    Ok(_) => {
                        failed.push(DeviceCandidate {
                            backend,
                            index: cand.index,
                            score: None,
                            selected: false,
                            reason: Some("benchmark returned a non-finite score".to_string()),
                        });
                        continue;
                    }
                    Err(reason) => {
                        failed.push(DeviceCandidate {
                            backend,
                            index: cand.index,
                            score: None,
                            selected: false,
                            reason: Some(reason),
                        });
                        continue;
                    }
                },
                DeviceRank::Static => None,
            };
            available.push(DeviceCandidate {
                backend,
                index: cand.index,
                score,
                selected: false,
                reason: None,
            });
        }
    }

    if available.is_empty() {
        let details = if failed.is_empty() {
            "no probes registered".to_string()
        } else {
            failed
                .iter()
                .map(|candidate| {
                    format!(
                        "{}:{}: {}",
                        candidate.backend.as_str(),
                        candidate.index,
                        candidate.reason.as_deref().unwrap_or("unavailable")
                    )
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!("no available compute device: {details}"),
        ));
    }

    available.sort_by(|left, right| match rank {
        DeviceRank::Performance => {
            let left_score = left.score.unwrap_or(f64::NEG_INFINITY);
            let right_score = right.score.unwrap_or(f64::NEG_INFINITY);
            right_score
                .partial_cmp(&left_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.backend.priority().cmp(&right.backend.priority()))
                .then_with(|| left.index.cmp(&right.index))
        }
        DeviceRank::Static => left
            .backend
            .priority()
            .cmp(&right.backend.priority())
            .then_with(|| left.index.cmp(&right.index)),
    });

    let mut selected = available[0].clone();
    selected.selected = true;
    validate_dtypes(selected.backend, dtypes)?;
    available[0] = selected.clone();
    failed.sort_by_key(|candidate| (candidate.backend.priority(), candidate.index));
    let mut candidates = available;
    candidates.extend(failed);

    if rank == DeviceRank::Performance {
        if let Some(path) = cache {
            let cache_value =
                DeviceRankCache::new(gpu_fingerprint, candidates.clone(), selected.clone());
            if let Err(err) = save_device_cache(path, &cache_value) {
                eprintln!(
                    "warning: failed to write device cache {}: {}",
                    path.display(),
                    err.message
                );
            }
        }
    }

    Ok(ResolvedDevice {
        selected,
        candidates,
    })
}

fn validate_dtypes(backend: DeviceBackend, dtypes: &[String]) -> Result<(), GscDecisionError> {
    if backend == DeviceBackend::Cpu {
        for dtype in dtypes {
            if dtype.trim().eq_ignore_ascii_case("float16") {
                return Err(GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    "DECISION_DTYPE=float16 is not supported on CPU; use float32 or bfloat16",
                ));
            }
        }
    }
    Ok(())
}

fn failure_reasons(probed: &[ProbeCandidate]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for item in probed {
        if let Some(reason) = &item.reason {
            parts.push(format!("{}: {reason}", item.name));
        }
    }
    parts.join("; ")
}

fn unavailable_message(spec: &DeviceSpec, reasons: Option<&str>) -> String {
    let spec_text = spec.as_spec_string();
    let base = match spec {
        DeviceSpec::Cuda(_) => {
            format!("DECISION_DEVICE='{spec_text}' requested but CUDA is not available")
        }
        DeviceSpec::Hip(_) => {
            format!("DECISION_DEVICE='{spec_text}' requested but HIP is not available")
        }
        DeviceSpec::Mps => {
            format!("DECISION_DEVICE='{spec_text}' requested but MPS is not available")
        }
        DeviceSpec::Intel(_) => format!(
            "DECISION_DEVICE='{spec_text}' requested but Intel GPU (Level Zero) is not available"
        ),
        DeviceSpec::Cpu => {
            format!("DECISION_DEVICE='{spec_text}' requested but CPU backend is not available")
        }
        DeviceSpec::Auto => format!("DECISION_DEVICE='{spec_text}' is not available"),
    };
    match reasons {
        Some(reasons) if !reasons.is_empty() => format!("{base}: {reasons}"),
        _ => base,
    }
}

fn out_of_range_message(spec: &DeviceSpec, count: usize) -> String {
    let spec_text = spec.as_spec_string();
    let kind = match spec {
        DeviceSpec::Cuda(_) => {
            return format!(
                "DECISION_DEVICE='{spec_text}' but only {count} CUDA device(s) available"
            )
        }
        DeviceSpec::Hip(_) => {
            return format!(
                "DECISION_DEVICE='{spec_text}' but only {count} HIP device(s) available"
            )
        }
        DeviceSpec::Intel(_) => {
            return format!(
                "DECISION_DEVICE='{spec_text}' but only {count} Intel device(s) available"
            )
        }
        _ => format!("DECISION_DEVICE='{spec_text}' but only {count} device(s) available"),
    };
    kind
}

/// 内置 CPU 设备 probe：候选恒为索引 0；微基准为确定性纯 Rust f32 GEMM +
/// attention 代表形状（固定 warmup/repeat/seed、单线程，REQ-GPU-DEVICE-1-AC01）。
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuDeviceProbe;

impl DeviceProbe for CpuDeviceProbe {
    fn backend(&self) -> DeviceBackend {
        DeviceBackend::Cpu
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn probe(&self) -> Vec<ProbeCandidate> {
        vec![ProbeCandidate::available(0, "cpu")]
    }

    fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String> {
        if cand.index != 0 {
            return Err(format!("cpu has no device index {}", cand.index));
        }
        Ok(cpu_benchmark_score())
    }
}

/// CPU 微基准每迭代的浮点运算数（GEMM + attention 两个代表形状）。
pub fn cpu_benchmark_flops() -> f64 {
    let (m, k, n) = CPU_BENCH_GEMM_SHAPE;
    let (seq, dim) = CPU_BENCH_ATTENTION_SHAPE;
    (2 * m * k * n) as f64 + (2 * seq * seq * dim + 2 * seq * seq * dim) as f64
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

fn bench_gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    out.fill(0.0);
    for i in 0..m {
        let a_row = i * k;
        let out_row = i * n;
        for kk in 0..k {
            let aik = a[a_row + kk];
            if aik == 0.0 {
                continue;
            }
            let b_row = kk * n;
            for j in 0..n {
                out[out_row + j] += aik * b[b_row + j];
            }
        }
    }
}

fn bench_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let scale = 1.0 / (dim as f32).sqrt();
    for i in 0..seq {
        for j in 0..seq {
            let mut dot = 0.0f32;
            for t in 0..dim {
                dot += q[i * dim + t] * k[j * dim + t];
            }
            scores[i * seq + j] = dot * scale;
        }
    }
    for i in 0..seq {
        let row = &mut scores[i * seq..(i + 1) * seq];
        let mut max = f32::NEG_INFINITY;
        for value in row.iter() {
            if *value > max {
                max = *value;
            }
        }
        let mut sum = 0.0f32;
        for value in row.iter_mut() {
            *value = (*value - max).exp();
            sum += *value;
        }
        if sum > 0.0 {
            for value in row.iter_mut() {
                *value /= sum;
            }
        }
    }
    out.fill(0.0);
    for i in 0..seq {
        for j in 0..seq {
            let weight = scores[i * seq + j];
            if weight == 0.0 {
                continue;
            }
            let v_row = j * dim;
            let out_row = i * dim;
            for t in 0..dim {
                out[out_row + t] += weight * v[v_row + t];
            }
        }
    }
}

struct BenchBuffers {
    a: Vec<f32>,
    b: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    c: Vec<f32>,
    scores: Vec<f32>,
    out: Vec<f32>,
}

impl BenchBuffers {
    fn new() -> Self {
        let (m, k, n) = CPU_BENCH_GEMM_SHAPE;
        let (seq, dim) = CPU_BENCH_ATTENTION_SHAPE;
        Self {
            a: bench_matrix(m * k, CPU_BENCH_SEED ^ 0x11),
            b: bench_matrix(k * n, CPU_BENCH_SEED ^ 0x22),
            q: bench_matrix(seq * dim, CPU_BENCH_SEED ^ 0x33),
            k: bench_matrix(seq * dim, CPU_BENCH_SEED ^ 0x44),
            v: bench_matrix(seq * dim, CPU_BENCH_SEED ^ 0x55),
            c: vec![0.0f32; m * n],
            scores: vec![0.0f32; seq * seq],
            out: vec![0.0f32; seq * dim],
        }
    }

    fn run(&mut self) -> f32 {
        let (m, k, n) = CPU_BENCH_GEMM_SHAPE;
        let (seq, dim) = CPU_BENCH_ATTENTION_SHAPE;
        bench_gemm(&self.a, &self.b, m, k, n, &mut self.c);
        bench_attention(
            &self.q,
            &self.k,
            &self.v,
            seq,
            dim,
            &mut self.scores,
            &mut self.out,
        );
        self.c.iter().sum::<f32>() + self.out.iter().sum::<f32>()
    }
}

/// CPU 微基准单迭代校验和（固定种子与运算顺序 → 逐位可复现）。
pub fn cpu_benchmark_checksum() -> f32 {
    BenchBuffers::new().run()
}

/// 执行 CPU 确定性微基准，返回吞吐评分（FLOP/s，越高越好）。
pub fn cpu_benchmark_score() -> f64 {
    let mut buffers = BenchBuffers::new();
    let mut checksum = 0.0f32;
    for _ in 0..CPU_BENCH_WARMUP {
        checksum += buffers.run();
    }
    let start = Instant::now();
    for _ in 0..CPU_BENCH_REPEAT {
        checksum += buffers.run();
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-12);
    let _ = std::hint::black_box(checksum);
    cpu_benchmark_flops() * CPU_BENCH_REPEAT as f64 / elapsed
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    struct MockProbe {
        backend: DeviceBackend,
        name: &'static str,
        candidates: Vec<ProbeCandidate>,
        scores: HashMap<usize, Result<f64, String>>,
        probe_calls: Arc<AtomicUsize>,
        bench_calls: Arc<AtomicUsize>,
    }

    impl DeviceProbe for MockProbe {
        fn backend(&self) -> DeviceBackend {
            self.backend
        }

        fn name(&self) -> &'static str {
            self.name
        }

        fn probe(&self) -> Vec<ProbeCandidate> {
            self.probe_calls.fetch_add(1, Ordering::SeqCst);
            self.candidates.clone()
        }

        fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String> {
            self.bench_calls.fetch_add(1, Ordering::SeqCst);
            match self.scores.get(&cand.index) {
                Some(Ok(score)) => Ok(*score),
                Some(Err(err)) => Err(err.clone()),
                None => Ok(1.0),
            }
        }
    }

    fn mock_probe(
        backend: DeviceBackend,
        indices: &[usize],
        scores: &[(usize, f64)],
    ) -> (Box<dyn DeviceProbe>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let bench_calls = Arc::new(AtomicUsize::new(0));
        let candidates = indices
            .iter()
            .map(|index| ProbeCandidate::available(*index, format!("{}:{index}", backend.as_str())))
            .collect();
        let mut score_map = HashMap::new();
        for (index, score) in scores {
            score_map.insert(*index, Ok(*score));
        }
        let probe = MockProbe {
            backend,
            name: "mock",
            candidates,
            scores: score_map,
            probe_calls: probe_calls.clone(),
            bench_calls: bench_calls.clone(),
        };
        (Box::new(probe), probe_calls, bench_calls)
    }

    fn cache_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "gsc-decision-device-rank-{}-{tag}.json",
            std::process::id()
        ))
    }

    #[test]
    fn parse_device_spec_accepts_all_documented_forms() {
        assert_eq!(parse_device_spec("").expect("empty"), DeviceSpec::Auto);
        assert_eq!(parse_device_spec("auto").expect("auto"), DeviceSpec::Auto);
        assert_eq!(
            parse_device_spec("  AUTO ").expect("auto padded"),
            DeviceSpec::Auto
        );
        assert_eq!(parse_device_spec("CPU").expect("cpu"), DeviceSpec::Cpu);
        assert_eq!(
            parse_device_spec("cuda").expect("cuda"),
            DeviceSpec::Cuda(None)
        );
        assert_eq!(
            parse_device_spec("cuda:1").expect("cuda:1"),
            DeviceSpec::Cuda(Some(1))
        );
        assert_eq!(
            parse_device_spec("hip").expect("hip"),
            DeviceSpec::Hip(None)
        );
        assert_eq!(
            parse_device_spec("hip:0").expect("hip:0"),
            DeviceSpec::Hip(Some(0))
        );
        assert_eq!(parse_device_spec("mps").expect("mps"), DeviceSpec::Mps);
        assert_eq!(
            parse_device_spec("intel").expect("intel"),
            DeviceSpec::Intel(None)
        );
        assert_eq!(
            parse_device_spec("intel:2").expect("intel:2"),
            DeviceSpec::Intel(Some(2))
        );
        assert_eq!(DeviceSpec::Cuda(Some(3)).to_string(), "cuda:3");
        assert_eq!(DeviceSpec::Mps.as_spec_string(), "mps");
        assert_eq!(
            parse_device_spec("cuda:2").expect("roundtrip"),
            DeviceSpec::Cuda(Some(2))
        );
        assert_eq!(
            parse_device_spec("cuda:0").expect("cuda:0"),
            DeviceSpec::Cuda(Some(0))
        );
        assert_eq!(DeviceSpec::default(), DeviceSpec::Auto);
    }

    #[test]
    fn parse_device_spec_rejects_unknown_and_negative_indices() {
        for raw in [
            "nvidia", "cuda:-1", "cuda:", "cuda:x", "mps:0", "tpu:1", "auto:0", "hip:1:2",
        ] {
            let err = parse_device_spec(raw).expect_err(raw);
            assert_eq!(err.code, ErrorCode::RequestInvalid, "{raw}");
            assert!(err.message.contains("DECISION_DEVICE="), "{}", err.message);
            assert!(
                err.message.contains("is not a valid device"),
                "{}",
                err.message
            );
        }
    }

    #[test]
    fn explicit_device_is_forced_without_ranking() {
        let (cpu, cpu_probes, cpu_bench) = mock_probe(DeviceBackend::Cpu, &[0], &[(0, 1.0)]);
        let (cuda, cuda_probes, cuda_bench) =
            mock_probe(DeviceBackend::Cuda, &[0, 1], &[(0, 10.0), (1, 99.0)]);
        let mut registry = DeviceRegistry::new();
        registry.register(cpu);
        registry.register(cuda);
        let resolved = select_device(
            &DeviceSpec::Cuda(Some(1)),
            DeviceRank::Performance,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect("explicit cuda:1");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cuda);
        assert_eq!(resolved.selected.index, 1);
        assert!(resolved.selected.selected);
        assert_eq!(resolved.selected.score, None);
        assert_eq!(cuda_bench.load(Ordering::SeqCst), 0);
        assert_eq!(cpu_bench.load(Ordering::SeqCst), 0);
        assert_eq!(cpu_probes.load(Ordering::SeqCst), 0);
        assert_eq!(cuda_probes.load(Ordering::SeqCst), 1);
        assert_eq!(resolved.candidates.len(), 2);
        assert_eq!(resolved.candidates[0].index, 1);
        assert!(resolved.candidates[0].selected);
        assert_eq!(resolved.candidates.iter().filter(|c| c.selected).count(), 1);
    }

    #[test]
    fn explicit_device_unavailable_is_startup_error() {
        let empty_registry = DeviceRegistry::new();
        let err = select_device(
            &DeviceSpec::Cuda(None),
            DeviceRank::Performance,
            &empty_registry,
            &[],
            None,
            "fp",
        )
        .expect_err("no cuda probe");
        assert_eq!(err.code, ErrorCode::Internal);
        assert!(
            err.message
                .contains("DECISION_DEVICE='cuda' requested but CUDA is not available"),
            "{}",
            err.message
        );
        let err = select_device(
            &DeviceSpec::Mps,
            DeviceRank::Performance,
            &empty_registry,
            &[],
            None,
            "fp",
        )
        .expect_err("no mps probe");
        assert!(
            err.message.contains("MPS is not available"),
            "{}",
            err.message
        );

        let (cuda, _probes, _bench) = mock_probe(DeviceBackend::Cuda, &[0], &[]);
        let mut registry = DeviceRegistry::new();
        registry.register(cuda);
        let err = select_device(
            &DeviceSpec::Cuda(Some(3)),
            DeviceRank::Performance,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect_err("index out of range");
        assert_eq!(err.code, ErrorCode::Internal);
        assert!(
            err.message
                .contains("DECISION_DEVICE='cuda:3' but only 1 CUDA device(s) available"),
            "{}",
            err.message
        );
    }

    #[test]
    fn auto_performance_picks_highest_score() {
        let (cpu, _probes, _bench) = mock_probe(DeviceBackend::Cpu, &[0], &[(0, 5.0)]);
        let (cuda, _probes, _bench) = mock_probe(DeviceBackend::Cuda, &[0], &[(0, 50.0)]);
        let mut registry = DeviceRegistry::new();
        registry.register(cpu);
        registry.register(cuda);
        let resolved = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect("auto performance");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cuda);
        assert_eq!(resolved.selected.score, Some(50.0));
        assert_eq!(resolved.candidates[0].backend, DeviceBackend::Cuda);
        assert!(resolved.candidates[0].selected);
        assert!(!resolved.candidates[1].selected);
    }

    #[test]
    fn auto_performance_ties_break_by_priority_then_index() {
        let (hip, _probes, _bench) = mock_probe(DeviceBackend::Hip, &[0], &[(0, 10.0)]);
        let (cuda, _probes, _bench) =
            mock_probe(DeviceBackend::Cuda, &[1, 0], &[(0, 10.0), (1, 10.0)]);
        let mut registry = DeviceRegistry::new();
        registry.register(hip);
        registry.register(cuda);
        let resolved = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect("tie break");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cuda);
        assert_eq!(resolved.selected.index, 0);

        let (cuda_low, _probes, _bench) = mock_probe(DeviceBackend::Cuda, &[0], &[(0, 3.0)]);
        let (hip_high, _probes, _bench) = mock_probe(DeviceBackend::Hip, &[0], &[(0, 30.0)]);
        let mut registry2 = DeviceRegistry::new();
        registry2.register(cuda_low);
        registry2.register(hip_high);
        let resolved2 = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry2,
            &[],
            None,
            "fp",
        )
        .expect("score beats priority");
        assert_eq!(resolved2.selected.backend, DeviceBackend::Hip);
    }

    #[test]
    fn auto_static_uses_fixed_priority_without_benchmark() {
        let (intel, _p1, intel_bench) = mock_probe(DeviceBackend::Intel, &[0], &[(0, 100.0)]);
        let (cpu, _p2, cpu_bench) = mock_probe(DeviceBackend::Cpu, &[0], &[(0, 100.0)]);
        let (hip, _p3, hip_bench) = mock_probe(DeviceBackend::Hip, &[0], &[(0, 100.0)]);
        let (cuda, _p4, cuda_bench) =
            mock_probe(DeviceBackend::Cuda, &[2, 0], &[(0, 1.0), (2, 100.0)]);
        let mut registry = DeviceRegistry::new();
        for probe in [intel, cpu, hip, cuda] {
            registry.register(probe);
        }
        let resolved = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Static,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect("static selection");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cuda);
        assert_eq!(resolved.selected.index, 0);
        assert_eq!(resolved.selected.score, None);
        assert_eq!(
            cuda_bench.load(Ordering::SeqCst)
                + hip_bench.load(Ordering::SeqCst)
                + cpu_bench.load(Ordering::SeqCst)
                + intel_bench.load(Ordering::SeqCst),
            0
        );
        let backends: Vec<DeviceBackend> = resolved
            .candidates
            .iter()
            .map(|candidate| candidate.backend)
            .collect();
        assert_eq!(
            backends,
            vec![
                DeviceBackend::Cuda,
                DeviceBackend::Cuda,
                DeviceBackend::Hip,
                DeviceBackend::Intel,
                DeviceBackend::Cpu,
            ]
        );
    }

    #[test]
    fn probe_and_benchmark_failures_are_recorded_and_skipped() {
        let cuda_probes = Arc::new(AtomicUsize::new(0));
        let cuda_bench = Arc::new(AtomicUsize::new(0));
        let cuda = MockProbe {
            backend: DeviceBackend::Cuda,
            name: "mock-cuda",
            candidates: vec![
                ProbeCandidate::available(0, "cuda:0"),
                ProbeCandidate::failed(1, "cuda:1", "driver mismatch"),
            ],
            scores: HashMap::from([(0usize, Ok(2.0f64))]),
            probe_calls: cuda_probes,
            bench_calls: cuda_bench,
        };
        let hip_bench = Arc::new(AtomicUsize::new(0));
        let hip = MockProbe {
            backend: DeviceBackend::Hip,
            name: "mock-hip",
            candidates: vec![ProbeCandidate::available(0, "hip:0")],
            scores: HashMap::from([(0usize, Err("benchmark crashed".to_string()))]),
            probe_calls: Arc::new(AtomicUsize::new(0)),
            bench_calls: hip_bench.clone(),
        };
        let (cpu, _probes, _bench) = mock_probe(DeviceBackend::Cpu, &[0], &[(0, 1.0)]);
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(hip));
        registry.register(Box::new(cuda));
        registry.register(cpu);
        let resolved = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect("partial failures do not fail startup");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cuda);
        assert_eq!(resolved.selected.index, 0);
        assert_eq!(resolved.candidates.len(), 4);
        let failed_cuda = resolved
            .candidates
            .iter()
            .find(|candidate| candidate.backend == DeviceBackend::Cuda && candidate.index == 1)
            .expect("failed cuda candidate present");
        assert_eq!(failed_cuda.reason.as_deref(), Some("driver mismatch"));
        assert!(!failed_cuda.selected);
        let failed_hip = resolved
            .candidates
            .iter()
            .find(|candidate| candidate.backend == DeviceBackend::Hip && candidate.index == 0)
            .expect("failed hip candidate present");
        assert_eq!(failed_hip.reason.as_deref(), Some("benchmark crashed"));
        assert!(!failed_hip.selected);
        assert_eq!(hip_bench.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn no_available_candidates_is_error() {
        let failing = MockProbe {
            backend: DeviceBackend::Cuda,
            name: "mock-cuda",
            candidates: vec![ProbeCandidate::failed(0, "cuda:0", "driver not loaded")],
            scores: HashMap::new(),
            probe_calls: Arc::new(AtomicUsize::new(0)),
            bench_calls: Arc::new(AtomicUsize::new(0)),
        };
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(failing));
        let err = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            None,
            "fp",
        )
        .expect_err("no device");
        assert_eq!(err.code, ErrorCode::Internal);
        assert!(
            err.message.contains("no available compute device"),
            "{}",
            err.message
        );
        assert!(err.message.contains("driver not loaded"), "{}", err.message);

        let err_empty = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &DeviceRegistry::new(),
            &[],
            None,
            "fp",
        )
        .expect_err("empty registry");
        assert!(
            err_empty.message.contains("no available compute device"),
            "{}",
            err_empty.message
        );
    }

    #[test]
    fn device_cache_roundtrip_and_fingerprint_invalidation() {
        let path = cache_path("roundtrip");
        let _ = std::fs::remove_file(&path);
        let (cuda, cuda_probes, cuda_bench) = mock_probe(DeviceBackend::Cuda, &[0], &[(0, 10.0)]);
        let (cpu, _cpu_probes, _cpu_bench) = mock_probe(DeviceBackend::Cpu, &[0], &[(0, 1.0)]);
        let mut registry = DeviceRegistry::new();
        registry.register(cuda);
        registry.register(cpu);
        let first = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            Some(&path),
            "gpu-a",
        )
        .expect("first selection");
        assert_eq!(first.selected.backend, DeviceBackend::Cuda);
        assert_eq!(first.selected.score, Some(10.0));
        let cached = load_device_cache(&path).expect("cache written");
        assert_eq!(cached.version, DEVICE_RANK_VERSION);
        assert_eq!(cached.gpu_fingerprint, "gpu-a");
        assert_eq!(cached.selected.backend, DeviceBackend::Cuda);
        assert_eq!(cached.candidates.len(), 2);

        let probes_after_first = cuda_probes.load(Ordering::SeqCst);
        let bench_after_first = cuda_bench.load(Ordering::SeqCst);
        let second = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            Some(&path),
            "gpu-a",
        )
        .expect("cache hit");
        assert_eq!(second.selected.backend, DeviceBackend::Cuda);
        assert_eq!(cuda_probes.load(Ordering::SeqCst), probes_after_first);
        assert_eq!(cuda_bench.load(Ordering::SeqCst), bench_after_first);

        let third = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            Some(&path),
            "gpu-b",
        )
        .expect("stale cache retest");
        assert_eq!(third.selected.backend, DeviceBackend::Cuda);
        assert!(cuda_probes.load(Ordering::SeqCst) > probes_after_first);
        let refreshed = load_device_cache(&path).expect("cache rewritten");
        assert_eq!(refreshed.gpu_fingerprint, "gpu-b");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn device_cache_corrupt_json_is_ignored_and_retested() {
        let path = cache_path("corrupt");
        std::fs::write(&path, b"{not json").expect("write corrupt cache");
        assert!(load_device_cache(&path).is_none());
        let (cpu, _probes, _bench) = mock_probe(DeviceBackend::Cpu, &[0], &[(0, 2.0)]);
        let mut registry = DeviceRegistry::new();
        registry.register(cpu);
        let resolved = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &[],
            Some(&path),
            "fp",
        )
        .expect("retest after corrupt cache");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cpu);
        assert_eq!(resolved.selected.score, Some(2.0));
        let rewritten = load_device_cache(&path).expect("cache rewritten");
        assert_eq!(rewritten.gpu_fingerprint, "fp");

        std::fs::write(
            &path,
            br#"{"version":999,"gpu_fingerprint":"fp","candidates":[],"selected":{"backend":"cpu","index":0,"score":null,"selected":true,"reason":null}}"#,
        )
        .expect("write unsupported version cache");
        assert!(load_device_cache(&path).is_none());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cpu_probe_benchmark_is_deterministic_and_rejects_float16() {
        let checksum_a = cpu_benchmark_checksum();
        let checksum_b = cpu_benchmark_checksum();
        assert!(checksum_a.is_finite());
        assert_eq!(checksum_a.to_bits(), checksum_b.to_bits());
        let score_a = cpu_benchmark_score();
        let score_b = cpu_benchmark_score();
        assert!(score_a.is_finite() && score_a > 0.0, "{score_a}");
        assert!(score_b.is_finite() && score_b > 0.0, "{score_b}");
        let ratio = score_a / score_b;
        assert!(
            ratio > 0.05 && ratio < 20.0,
            "unstable CPU benchmark ratio {ratio}"
        );

        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(CpuDeviceProbe));
        let resolved = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &["float32".to_string()],
            None,
            "cpu-fp",
        )
        .expect("cpu selected");
        assert_eq!(resolved.selected.backend, DeviceBackend::Cpu);
        assert_eq!(resolved.selected.index, 0);
        assert!(resolved.selected.score.expect("score") > 0.0);
        assert_eq!(registry.available_backends(), vec![DeviceBackend::Cpu]);

        let err = select_device(
            &DeviceSpec::Cpu,
            DeviceRank::Performance,
            &registry,
            &["float16".to_string()],
            None,
            "cpu-fp",
        )
        .expect_err("float16 on cpu explicit");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(
            err.message
                .contains("DECISION_DTYPE=float16 is not supported on CPU"),
            "{}",
            err.message
        );
        let err_auto = select_device(
            &DeviceSpec::Auto,
            DeviceRank::Performance,
            &registry,
            &["float16".to_string()],
            None,
            "cpu-fp",
        )
        .expect_err("float16 on cpu auto");
        assert!(
            err_auto
                .message
                .contains("DECISION_DTYPE=float16 is not supported on CPU"),
            "{}",
            err_auto.message
        );
    }
}
