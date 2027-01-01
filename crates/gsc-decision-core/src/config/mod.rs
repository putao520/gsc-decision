//! 服务/库配置：`DECISION_*` 环境变量强类型装载、默认值、跨字段校验与设备选择。
//!
//! 契约锚：REQ-SEC-LIMITS-1、REQ-ENC-TEXT-2、REQ-MEDIA-*、REQ-CASCADE-*、
//! REQ-GPU-DEVICE-1、REQ-LIB-EMBED-1（配置双入口：`from_env()` / 显式构造）。
//!
//! 默认值、变量名与非法值错误文案逐项对齐参考实现
//! `~/code/tools/decision-cascade` v1.16.4 的 `api/server/limits.py`、
//! `api/server/main.py`、`api/server/decision_log.py`、`src/device.py`、
//! `src/feedback_store.py`、`src/encoder/factory.py`、`src/backends/*`。
//!
//! 与任务书默认值列表的两处差异（以参考实现为准，见回报）：
//! - `warmup` 默认 `true`（参考 `DECISION_WARMUP` 缺省 `"1"`，仅 `0/false/no/off` 关闭）。
//! - `cache_size` 参考没有对应环境变量；本实现支持可选 `DECISION_CACHE_SIZE`
//!   （缺省 `256`，`0` 关闭特征缓存）。

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{ErrorCode, GscDecisionError};

pub mod device;

pub use self::device::{
    cpu_benchmark_checksum, cpu_benchmark_flops, cpu_benchmark_score, load_device_cache,
    parse_device_spec, save_device_cache, select_device, CpuDeviceProbe, DeviceBackend,
    DeviceCandidate, DeviceProbe, DeviceRank, DeviceRankCache, DeviceRegistry, DeviceSpec,
    ProbeCandidate, ResolvedDevice, DEFAULT_DEVICE_CACHE, DEVICE_RANK_VERSION,
};

/// `DECISION_CHECKPOINT_DIR` 默认值。
pub const DEFAULT_CHECKPOINT_DIR: &str = "checkpoints";
/// `DECISION_FEATURE_DIM` 默认值。
pub const DEFAULT_FEATURE_DIM: usize = 768;
/// `DECISION_MAX_LENGTH` 默认值。
pub const DEFAULT_MAX_LENGTH: usize = 256;
/// `DECISION_ENCODE_BATCH` 默认值。
pub const DEFAULT_ENCODE_BATCH: usize = 16;
/// `DECISION_VISION_DIM` 默认值。
pub const DEFAULT_VISION_DIM: usize = 512;
/// 特征缓存默认容量（`DECISION_CACHE_SIZE`）。
pub const DEFAULT_CACHE_SIZE: usize = 256;
/// `DECISION_HEADS_CACHE_SIZE` 默认值。
pub const DEFAULT_HEADS_CACHE_SIZE: usize = 64;
/// `DECISION_BACKEND_TIMEOUT` 默认值（秒）。
pub const DEFAULT_BACKEND_TIMEOUT: f64 = 60.0;
/// `DECISION_BACKEND_RETRIES` 默认值。
pub const DEFAULT_BACKEND_RETRIES: usize = 1;
/// `DECISION_CASCADE_THRESHOLD` 默认值。
pub const DEFAULT_CASCADE_THRESHOLD: f64 = 0.6;
/// `DECISION_QUESTION_ROUTER_THRESHOLD` 默认值。
pub const DEFAULT_QUESTION_ROUTER_THRESHOLD: f64 = 0.9;
/// `DECISION_ABSTAIN_CONFIDENCE` 默认值。
pub const DEFAULT_ABSTAIN_CONFIDENCE: f64 = 0.6;
/// `DECISION_SEED` 默认值。
pub const DEFAULT_SEED: u64 = 0;
/// 默认嵌入模型 ID（与 `src/weights/` 内置权重一致）。
pub const DEFAULT_MODEL_ID: &str = "ibm-granite/granite-embedding-311m-multilingual-r2";
/// 编译期嵌入权重的本地目录（`src/weights/`）。
pub const EMBEDDED_WEIGHTS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/weights");
/// 编译期嵌入模型目录路径（含 config.json / tokenizer.json / model.safetensors）。
pub fn embedded_model_dir() -> Result<PathBuf, GscDecisionError> {
    let dir = Path::new(EMBEDDED_WEIGHTS_DIR);
    for required in ["config.json", "tokenizer.json", "model.safetensors"] {
        if !dir.join(required).is_file() {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "embedded model directory {} is missing {}",
                    dir.display(),
                    required
                ),
            ));
        }
    }
    Ok(dir.to_path_buf())
}

/// `DECISION_DTYPE` 合法值（与参考 `src/device.py::_DTYPES` 一致）。
pub const DTYPES: [&str; 3] = ["float32", "float16", "bfloat16"];
/// 外部后端模态白名单。
pub const MODALITIES: [&str; 3] = ["text", "image", "video"];
/// `DECISION_UNTRAINED` 解析后的合法策略（`auto` 在装载期展开）。
pub const UNTRAINED_POLICIES: [&str; 3] = ["allow", "refuse", "fallback"];
/// `DECISION_CASCADE_POLICY` 合法值。
pub const CASCADE_POLICIES: [&str; 6] = [
    "",
    "threshold",
    "confidence",
    "benefit",
    "benefit-aware",
    "conformal",
];
/// `DECISION_QUESTION_ROUTER` 合法值。
pub const QUESTION_ROUTER_MODES: [&str; 3] = ["off", "exact", "embedding"];
/// `DECISION_ENCODER_KIND` 合法值。
pub const ENCODER_KINDS: [&str; 2] = ["causal", "encoder"];
/// `DECISION_VIDEO` 规范值。
pub const VIDEO_MODES: [&str; 3] = ["auto", "on", "off"];
/// `DECISION_FEEDBACK_BACKEND` 合法值。
pub const FEEDBACK_BACKENDS: [&str; 2] = ["jsonl", "sqlite"];
/// `DECISION_CHOICE_HEAD` 合法值。
pub const CHOICE_HEADS: [&str; 2] = ["linear", "option_scoring"];

/// `DECISION_MAX_STATE_CHARS` 默认值（`limits.py`）。
pub const DEFAULT_MAX_STATE_CHARS: usize = 32768;
/// `DECISION_MAX_STATE_CHARS` 上下界 `[lo, hi]`。
pub const MAX_STATE_CHARS_BOUNDS: (usize, usize) = (1, 10_000_000);
/// `DECISION_MAX_INSTRUCTIONS_CHARS` 默认值。
pub const DEFAULT_MAX_INSTRUCTIONS_CHARS: usize = 4096;
/// `DECISION_MAX_INSTRUCTIONS_CHARS` 上下界 `[lo, hi]`。
pub const MAX_INSTRUCTIONS_CHARS_BOUNDS: (usize, usize) = (1, 1_000_000);
/// `DECISION_MAX_QUESTIONS` 默认值。
pub const DEFAULT_MAX_QUESTIONS: usize = 256;
/// `DECISION_MAX_QUESTIONS` 上下界 `[lo, hi]`。
pub const MAX_QUESTIONS_BOUNDS: (usize, usize) = (1, 4096);
/// `DECISION_MAX_OPTIONS` 默认值（options 与 levels 共用）。
pub const DEFAULT_MAX_OPTIONS: usize = 255;
/// `DECISION_MAX_OPTIONS` 上下界 `[lo, hi]`。
pub const MAX_OPTIONS_BOUNDS: (usize, usize) = (2, 4096);
/// `DECISION_MAX_OPTION_CHARS` 默认值。
pub const DEFAULT_MAX_OPTION_CHARS: usize = 1024;
/// `DECISION_MAX_OPTION_CHARS` 上下界 `[lo, hi]`。
pub const MAX_OPTION_CHARS_BOUNDS: (usize, usize) = (1, 1_000_000);
/// `DECISION_MAX_MEDIA_ITEMS` 默认值。
pub const DEFAULT_MAX_MEDIA_ITEMS: usize = 8;
/// `DECISION_MAX_MEDIA_ITEMS` 上下界 `[lo, hi]`。
pub const MAX_MEDIA_ITEMS_BOUNDS: (usize, usize) = (1, 1024);
/// `DECISION_MAX_BODY_BYTES` 默认值（0 关闭请求体限制）。
pub const DEFAULT_MAX_BODY_BYTES: usize = 2_097_152;
/// `DECISION_MAX_BODY_BYTES` 上下界 `[lo, hi]`。
pub const MAX_BODY_BYTES_BOUNDS: (usize, usize) = (0, 1_000_000_000);
/// `DECISION_MAX_RISK_BUDGET` 默认值。
pub const DEFAULT_MAX_RISK_BUDGET: f64 = 1.0;
/// `DECISION_MAX_RISK_BUDGET` 上下界 `[lo, hi]`。
pub const MAX_RISK_BUDGET_BOUNDS: (f64, f64) = (0.0, 1.0);
/// `DECISION_MAX_COST_UNITS` 默认值。
pub const DEFAULT_MAX_COST_UNITS: f64 = 1.0;
/// `DECISION_MAX_COST_UNITS` 上下界 `[lo, hi]`。
pub const MAX_COST_UNITS_BOUNDS: (f64, f64) = (0.0, 1_000_000.0);
/// `DECISION_MAX_COST_USD` 默认值。
pub const DEFAULT_MAX_COST_USD: f64 = 1.0;
/// `DECISION_MAX_COST_USD` 上下界 `[lo, hi]`。
pub const MAX_COST_USD_BOUNDS: (f64, f64) = (0.0, 1_000_000.0);
/// `DECISION_MAX_LATENCY_MS` 默认值。
pub const DEFAULT_MAX_LATENCY_MS: f64 = 5000.0;
/// `DECISION_MAX_LATENCY_MS` 上下界 `[lo, hi]`。
pub const MAX_LATENCY_MS_BOUNDS: (f64, f64) = (0.0, 600_000.0);

/// `DECISION_DECISION_LOG_TTL_HOURS` 默认值。
pub const DEFAULT_DECISION_LOG_TTL_HOURS: u64 = 168;
/// `DECISION_DECISION_LOG_MAX_EVENTS` 默认值。
pub const DEFAULT_DECISION_LOG_MAX_EVENTS: u64 = 100_000;
/// `DECISION_DECISION_LOG_MAX_BYTES` 默认值。
pub const DEFAULT_DECISION_LOG_MAX_BYTES: u64 = 50_000_000;
/// `DECISION_RISK_FEW_SHOT_N` 默认值（`RISK_FEW_SHOT_MIN_N`）。
pub const DEFAULT_RISK_FEW_SHOT_N: usize = 10;

/// 请求限额（REQ-SEC-LIMITS-1；来源 `api/server/limits.py`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionLimits {
    /// state 最大字符数（`DECISION_MAX_STATE_CHARS`，32768，`[1, 10000000]`）。
    pub max_state_chars: usize,
    /// instructions 最大字符数（`DECISION_MAX_INSTRUCTIONS_CHARS`，4096，`[1, 1000000]`）。
    pub max_instructions_chars: usize,
    /// 请求问题数上限（`DECISION_MAX_QUESTIONS`，256，`[1, 4096]`）。
    pub max_questions: usize,
    /// options/levels 数量上限（`DECISION_MAX_OPTIONS`，255，`[2, 4096]`）。
    pub max_options: usize,
    /// option/level/criterion 字符数上限（`DECISION_MAX_OPTION_CHARS`，1024，`[1, 1000000]`）。
    pub max_option_chars: usize,
    /// 单请求 media items 上限（`DECISION_MAX_MEDIA_ITEMS`，8，`[1, 1024]`）。
    pub max_media_items: usize,
    /// 请求体字节上限（`DECISION_MAX_BODY_BYTES`，2097152，`[0, 1000000000]`；0 关闭）。
    pub max_body_bytes: usize,
    /// policy `risk_budget` 上限（`DECISION_MAX_RISK_BUDGET`，1.0，`[0, 1]`）。
    pub max_risk_budget: f64,
    /// policy `max_cost_units` 上限（`DECISION_MAX_COST_UNITS`，1.0，`[0, 1000000]`）。
    pub max_cost_units: f64,
    /// policy `max_cost_usd` 上限（`DECISION_MAX_COST_USD`，1.0，`[0, 1000000]`）。
    pub max_cost_usd: f64,
    /// policy `latency_ms` 上限（`DECISION_MAX_LATENCY_MS`，5000.0，`[0, 600000]`）。
    pub max_latency_ms: f64,
}

impl Default for DecisionLimits {
    fn default() -> Self {
        Self {
            max_state_chars: DEFAULT_MAX_STATE_CHARS,
            max_instructions_chars: DEFAULT_MAX_INSTRUCTIONS_CHARS,
            max_questions: DEFAULT_MAX_QUESTIONS,
            max_options: DEFAULT_MAX_OPTIONS,
            max_option_chars: DEFAULT_MAX_OPTION_CHARS,
            max_media_items: DEFAULT_MAX_MEDIA_ITEMS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_risk_budget: DEFAULT_MAX_RISK_BUDGET,
            max_cost_units: DEFAULT_MAX_COST_UNITS,
            max_cost_usd: DEFAULT_MAX_COST_USD,
            max_latency_ms: DEFAULT_MAX_LATENCY_MS,
        }
    }
}

impl DecisionLimits {
    /// 从环境变量装载限额（REQ-SEC-LIMITS-1）。
    pub fn from_env() -> Result<Self, GscDecisionError> {
        Self::from_lookup(&env_lookup)
    }

    /// 从键值表装载限额（`DECISION_*` → 值）。
    pub fn from_map(map: &HashMap<String, String>) -> Result<Self, GscDecisionError> {
        Self::from_lookup(&|name| Ok(map.get(name).cloned()))
    }

    fn from_lookup(
        get: &dyn Fn(&str) -> Result<Option<String>, GscDecisionError>,
    ) -> Result<Self, GscDecisionError> {
        let limits = Self {
            max_state_chars: parse_dim(
                "DECISION_MAX_STATE_CHARS",
                get("DECISION_MAX_STATE_CHARS")?.as_deref(),
                DEFAULT_MAX_STATE_CHARS,
                MAX_STATE_CHARS_BOUNDS.0,
                MAX_STATE_CHARS_BOUNDS.1,
            )?,
            max_instructions_chars: parse_dim(
                "DECISION_MAX_INSTRUCTIONS_CHARS",
                get("DECISION_MAX_INSTRUCTIONS_CHARS")?.as_deref(),
                DEFAULT_MAX_INSTRUCTIONS_CHARS,
                MAX_INSTRUCTIONS_CHARS_BOUNDS.0,
                MAX_INSTRUCTIONS_CHARS_BOUNDS.1,
            )?,
            max_questions: parse_dim(
                "DECISION_MAX_QUESTIONS",
                get("DECISION_MAX_QUESTIONS")?.as_deref(),
                DEFAULT_MAX_QUESTIONS,
                MAX_QUESTIONS_BOUNDS.0,
                MAX_QUESTIONS_BOUNDS.1,
            )?,
            max_options: parse_dim(
                "DECISION_MAX_OPTIONS",
                get("DECISION_MAX_OPTIONS")?.as_deref(),
                DEFAULT_MAX_OPTIONS,
                MAX_OPTIONS_BOUNDS.0,
                MAX_OPTIONS_BOUNDS.1,
            )?,
            max_option_chars: parse_dim(
                "DECISION_MAX_OPTION_CHARS",
                get("DECISION_MAX_OPTION_CHARS")?.as_deref(),
                DEFAULT_MAX_OPTION_CHARS,
                MAX_OPTION_CHARS_BOUNDS.0,
                MAX_OPTION_CHARS_BOUNDS.1,
            )?,
            max_media_items: parse_dim(
                "DECISION_MAX_MEDIA_ITEMS",
                get("DECISION_MAX_MEDIA_ITEMS")?.as_deref(),
                DEFAULT_MAX_MEDIA_ITEMS,
                MAX_MEDIA_ITEMS_BOUNDS.0,
                MAX_MEDIA_ITEMS_BOUNDS.1,
            )?,
            max_body_bytes: parse_dim(
                "DECISION_MAX_BODY_BYTES",
                get("DECISION_MAX_BODY_BYTES")?.as_deref(),
                DEFAULT_MAX_BODY_BYTES,
                MAX_BODY_BYTES_BOUNDS.0,
                MAX_BODY_BYTES_BOUNDS.1,
            )?,
            max_risk_budget: parse_float(
                "DECISION_MAX_RISK_BUDGET",
                get("DECISION_MAX_RISK_BUDGET")?.as_deref(),
                DEFAULT_MAX_RISK_BUDGET,
                MAX_RISK_BUDGET_BOUNDS.0,
                MAX_RISK_BUDGET_BOUNDS.1,
            )?,
            max_cost_units: parse_float(
                "DECISION_MAX_COST_UNITS",
                get("DECISION_MAX_COST_UNITS")?.as_deref(),
                DEFAULT_MAX_COST_UNITS,
                MAX_COST_UNITS_BOUNDS.0,
                MAX_COST_UNITS_BOUNDS.1,
            )?,
            max_cost_usd: parse_float(
                "DECISION_MAX_COST_USD",
                get("DECISION_MAX_COST_USD")?.as_deref(),
                DEFAULT_MAX_COST_USD,
                MAX_COST_USD_BOUNDS.0,
                MAX_COST_USD_BOUNDS.1,
            )?,
            max_latency_ms: parse_float(
                "DECISION_MAX_LATENCY_MS",
                get("DECISION_MAX_LATENCY_MS")?.as_deref(),
                DEFAULT_MAX_LATENCY_MS,
                MAX_LATENCY_MS_BOUNDS.0,
                MAX_LATENCY_MS_BOUNDS.1,
            )?,
        };
        limits.validate()?;
        Ok(limits)
    }

    /// 校验各限额在合法上下界内（builder 显式设置后调用）。
    pub fn validate(&self) -> Result<(), GscDecisionError> {
        check_dim(
            "DECISION_MAX_STATE_CHARS",
            self.max_state_chars,
            MAX_STATE_CHARS_BOUNDS.0,
            MAX_STATE_CHARS_BOUNDS.1,
        )?;
        check_dim(
            "DECISION_MAX_INSTRUCTIONS_CHARS",
            self.max_instructions_chars,
            MAX_INSTRUCTIONS_CHARS_BOUNDS.0,
            MAX_INSTRUCTIONS_CHARS_BOUNDS.1,
        )?;
        check_dim(
            "DECISION_MAX_QUESTIONS",
            self.max_questions,
            MAX_QUESTIONS_BOUNDS.0,
            MAX_QUESTIONS_BOUNDS.1,
        )?;
        check_dim(
            "DECISION_MAX_OPTIONS",
            self.max_options,
            MAX_OPTIONS_BOUNDS.0,
            MAX_OPTIONS_BOUNDS.1,
        )?;
        check_dim(
            "DECISION_MAX_OPTION_CHARS",
            self.max_option_chars,
            MAX_OPTION_CHARS_BOUNDS.0,
            MAX_OPTION_CHARS_BOUNDS.1,
        )?;
        check_dim(
            "DECISION_MAX_MEDIA_ITEMS",
            self.max_media_items,
            MAX_MEDIA_ITEMS_BOUNDS.0,
            MAX_MEDIA_ITEMS_BOUNDS.1,
        )?;
        check_dim(
            "DECISION_MAX_BODY_BYTES",
            self.max_body_bytes,
            MAX_BODY_BYTES_BOUNDS.0,
            MAX_BODY_BYTES_BOUNDS.1,
        )?;
        check_range_float(
            "DECISION_MAX_RISK_BUDGET",
            self.max_risk_budget,
            MAX_RISK_BUDGET_BOUNDS.0,
            MAX_RISK_BUDGET_BOUNDS.1,
        )?;
        check_range_float(
            "DECISION_MAX_COST_UNITS",
            self.max_cost_units,
            MAX_COST_UNITS_BOUNDS.0,
            MAX_COST_UNITS_BOUNDS.1,
        )?;
        check_range_float(
            "DECISION_MAX_COST_USD",
            self.max_cost_usd,
            MAX_COST_USD_BOUNDS.0,
            MAX_COST_USD_BOUNDS.1,
        )?;
        check_range_float(
            "DECISION_MAX_LATENCY_MS",
            self.max_latency_ms,
            MAX_LATENCY_MS_BOUNDS.0,
            MAX_LATENCY_MS_BOUNDS.1,
        )?;
        Ok(())
    }
}

/// `DECISION_ENCODER_BACKEND` 解析结果（REQ-ENC-BACKENDS-4-AC02）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EncoderBackendChoice {
    /// 有 `DECISION_MODEL_ID` 时按设备探测结果选择；无模型时用 hash。
    #[default]
    Auto,
    /// 纯 Rust Hash 编码器。
    Hash,
    /// CPU SIMD 编码器。
    Cpu,
    /// CUDA 编码器（cudarc + cuTile）。
    Cuda,
    /// ROCm/HIP 编码器（hiprc）。
    Hip,
    /// Intel Level Zero 编码器。
    Intel,
    /// Apple Silicon MLX 编码器。
    Mlx,
}

impl EncoderBackendChoice {
    /// 小写名称（`auto`/`hash`/`cpu`/`cuda`/`hip`/`mlx`/`intel`）。
    pub const fn as_str(&self) -> &'static str {
        match self {
            EncoderBackendChoice::Auto => "auto",
            EncoderBackendChoice::Hash => "hash",
            EncoderBackendChoice::Cpu => "cpu",
            EncoderBackendChoice::Cuda => "cuda",
            EncoderBackendChoice::Hip => "hip",
            EncoderBackendChoice::Intel => "intel",
            EncoderBackendChoice::Mlx => "mlx",
        }
    }

    /// 解析 `DECISION_ENCODER_BACKEND`；空串按默认 `auto`，未知值报错。
    pub fn parse(raw: &str) -> Result<Self, GscDecisionError> {
        let value = raw.trim().to_ascii_lowercase();
        match value.as_str() {
            "" | "auto" => Ok(EncoderBackendChoice::Auto),
            "hash" => Ok(EncoderBackendChoice::Hash),
            "cpu" => Ok(EncoderBackendChoice::Cpu),
            "cuda" => Ok(EncoderBackendChoice::Cuda),
            "hip" => Ok(EncoderBackendChoice::Hip),
            "intel" => Ok(EncoderBackendChoice::Intel),
            "mlx" => Ok(EncoderBackendChoice::Mlx),
            _ => Err(config_error(format!(
                "DECISION_ENCODER_BACKEND must be one of ('auto', 'hash', 'cpu', 'cuda', 'hip', 'mlx', 'intel'), got '{}'",
                raw.trim()
            ))),
        }
    }
}

/// 全量强类型决策配置（REQ-LIB-EMBED-1-AC02）。
///
/// 默认值与参考实现 `api/server/main.py`、`api/server/limits.py` 逐项对齐；
/// 通过 `from_env()` 或 `from_map(...)` 装载，或 `Default` + `with_*` 显式构造。
/// 所有字段 `pub` 可直接修改，修改后必须调用 [`DecisionConfig::validate`]。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionConfig {
    /// 头部 checkpoint 目录（`DECISION_CHECKPOINT_DIR`，默认 `checkpoints`）。
    pub checkpoint_dir: String,
    /// HuggingFace pack 仓库 `owner/name[@revision]`（`DECISION_PACK_REPO`）。
    pub pack_repo: Option<String>,
    /// pack 缓存目录（`DECISION_PACK_CACHE`；缺省交给 pack 模块默认值）。
    pub pack_cache: Option<String>,
    /// pack 验签公钥（`DECISION_PACK_PUBKEY`）。
    pub pack_pubkey: Option<String>,
    /// pack 验签公钥文件（`DECISION_PACK_PUBKEY_FILE`）。
    pub pack_pubkey_file: Option<String>,
    /// 是否要求 pack 清单必须签名（`DECISION_PACK_REQUIRE_SIGNATURE`，默认 false）。
    pub pack_require_signature: bool,
    /// 状态编码器后端选择（`DECISION_ENCODER_BACKEND`，默认 `auto`）。
    pub encoder_backend: EncoderBackendChoice,
    /// 编码器架构（`DECISION_ENCODER_KIND`：`causal`/`encoder`，默认 `causal`）。
    pub encoder_kind: String,
    /// 编码器模型 ID（`DECISION_MODEL_ID`；缺省用 Hash 编码器）。
    pub model_id: Option<String>,
    /// 目标设备规格（`DECISION_DEVICE`，默认 `auto`）。
    pub device: DeviceSpec,
    /// 推理 dtype（`DECISION_DTYPE`，默认 `float32`）。
    pub dtype: String,
    /// 特征维度（`DECISION_FEATURE_DIM`，768，`[1, 8192]`）。
    pub feature_dim: usize,
    /// 最大 token 长度（`DECISION_MAX_LENGTH`，`Some(256)`；`none`/`0` → None）。
    pub max_length: Option<usize>,
    /// 编码批大小（`DECISION_ENCODE_BATCH`，16，`[1, 4096]`）。
    pub encode_batch: usize,
    /// 视觉编码器模型 ID（`DECISION_VISION_MODEL_ID`；需 `media_root`）。
    pub vision_model_id: Option<String>,
    /// 视觉特征维度（`DECISION_VISION_DIM`，512，`[1, 8192]`）。
    pub vision_dim: usize,
    /// 媒体根目录（`DECISION_MEDIA_ROOT`）。
    pub media_root: Option<String>,
    /// 视频模式（`DECISION_VIDEO`：`auto`/`on`/`off`，默认 `auto`）。
    pub video: String,
    /// 视频最大时长秒（`DECISION_VIDEO_MAX_SECONDS`，120.0，> 0）。
    pub video_max_seconds: f64,
    /// 视频抽帧超时秒（`DECISION_VIDEO_TIMEOUT`，10.0，> 0）。
    pub video_timeout: f64,
    /// 媒体单文件最大字节（`DECISION_MEDIA_MAX_BYTES`，10000000，`[1, 100000000]`）。
    pub media_max_bytes: usize,
    /// 媒体最大像素数（`DECISION_MEDIA_MAX_PIXELS`，40000000，`[1, 1000000000]`）。
    pub media_max_pixels: usize,
    /// 特征缓存 LRU 容量（`DECISION_CACHE_SIZE`，256，0 关闭）。
    pub cache_size: usize,
    /// 头部缓存 LRU 容量（`DECISION_HEADS_CACHE_SIZE`，64，`[1, 1024]`）。
    pub heads_cache_size: usize,
    /// 选择头类型（`DECISION_CHOICE_HEAD`：`linear`/`option_scoring`，默认 `linear`）。
    pub choice_head: String,
    /// 未训练头策略（`DECISION_UNTRAINED`，解析后为 `allow`/`refuse`/`fallback`）。
    pub untrained: String,
    /// 启动预热（`DECISION_WARMUP`，默认 true；`0/false/no/off` 关闭）。
    pub warmup: bool,
    /// 后端类型（`DECISION_BACKEND`：`local`/`http`/`cascade`，默认 `local`）。
    pub backend: String,
    /// 外部后端 URL（`DECISION_BACKEND_URL`；`http` 后端必需）。
    pub backend_url: Option<String>,
    /// 外部后端模型名（`DECISION_BACKEND_MODEL`，默认 `remote`）。
    pub backend_model: String,
    /// 外部后端模态列表（`DECISION_BACKEND_MODALITIES`，默认 `text`）。
    pub backend_modalities: String,
    /// 外部后端超时秒（`DECISION_BACKEND_TIMEOUT`，60.0，> 0）。
    pub backend_timeout: f64,
    /// 外部后端重试次数（`DECISION_BACKEND_RETRIES`，1，>= 0）。
    pub backend_retries: usize,
    /// 级联回退 URL（`DECISION_CASCADE_FALLBACK_URL`；`cascade` 后端必需）。
    pub cascade_fallback_url: Option<String>,
    /// 级联回退模型名（`DECISION_CASCADE_FALLBACK_MODEL`，默认 `remote`）。
    pub cascade_fallback_model: String,
    /// 级联回退模态列表（`DECISION_CASCADE_FALLBACK_MODALITIES`，默认 `text`）。
    pub cascade_fallback_modalities: String,
    /// 级联策略（`DECISION_CASCADE_POLICY`：`''`/`threshold`/`confidence`/`benefit`/
    /// `benefit-aware`/`conformal`，默认 `''`）。
    pub cascade_policy: String,
    /// 级联置信度阈值（`DECISION_CASCADE_THRESHOLD`，默认 0.6）。
    pub cascade_threshold: f64,
    /// 风险预算（`DECISION_CASCADE_RISK_BUDGET`，[0, 1]）。
    pub cascade_risk_budget: Option<f64>,
    /// 升级成本（`DECISION_CASCADE_ESCALATION_COST`，>= 0）。
    pub cascade_escalation_cost: Option<f64>,
    /// 错误成本（`DECISION_CASCADE_ERROR_COST`，默认 1.0，>= 0）。
    pub cascade_error_cost: f64,
    /// 反馈收缩先验权重（`DECISION_CASCADE_FEEDBACK_SHRINKAGE`，默认 50.0，>= 0）。
    pub cascade_feedback_shrinkage: f64,
    /// 探索比例（`DECISION_CASCADE_EXPLORE`，默认 0.0，[0, 1]）。
    pub cascade_explore: f64,
    /// 探索随机种子（`DECISION_CASCADE_EXPLORE_SEED`）。
    pub cascade_explore_seed: Option<u64>,
    /// 外部模型准确率（`DECISION_CASCADE_REMOTE_ACCURACY`，数字或 JSON 原文）。
    pub cascade_remote_accuracy: Option<String>,
    /// 外部模型准确率下界模式（`DECISION_CASCADE_REMOTE_ACCURACY_BOUND`：`point`/`lower`）。
    pub cascade_remote_accuracy_bound: String,
    /// 风险模型路径（`DECISION_RISK_MODEL_PATH`）。
    pub risk_model_path: Option<String>,
    /// 风险 hard gate 容差（`DECISION_RISK_GATE_DELTA`，默认 0.0）。
    pub risk_gate_delta: f64,
    /// few-shot 重训样本数（`DECISION_RISK_FEW_SHOT_N`，默认 10，< 2 关闭）。
    pub risk_few_shot_n: usize,
    /// conformal 证书路径（`DECISION_CONFORMAL_PATH`）。
    pub conformal_path: Option<String>,
    /// 反馈日志路径（`DECISION_FEEDBACK_PATH`）。
    pub feedback_path: Option<String>,
    /// 反馈存储后端（`DECISION_FEEDBACK_BACKEND`：`jsonl`/`sqlite`，默认 `jsonl`）。
    pub feedback_backend: String,
    /// 价格表路径或 inline JSON（`DECISION_PRICE_TABLE`）。
    pub price_table: Option<String>,
    /// 问题路由模式（`DECISION_QUESTION_ROUTER`：`off`/`exact`/`embedding`，默认 `off`）。
    pub question_router: String,
    /// 问题路由阈值（`DECISION_QUESTION_ROUTER_THRESHOLD`，默认 0.9，[0, 1]）。
    pub question_router_threshold: f64,
    /// 阈值级联的显式阈值（`DECISION_CASCADE_THRESHOLD` 设置时为 `Some`）。
    pub decision_threshold: Option<f64>,
    /// abstain 置信度阈值（`DECISION_ABSTAIN_CONFIDENCE`，默认 0.6，[0, 1]）。
    pub abstain_confidence: f64,
    /// 决策审计日志路径（`DECISION_DECISION_LOG`）。
    pub decision_log: Option<String>,
    /// 审计日志是否记录 state（`DECISION_DECISION_LOG_STATE`，默认 false）。
    pub decision_log_state: bool,
    /// 审计日志 state 加密密钥文件（`DECISION_DECISION_LOG_KEY_FILE`）。
    pub decision_log_key_file: Option<String>,
    /// 审计日志保留小时（`DECISION_DECISION_LOG_TTL_HOURS`，168，`[1, 87600]`）。
    pub decision_log_ttl_hours: u64,
    /// 审计日志最大事件数（`DECISION_DECISION_LOG_MAX_EVENTS`，100000，`[1, 10000000]`）。
    pub decision_log_max_events: u64,
    /// 审计日志最大字节（`DECISION_DECISION_LOG_MAX_BYTES`，50000000，`[1, 10000000000]`）。
    pub decision_log_max_bytes: u64,
    /// 共享 heads 索引目录（`DECISION_HEADS_INDEX_DIR`）。
    pub heads_index_dir: Option<String>,
    /// 共享索引校验 sha256（`DECISION_HEADS_INDEX_VERIFY_SHA`，默认 false）。
    pub heads_index_verify_sha: bool,
    /// 请求限额（`DECISION_MAX_*`）。
    pub limits: DecisionLimits,
    /// 设备排序模式（`DECISION_DEVICE_RANK`：`performance`/`static`，默认 `performance`）。
    pub device_rank: DeviceRank,
    /// 设备排序缓存路径（`DECISION_DEVICE_CACHE`，默认 `data/device_rank.json`；
    /// 空串禁用 → `None`）。
    pub device_cache: Option<String>,
    /// 未训练头初始化/探索随机种子（`DECISION_SEED`，默认 0）。
    pub seed: u64,
}

impl Default for DecisionConfig {
    fn default() -> Self {
        Self {
            checkpoint_dir: DEFAULT_CHECKPOINT_DIR.to_string(),
            pack_repo: None,
            pack_cache: None,
            pack_pubkey: None,
            pack_pubkey_file: None,
            pack_require_signature: false,
            encoder_backend: EncoderBackendChoice::Auto,
            encoder_kind: "encoder".to_string(),
            model_id: Some("ibm-granite/granite-embedding-311m-multilingual-r2".to_string()),
            device: DeviceSpec::Auto,
            dtype: DTYPES[0].to_string(),
            feature_dim: DEFAULT_FEATURE_DIM,
            max_length: Some(DEFAULT_MAX_LENGTH),
            encode_batch: DEFAULT_ENCODE_BATCH,
            vision_model_id: None,
            vision_dim: DEFAULT_VISION_DIM,
            media_root: None,
            video: "auto".to_string(),
            video_max_seconds: 120.0,
            video_timeout: 10.0,
            media_max_bytes: 10_000_000,
            media_max_pixels: 40_000_000,
            cache_size: DEFAULT_CACHE_SIZE,
            heads_cache_size: DEFAULT_HEADS_CACHE_SIZE,
            choice_head: "linear".to_string(),
            untrained: "allow".to_string(),
            warmup: true,
            backend: "local".to_string(),
            backend_url: None,
            backend_model: "remote".to_string(),
            backend_modalities: "text".to_string(),
            backend_timeout: DEFAULT_BACKEND_TIMEOUT,
            backend_retries: DEFAULT_BACKEND_RETRIES,
            cascade_fallback_url: None,
            cascade_fallback_model: "remote".to_string(),
            cascade_fallback_modalities: "text".to_string(),
            cascade_policy: String::new(),
            cascade_threshold: DEFAULT_CASCADE_THRESHOLD,
            cascade_risk_budget: None,
            cascade_escalation_cost: None,
            cascade_error_cost: 1.0,
            cascade_feedback_shrinkage: 50.0,
            cascade_explore: 0.0,
            cascade_explore_seed: None,
            cascade_remote_accuracy: None,
            cascade_remote_accuracy_bound: "point".to_string(),
            risk_model_path: None,
            risk_gate_delta: 0.0,
            risk_few_shot_n: DEFAULT_RISK_FEW_SHOT_N,
            conformal_path: None,
            feedback_path: None,
            feedback_backend: "jsonl".to_string(),
            price_table: None,
            question_router: "off".to_string(),
            question_router_threshold: DEFAULT_QUESTION_ROUTER_THRESHOLD,
            decision_threshold: None,
            abstain_confidence: DEFAULT_ABSTAIN_CONFIDENCE,
            decision_log: None,
            decision_log_state: false,
            decision_log_key_file: None,
            decision_log_ttl_hours: DEFAULT_DECISION_LOG_TTL_HOURS,
            decision_log_max_events: DEFAULT_DECISION_LOG_MAX_EVENTS,
            decision_log_max_bytes: DEFAULT_DECISION_LOG_MAX_BYTES,
            heads_index_dir: None,
            heads_index_verify_sha: false,
            limits: DecisionLimits::default(),
            device_rank: DeviceRank::Performance,
            device_cache: Some(DEFAULT_DEVICE_CACHE.to_string()),
            seed: DEFAULT_SEED,
        }
    }
}

impl DecisionConfig {
    /// 从进程环境变量装载（`DECISION_*`）。非法值/跨字段冲突 → 启动错误。
    pub fn from_env() -> Result<Self, GscDecisionError> {
        Self::from_lookup(&env_lookup)
    }

    /// 从键值表装载（等价于环境变量语义；便于测试与嵌入式调用）。
    pub fn from_map(map: &HashMap<String, String>) -> Result<Self, GscDecisionError> {
        Self::from_lookup(&|name| Ok(map.get(name).cloned()))
    }

    fn from_lookup(
        get: &dyn Fn(&str) -> Result<Option<String>, GscDecisionError>,
    ) -> Result<Self, GscDecisionError> {
        let checkpoint_dir_raw = get("DECISION_CHECKPOINT_DIR")?;
        let pack_repo = optional_string(get("DECISION_PACK_REPO")?.as_deref());
        if pack_repo.is_some()
            && checkpoint_dir_raw
                .as_deref()
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false)
        {
            return Err(config_error(
                "set either DECISION_PACK_REPO or DECISION_CHECKPOINT_DIR, not both",
            ));
        }
        let checkpoint_dir = match checkpoint_dir_raw.as_deref() {
            Some(value) => value.trim().to_string(),
            None => DEFAULT_CHECKPOINT_DIR.to_string(),
        };
        let untrained = resolve_untrained_policy(
            get("DECISION_UNTRAINED")?.as_deref(),
            checkpoint_dir_raw.is_some(),
        )?;

        let encoder_backend = EncoderBackendChoice::parse(
            get("DECISION_ENCODER_BACKEND")?
                .as_deref()
                .unwrap_or("auto"),
        )?;
        let encoder_kind = resolve_encoder_kind(get("DECISION_ENCODER_KIND")?.as_deref())?;
        let model_id = match get("DECISION_MODEL_ID")? {
            None => Some(DEFAULT_MODEL_ID.to_string()),
            Some(value) => optional_string(Some(value.as_str())),
        };
        let device = parse_device_spec(get("DECISION_DEVICE")?.as_deref().unwrap_or("auto"))?;
        let dtype = parse_dtype(get("DECISION_DTYPE")?.as_deref())?;
        let feature_dim = parse_dim(
            "DECISION_FEATURE_DIM",
            get("DECISION_FEATURE_DIM")?.as_deref(),
            DEFAULT_FEATURE_DIM,
            1,
            8192,
        )?;
        let max_length = match get("DECISION_MAX_LENGTH")? {
            None => Some(DEFAULT_MAX_LENGTH),
            Some(raw) => parse_max_length(&raw)?,
        };
        let encode_batch = parse_dim(
            "DECISION_ENCODE_BATCH",
            get("DECISION_ENCODE_BATCH")?.as_deref(),
            DEFAULT_ENCODE_BATCH,
            1,
            4096,
        )?;
        let vision_model_id = optional_string(get("DECISION_VISION_MODEL_ID")?.as_deref());
        let vision_dim = parse_dim(
            "DECISION_VISION_DIM",
            get("DECISION_VISION_DIM")?.as_deref(),
            DEFAULT_VISION_DIM,
            1,
            8192,
        )?;
        let media_root = optional_string(get("DECISION_MEDIA_ROOT")?.as_deref());
        let video = resolve_video_mode(get("DECISION_VIDEO")?.as_deref())?;
        let video_max_seconds = parse_positive_float(
            "DECISION_VIDEO_MAX_SECONDS",
            get("DECISION_VIDEO_MAX_SECONDS")?.as_deref(),
            120.0,
        )?;
        let video_timeout = parse_positive_float(
            "DECISION_VIDEO_TIMEOUT",
            get("DECISION_VIDEO_TIMEOUT")?.as_deref(),
            10.0,
        )?;
        let media_max_bytes = parse_dim(
            "DECISION_MEDIA_MAX_BYTES",
            get("DECISION_MEDIA_MAX_BYTES")?.as_deref(),
            10_000_000,
            1,
            100_000_000,
        )?;
        let media_max_pixels = parse_dim(
            "DECISION_MEDIA_MAX_PIXELS",
            get("DECISION_MEDIA_MAX_PIXELS")?.as_deref(),
            40_000_000,
            1,
            1_000_000_000,
        )?;
        let cache_size = parse_dim(
            "DECISION_CACHE_SIZE",
            get("DECISION_CACHE_SIZE")?.as_deref(),
            DEFAULT_CACHE_SIZE,
            0,
            1_000_000,
        )?;
        let heads_cache_size = parse_dim(
            "DECISION_HEADS_CACHE_SIZE",
            get("DECISION_HEADS_CACHE_SIZE")?.as_deref(),
            DEFAULT_HEADS_CACHE_SIZE,
            1,
            1024,
        )?;
        let choice_head = string_or(get("DECISION_CHOICE_HEAD")?, "linear").to_ascii_lowercase();
        let warmup = warmup_enabled(get("DECISION_WARMUP")?.as_deref());

        let backend = resolve_backend_kind(get("DECISION_BACKEND")?.as_deref())?;
        let backend_url = optional_string(get("DECISION_BACKEND_URL")?.as_deref());
        let backend_model = string_or(get("DECISION_BACKEND_MODEL")?, "remote");
        let backend_modalities = string_or(get("DECISION_BACKEND_MODALITIES")?, "text");
        let backend_timeout = parse_positive_float(
            "DECISION_BACKEND_TIMEOUT",
            get("DECISION_BACKEND_TIMEOUT")?.as_deref(),
            DEFAULT_BACKEND_TIMEOUT,
        )?;
        let backend_retries = parse_retries(
            get("DECISION_BACKEND_RETRIES")?.as_deref(),
            DEFAULT_BACKEND_RETRIES,
        )?;

        let cascade_fallback_url =
            optional_string(get("DECISION_CASCADE_FALLBACK_URL")?.as_deref());
        let cascade_fallback_model = string_or(get("DECISION_CASCADE_FALLBACK_MODEL")?, "remote");
        let cascade_fallback_modalities =
            string_or(get("DECISION_CASCADE_FALLBACK_MODALITIES")?, "text");
        let cascade_policy = string_or(get("DECISION_CASCADE_POLICY")?, "").to_ascii_lowercase();
        let (cascade_threshold, decision_threshold) = match get("DECISION_CASCADE_THRESHOLD")? {
            Some(raw) if !raw.trim().is_empty() => {
                let value = parse_float(
                    "DECISION_CASCADE_THRESHOLD",
                    Some(raw.as_str()),
                    DEFAULT_CASCADE_THRESHOLD,
                    0.0,
                    1.0,
                )?;
                (value, Some(value))
            }
            _ => (DEFAULT_CASCADE_THRESHOLD, None),
        };
        let cascade_risk_budget = match get("DECISION_CASCADE_RISK_BUDGET")?.as_deref() {
            Some(raw) if !raw.trim().is_empty() => Some(parse_float(
                "DECISION_CASCADE_RISK_BUDGET",
                Some(raw),
                0.0,
                0.0,
                1.0,
            )?),
            _ => None,
        };
        let cascade_escalation_cost = match get("DECISION_CASCADE_ESCALATION_COST")?.as_deref() {
            Some(raw) if !raw.trim().is_empty() => Some(parse_float(
                "DECISION_CASCADE_ESCALATION_COST",
                Some(raw),
                0.0,
                0.0,
                1_000_000.0,
            )?),
            _ => None,
        };
        let cascade_error_cost = parse_float(
            "DECISION_CASCADE_ERROR_COST",
            get("DECISION_CASCADE_ERROR_COST")?.as_deref(),
            1.0,
            0.0,
            1_000_000.0,
        )?;
        let cascade_feedback_shrinkage = parse_float(
            "DECISION_CASCADE_FEEDBACK_SHRINKAGE",
            get("DECISION_CASCADE_FEEDBACK_SHRINKAGE")?.as_deref(),
            50.0,
            0.0,
            1_000_000.0,
        )?;
        let cascade_explore = parse_float(
            "DECISION_CASCADE_EXPLORE",
            get("DECISION_CASCADE_EXPLORE")?.as_deref(),
            0.0,
            0.0,
            1.0,
        )?;
        let cascade_explore_seed = match get("DECISION_CASCADE_EXPLORE_SEED")?.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(parse_seed("DECISION_CASCADE_EXPLORE_SEED", raw)?)
            }
            _ => None,
        };
        let cascade_remote_accuracy =
            optional_string(get("DECISION_CASCADE_REMOTE_ACCURACY")?.as_deref());
        let cascade_remote_accuracy_bound =
            string_or(get("DECISION_CASCADE_REMOTE_ACCURACY_BOUND")?, "point").to_ascii_lowercase();
        let risk_model_path = optional_string(get("DECISION_RISK_MODEL_PATH")?.as_deref());
        let risk_gate_delta = parse_float(
            "DECISION_RISK_GATE_DELTA",
            get("DECISION_RISK_GATE_DELTA")?.as_deref(),
            0.0,
            -1_000_000.0,
            1_000_000.0,
        )?;
        let risk_few_shot_n = match get("DECISION_RISK_FEW_SHOT_N")?.as_deref() {
            Some(raw) if !raw.trim().is_empty() => parse_dim(
                "DECISION_RISK_FEW_SHOT_N",
                Some(raw),
                DEFAULT_RISK_FEW_SHOT_N,
                0,
                1_000_000,
            )?,
            _ => DEFAULT_RISK_FEW_SHOT_N,
        };
        let conformal_path = optional_string(get("DECISION_CONFORMAL_PATH")?.as_deref());

        let feedback_path = optional_string(get("DECISION_FEEDBACK_PATH")?.as_deref());
        let feedback_backend =
            string_or(get("DECISION_FEEDBACK_BACKEND")?, "jsonl").to_ascii_lowercase();
        let price_table = optional_string(get("DECISION_PRICE_TABLE")?.as_deref());

        let question_router =
            string_or(get("DECISION_QUESTION_ROUTER")?, "off").to_ascii_lowercase();
        let question_router_threshold = match get("DECISION_QUESTION_ROUTER_THRESHOLD")?.as_deref()
        {
            Some(raw) if !raw.trim().is_empty() => {
                let value: f64 = raw.trim().parse::<f64>().map_err(|_| {
                    config_error(format!(
                        "DECISION_QUESTION_ROUTER_THRESHOLD must be a number, got '{}'",
                        raw.trim()
                    ))
                })?;
                if !(0.0..=1.0).contains(&value) {
                    return Err(config_error(format!(
                        "DECISION_QUESTION_ROUTER_THRESHOLD must be in [0, 1], got {value}"
                    )));
                }
                value
            }
            _ => DEFAULT_QUESTION_ROUTER_THRESHOLD,
        };
        let abstain_confidence = parse_float(
            "DECISION_ABSTAIN_CONFIDENCE",
            get("DECISION_ABSTAIN_CONFIDENCE")?.as_deref(),
            DEFAULT_ABSTAIN_CONFIDENCE,
            0.0,
            1.0,
        )?;

        let decision_log = optional_string(get("DECISION_DECISION_LOG")?.as_deref());
        let decision_log_state = truthy_state(get("DECISION_DECISION_LOG_STATE")?.as_deref());
        let decision_log_key_file =
            optional_string(get("DECISION_DECISION_LOG_KEY_FILE")?.as_deref());
        let decision_log_ttl_hours = parse_env_int(
            "DECISION_DECISION_LOG_TTL_HOURS",
            get("DECISION_DECISION_LOG_TTL_HOURS")?.as_deref(),
            DEFAULT_DECISION_LOG_TTL_HOURS,
            1,
            24 * 365 * 10,
        )?;
        let decision_log_max_events = parse_env_int(
            "DECISION_DECISION_LOG_MAX_EVENTS",
            get("DECISION_DECISION_LOG_MAX_EVENTS")?.as_deref(),
            DEFAULT_DECISION_LOG_MAX_EVENTS,
            1,
            10_000_000,
        )?;
        let decision_log_max_bytes = parse_env_int(
            "DECISION_DECISION_LOG_MAX_BYTES",
            get("DECISION_DECISION_LOG_MAX_BYTES")?.as_deref(),
            DEFAULT_DECISION_LOG_MAX_BYTES,
            1,
            10_000_000_000,
        )?;
        let heads_index_dir = optional_string(get("DECISION_HEADS_INDEX_DIR")?.as_deref());
        let heads_index_verify_sha = truthy_ext(get("DECISION_HEADS_INDEX_VERIFY_SHA")?.as_deref());
        let pack_cache = optional_string(get("DECISION_PACK_CACHE")?.as_deref());
        let pack_pubkey = optional_string(get("DECISION_PACK_PUBKEY")?.as_deref());
        let pack_pubkey_file = optional_string(get("DECISION_PACK_PUBKEY_FILE")?.as_deref());
        let pack_require_signature = truthy_ext(get("DECISION_PACK_REQUIRE_SIGNATURE")?.as_deref());

        let device_rank = DeviceRank::parse(
            get("DECISION_DEVICE_RANK")?
                .as_deref()
                .unwrap_or("performance"),
        )?;
        let device_cache = match get("DECISION_DEVICE_CACHE")? {
            None => Some(DEFAULT_DEVICE_CACHE.to_string()),
            Some(value) => {
                let trimmed = value.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
        };
        let seed = match get("DECISION_SEED")? {
            None => DEFAULT_SEED,
            Some(value) => parse_seed("DECISION_SEED", &value)?,
        };
        let limits = DecisionLimits::from_lookup(&|name| get(name))?;

        let config = Self {
            checkpoint_dir,
            pack_repo,
            pack_cache,
            pack_pubkey,
            pack_pubkey_file,
            pack_require_signature,
            encoder_backend,
            encoder_kind,
            model_id,
            device,
            dtype,
            feature_dim,
            max_length,
            encode_batch,
            vision_model_id,
            vision_dim,
            media_root,
            video,
            video_max_seconds,
            video_timeout,
            media_max_bytes,
            media_max_pixels,
            cache_size,
            heads_cache_size,
            choice_head,
            untrained,
            warmup,
            backend,
            backend_url,
            backend_model,
            backend_modalities,
            backend_timeout,
            backend_retries,
            cascade_fallback_url,
            cascade_fallback_model,
            cascade_fallback_modalities,
            cascade_policy,
            cascade_threshold,
            cascade_risk_budget,
            cascade_escalation_cost,
            cascade_error_cost,
            cascade_feedback_shrinkage,
            cascade_explore,
            cascade_explore_seed,
            cascade_remote_accuracy,
            cascade_remote_accuracy_bound,
            risk_model_path,
            risk_gate_delta,
            risk_few_shot_n,
            conformal_path,
            feedback_path,
            feedback_backend,
            price_table,
            question_router,
            question_router_threshold,
            decision_threshold,
            abstain_confidence,
            decision_log,
            decision_log_state,
            decision_log_key_file,
            decision_log_ttl_hours,
            decision_log_max_events,
            decision_log_max_bytes,
            heads_index_dir,
            heads_index_verify_sha,
            limits,
            device_rank,
            device_cache,
            seed,
        };
        config.validate()?;
        Ok(config)
    }

    /// 跨字段与范围校验（启动错误 fail-closed；错误文案对齐参考实现）。
    pub fn validate(&self) -> Result<(), GscDecisionError> {
        check_dim("DECISION_FEATURE_DIM", self.feature_dim, 1, 8192)?;
        check_dim("DECISION_ENCODE_BATCH", self.encode_batch, 1, 4096)?;
        check_dim("DECISION_HEADS_CACHE_SIZE", self.heads_cache_size, 1, 1024)?;
        check_dim("DECISION_VISION_DIM", self.vision_dim, 1, 8192)?;
        check_dim(
            "DECISION_MEDIA_MAX_BYTES",
            self.media_max_bytes,
            1,
            100_000_000,
        )?;
        check_dim(
            "DECISION_MEDIA_MAX_PIXELS",
            self.media_max_pixels,
            1,
            1_000_000_000,
        )?;
        check_dim("DECISION_CACHE_SIZE", self.cache_size, 0, 1_000_000)?;
        check_positive_float("DECISION_VIDEO_MAX_SECONDS", self.video_max_seconds)?;
        check_positive_float("DECISION_VIDEO_TIMEOUT", self.video_timeout)?;
        check_positive_float("DECISION_BACKEND_TIMEOUT", self.backend_timeout)?;
        check_range_float(
            "DECISION_CASCADE_THRESHOLD",
            self.cascade_threshold,
            0.0,
            1.0,
        )?;
        check_range_float("DECISION_CASCADE_EXPLORE", self.cascade_explore, 0.0, 1.0)?;
        check_range_float(
            "DECISION_ABSTAIN_CONFIDENCE",
            self.abstain_confidence,
            0.0,
            1.0,
        )?;
        check_range_float(
            "DECISION_QUESTION_ROUTER_THRESHOLD",
            self.question_router_threshold,
            0.0,
            1.0,
        )?;
        check_range_float(
            "DECISION_CASCADE_ERROR_COST",
            self.cascade_error_cost,
            0.0,
            1_000_000.0,
        )?;
        check_range_float(
            "DECISION_CASCADE_FEEDBACK_SHRINKAGE",
            self.cascade_feedback_shrinkage,
            0.0,
            1_000_000.0,
        )?;
        check_range_float(
            "DECISION_RISK_GATE_DELTA",
            self.risk_gate_delta,
            -1_000_000.0,
            1_000_000.0,
        )?;
        if let Some(value) = self.cascade_risk_budget {
            check_range_float("DECISION_CASCADE_RISK_BUDGET", value, 0.0, 1.0)?;
        }
        if let Some(value) = self.cascade_escalation_cost {
            check_range_float("DECISION_CASCADE_ESCALATION_COST", value, 0.0, 1_000_000.0)?;
        }
        if let Some(value) = self.decision_threshold {
            check_range_float("DECISION_CASCADE_THRESHOLD", value, 0.0, 1.0)?;
        }
        self.limits.validate()?;

        if !DTYPES.contains(&self.dtype.as_str()) {
            return Err(config_error(format!(
                "DECISION_DTYPE must be one of ['bfloat16', 'float16', 'float32'], got '{}'",
                self.dtype
            )));
        }
        if !ENCODER_KINDS.contains(&self.encoder_kind.as_str()) {
            return Err(config_error(format!(
                "unknown encoder kind '{}'; expected one of ('causal', 'encoder')",
                self.encoder_kind
            )));
        }
        if !UNTRAINED_POLICIES.contains(&self.untrained.as_str()) {
            return Err(config_error(format!(
                "DECISION_UNTRAINED must be one of ('allow', 'refuse', 'fallback', 'auto'), got '{}'",
                self.untrained
            )));
        }
        if !CHOICE_HEADS.contains(&self.choice_head.as_str()) {
            return Err(config_error(format!(
                "DECISION_CHOICE_HEAD must be one of ('linear', 'option_scoring'), got '{}'",
                self.choice_head
            )));
        }
        if !matches!(self.backend.as_str(), "local" | "http" | "cascade") {
            return Err(config_error(format!(
                "DECISION_BACKEND must be one of 'local', 'http', 'cascade', got '{}'",
                self.backend
            )));
        }
        if !CASCADE_POLICIES.contains(&self.cascade_policy.as_str()) {
            return Err(config_error(format!(
                "DECISION_CASCADE_POLICY must be one of '', 'threshold', 'confidence', 'benefit', 'benefit-aware', 'conformal'; got '{}'",
                self.cascade_policy
            )));
        }
        if !matches!(
            self.cascade_remote_accuracy_bound.as_str(),
            "point" | "lower"
        ) {
            return Err(config_error(format!(
                "DECISION_CASCADE_REMOTE_ACCURACY_BOUND must be 'point' or 'lower'; got '{}'",
                self.cascade_remote_accuracy_bound
            )));
        }
        if !FEEDBACK_BACKENDS.contains(&self.feedback_backend.as_str()) {
            return Err(config_error(format!(
                "DECISION_FEEDBACK_BACKEND must be one of ('jsonl', 'sqlite'), got '{}'",
                self.feedback_backend
            )));
        }
        if !QUESTION_ROUTER_MODES.contains(&self.question_router.as_str()) {
            return Err(config_error(format!(
                "DECISION_QUESTION_ROUTER must be one of ('off', 'exact', 'embedding'), got '{}'",
                self.question_router
            )));
        }
        if !VIDEO_MODES.contains(&self.video.as_str()) {
            return Err(config_error(format!(
                "DECISION_VIDEO must be one of ('auto', 'on', 'off'), got '{}'",
                self.video
            )));
        }
        parse_modalities("DECISION_BACKEND_MODALITIES", &self.backend_modalities)?;
        parse_modalities(
            "DECISION_CASCADE_FALLBACK_MODALITIES",
            &self.cascade_fallback_modalities,
        )?;

        if self.device == DeviceSpec::Cpu && self.dtype == "float16" {
            return Err(config_error(
                "DECISION_DTYPE=float16 is not supported on CPU; use float32 or bfloat16",
            ));
        }

        if self.vision_model_id.is_some() && self.media_root.is_none() {
            return Err(config_error(
                "DECISION_MEDIA_ROOT is required when DECISION_VISION_MODEL_ID is set",
            ));
        }
        if self.backend == "http" && self.backend_url.is_none() {
            return Err(config_error(
                "DECISION_BACKEND=http requires DECISION_BACKEND_URL",
            ));
        }
        if self.backend == "cascade" && self.cascade_fallback_url.is_none() {
            return Err(config_error(
                "DECISION_BACKEND=cascade requires DECISION_CASCADE_FALLBACK_URL",
            ));
        }
        if matches!(self.cascade_policy.as_str(), "benefit" | "benefit-aware")
            && self.cascade_remote_accuracy.is_none()
        {
            return Err(config_error(
                "DECISION_CASCADE_POLICY=benefit requires DECISION_CASCADE_REMOTE_ACCURACY (см. python -m eval.competitors.fit_remote_accuracy)",
            ));
        }
        if self.pack_repo.is_some()
            && !self.checkpoint_dir.is_empty()
            && self.checkpoint_dir != DEFAULT_CHECKPOINT_DIR
        {
            return Err(config_error(
                "set either DECISION_PACK_REPO or DECISION_CHECKPOINT_DIR, not both",
            ));
        }
        if let Some(index_dir) = &self.heads_index_dir {
            if !self.checkpoint_dir.is_empty() && paths_equal(index_dir, &self.checkpoint_dir) {
                return Err(config_error(
                    "DECISION_HEADS_INDEX_DIR must not be the DECISION_CHECKPOINT_DIR itself",
                ));
            }
        }
        Ok(())
    }

    /// 生效的设备缓存路径（`None` 或空串表示禁用缓存）。
    pub fn device_cache_path(&self) -> Option<&str> {
        self.device_cache
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
    }

    /// 设置 `checkpoint_dir`。
    pub fn with_checkpoint_dir(mut self, value: impl Into<String>) -> Self {
        self.checkpoint_dir = value.into();
        self
    }

    /// 设置 `encoder_backend`。
    pub fn with_encoder_backend(mut self, value: EncoderBackendChoice) -> Self {
        self.encoder_backend = value;
        self
    }

    /// 设置 `encoder_kind`。
    pub fn with_encoder_kind(mut self, value: impl Into<String>) -> Self {
        self.encoder_kind = value.into();
        self
    }

    /// 设置 `model_id`（`Some(value)`）。
    pub fn with_model_id(mut self, value: impl Into<String>) -> Self {
        self.model_id = Some(value.into());
        self
    }

    /// 设置 `device`。
    pub fn with_device(mut self, value: DeviceSpec) -> Self {
        self.device = value;
        self
    }

    /// 设置 `dtype`。
    pub fn with_dtype(mut self, value: impl Into<String>) -> Self {
        self.dtype = value.into();
        self
    }

    /// 设置 `feature_dim`。
    pub fn with_feature_dim(mut self, value: usize) -> Self {
        self.feature_dim = value;
        self
    }

    /// 设置 `max_length`。
    pub fn with_max_length(mut self, value: Option<usize>) -> Self {
        self.max_length = value;
        self
    }

    /// 设置 `encode_batch`。
    pub fn with_encode_batch(mut self, value: usize) -> Self {
        self.encode_batch = value;
        self
    }

    /// 设置 `vision_model_id`（`Some(value)`）。
    pub fn with_vision_model_id(mut self, value: impl Into<String>) -> Self {
        self.vision_model_id = Some(value.into());
        self
    }

    /// 设置 `vision_dim`。
    pub fn with_vision_dim(mut self, value: usize) -> Self {
        self.vision_dim = value;
        self
    }

    /// 设置 `media_root`（`Some(value)`）。
    pub fn with_media_root(mut self, value: impl Into<String>) -> Self {
        self.media_root = Some(value.into());
        self
    }

    /// 设置 `video`（`auto`/`on`/`off`）。
    pub fn with_video(mut self, value: impl Into<String>) -> Self {
        self.video = value.into();
        self
    }

    /// 设置 `video_max_seconds`。
    pub fn with_video_max_seconds(mut self, value: f64) -> Self {
        self.video_max_seconds = value;
        self
    }

    /// 设置 `video_timeout`。
    pub fn with_video_timeout(mut self, value: f64) -> Self {
        self.video_timeout = value;
        self
    }

    /// 设置 `media_max_bytes`。
    pub fn with_media_max_bytes(mut self, value: usize) -> Self {
        self.media_max_bytes = value;
        self
    }

    /// 设置 `media_max_pixels`。
    pub fn with_media_max_pixels(mut self, value: usize) -> Self {
        self.media_max_pixels = value;
        self
    }

    /// 设置 `cache_size`。
    pub fn with_cache_size(mut self, value: usize) -> Self {
        self.cache_size = value;
        self
    }

    /// 设置 `heads_cache_size`。
    pub fn with_heads_cache_size(mut self, value: usize) -> Self {
        self.heads_cache_size = value;
        self
    }

    /// 设置 `choice_head`。
    pub fn with_choice_head(mut self, value: impl Into<String>) -> Self {
        self.choice_head = value.into();
        self
    }

    /// 设置 `untrained`。
    pub fn with_untrained(mut self, value: impl Into<String>) -> Self {
        self.untrained = value.into();
        self
    }

    /// 设置 `warmup`。
    pub fn with_warmup(mut self, value: bool) -> Self {
        self.warmup = value;
        self
    }

    /// 设置 `backend`。
    pub fn with_backend(mut self, value: impl Into<String>) -> Self {
        self.backend = value.into();
        self
    }

    /// 设置 `backend_url`（`Some(value)`）。
    pub fn with_backend_url(mut self, value: impl Into<String>) -> Self {
        self.backend_url = Some(value.into());
        self
    }

    /// 设置 `backend_model`。
    pub fn with_backend_model(mut self, value: impl Into<String>) -> Self {
        self.backend_model = value.into();
        self
    }

    /// 设置 `backend_modalities`。
    pub fn with_backend_modalities(mut self, value: impl Into<String>) -> Self {
        self.backend_modalities = value.into();
        self
    }

    /// 设置 `backend_timeout`。
    pub fn with_backend_timeout(mut self, value: f64) -> Self {
        self.backend_timeout = value;
        self
    }

    /// 设置 `backend_retries`。
    pub fn with_backend_retries(mut self, value: usize) -> Self {
        self.backend_retries = value;
        self
    }

    /// 设置 `cascade_fallback_url`（`Some(value)`）。
    pub fn with_cascade_fallback_url(mut self, value: impl Into<String>) -> Self {
        self.cascade_fallback_url = Some(value.into());
        self
    }

    /// 设置 `cascade_fallback_model`。
    pub fn with_cascade_fallback_model(mut self, value: impl Into<String>) -> Self {
        self.cascade_fallback_model = value.into();
        self
    }

    /// 设置 `cascade_fallback_modalities`。
    pub fn with_cascade_fallback_modalities(mut self, value: impl Into<String>) -> Self {
        self.cascade_fallback_modalities = value.into();
        self
    }

    /// 设置 `cascade_policy`。
    pub fn with_cascade_policy(mut self, value: impl Into<String>) -> Self {
        self.cascade_policy = value.into();
        self
    }

    /// 设置 `cascade_threshold`。
    pub fn with_cascade_threshold(mut self, value: f64) -> Self {
        self.cascade_threshold = value;
        self
    }

    /// 设置 `cascade_risk_budget`（`Some(value)`）。
    pub fn with_cascade_risk_budget(mut self, value: f64) -> Self {
        self.cascade_risk_budget = Some(value);
        self
    }

    /// 设置 `cascade_escalation_cost`（`Some(value)`）。
    pub fn with_cascade_escalation_cost(mut self, value: f64) -> Self {
        self.cascade_escalation_cost = Some(value);
        self
    }

    /// 设置 `cascade_error_cost`。
    pub fn with_cascade_error_cost(mut self, value: f64) -> Self {
        self.cascade_error_cost = value;
        self
    }

    /// 设置 `cascade_feedback_shrinkage`。
    pub fn with_cascade_feedback_shrinkage(mut self, value: f64) -> Self {
        self.cascade_feedback_shrinkage = value;
        self
    }

    /// 设置 `cascade_explore`。
    pub fn with_cascade_explore(mut self, value: f64) -> Self {
        self.cascade_explore = value;
        self
    }

    /// 设置 `cascade_explore_seed`（`Some(value)`）。
    pub fn with_cascade_explore_seed(mut self, value: u64) -> Self {
        self.cascade_explore_seed = Some(value);
        self
    }

    /// 设置 `cascade_remote_accuracy`（`Some(value)`）。
    pub fn with_cascade_remote_accuracy(mut self, value: impl Into<String>) -> Self {
        self.cascade_remote_accuracy = Some(value.into());
        self
    }

    /// 设置 `cascade_remote_accuracy_bound`。
    pub fn with_cascade_remote_accuracy_bound(mut self, value: impl Into<String>) -> Self {
        self.cascade_remote_accuracy_bound = value.into();
        self
    }

    /// 设置 `risk_model_path`（`Some(value)`）。
    pub fn with_risk_model_path(mut self, value: impl Into<String>) -> Self {
        self.risk_model_path = Some(value.into());
        self
    }

    /// 设置 `risk_gate_delta`。
    pub fn with_risk_gate_delta(mut self, value: f64) -> Self {
        self.risk_gate_delta = value;
        self
    }

    /// 设置 `risk_few_shot_n`。
    pub fn with_risk_few_shot_n(mut self, value: usize) -> Self {
        self.risk_few_shot_n = value;
        self
    }

    /// 设置 `conformal_path`（`Some(value)`）。
    pub fn with_conformal_path(mut self, value: impl Into<String>) -> Self {
        self.conformal_path = Some(value.into());
        self
    }

    /// 设置 `feedback_path`（`Some(value)`）。
    pub fn with_feedback_path(mut self, value: impl Into<String>) -> Self {
        self.feedback_path = Some(value.into());
        self
    }

    /// 设置 `feedback_backend`。
    pub fn with_feedback_backend(mut self, value: impl Into<String>) -> Self {
        self.feedback_backend = value.into();
        self
    }

    /// 设置 `price_table`（`Some(value)`）。
    pub fn with_price_table(mut self, value: impl Into<String>) -> Self {
        self.price_table = Some(value.into());
        self
    }

    /// 设置 `question_router`。
    pub fn with_question_router(mut self, value: impl Into<String>) -> Self {
        self.question_router = value.into();
        self
    }

    /// 设置 `question_router_threshold`。
    pub fn with_question_router_threshold(mut self, value: f64) -> Self {
        self.question_router_threshold = value;
        self
    }

    /// 设置 `decision_threshold`。
    pub fn with_decision_threshold(mut self, value: Option<f64>) -> Self {
        self.decision_threshold = value;
        self
    }

    /// 设置 `abstain_confidence`。
    pub fn with_abstain_confidence(mut self, value: f64) -> Self {
        self.abstain_confidence = value;
        self
    }

    /// 设置 `decision_log`（`Some(value)`）。
    pub fn with_decision_log(mut self, value: impl Into<String>) -> Self {
        self.decision_log = Some(value.into());
        self
    }

    /// 设置 `decision_log_state`。
    pub fn with_decision_log_state(mut self, value: bool) -> Self {
        self.decision_log_state = value;
        self
    }

    /// 设置 `decision_log_key_file`（`Some(value)`）。
    pub fn with_decision_log_key_file(mut self, value: impl Into<String>) -> Self {
        self.decision_log_key_file = Some(value.into());
        self
    }

    /// 设置 `decision_log_ttl_hours`。
    pub fn with_decision_log_ttl_hours(mut self, value: u64) -> Self {
        self.decision_log_ttl_hours = value;
        self
    }

    /// 设置 `decision_log_max_events`。
    pub fn with_decision_log_max_events(mut self, value: u64) -> Self {
        self.decision_log_max_events = value;
        self
    }

    /// 设置 `decision_log_max_bytes`。
    pub fn with_decision_log_max_bytes(mut self, value: u64) -> Self {
        self.decision_log_max_bytes = value;
        self
    }

    /// 设置 `heads_index_dir`（`Some(value)`）。
    pub fn with_heads_index_dir(mut self, value: impl Into<String>) -> Self {
        self.heads_index_dir = Some(value.into());
        self
    }

    /// 设置 `heads_index_verify_sha`。
    pub fn with_heads_index_verify_sha(mut self, value: bool) -> Self {
        self.heads_index_verify_sha = value;
        self
    }

    /// 设置 `pack_repo`（`Some(value)`）。
    pub fn with_pack_repo(mut self, value: impl Into<String>) -> Self {
        self.pack_repo = Some(value.into());
        self
    }

    /// 设置 `pack_cache`（`Some(value)`）。
    pub fn with_pack_cache(mut self, value: impl Into<String>) -> Self {
        self.pack_cache = Some(value.into());
        self
    }

    /// 设置 `pack_pubkey`（`Some(value)`）。
    pub fn with_pack_pubkey(mut self, value: impl Into<String>) -> Self {
        self.pack_pubkey = Some(value.into());
        self
    }

    /// 设置 `pack_pubkey_file`（`Some(value)`）。
    pub fn with_pack_pubkey_file(mut self, value: impl Into<String>) -> Self {
        self.pack_pubkey_file = Some(value.into());
        self
    }

    /// 设置 `pack_require_signature`。
    pub fn with_pack_require_signature(mut self, value: bool) -> Self {
        self.pack_require_signature = value;
        self
    }

    /// 设置 `limits`。
    pub fn with_limits(mut self, value: DecisionLimits) -> Self {
        self.limits = value;
        self
    }

    /// 设置 `device_rank`。
    pub fn with_device_rank(mut self, value: DeviceRank) -> Self {
        self.device_rank = value;
        self
    }

    /// 设置 `device_cache`（`Some(value)`）。
    pub fn with_device_cache(mut self, value: impl Into<String>) -> Self {
        self.device_cache = Some(value.into());
        self
    }

    /// 禁用设备排序缓存（`device_cache = None`）。
    pub fn without_device_cache(mut self) -> Self {
        self.device_cache = None;
        self
    }

    /// 设置 `seed`。
    pub fn with_seed(mut self, value: u64) -> Self {
        self.seed = value;
        self
    }
}

fn env_lookup(name: &str) -> Result<Option<String>, GscDecisionError> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(config_error(format!("{name} is not valid Unicode")))
        }
    }
}

fn config_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn quoted(value: &str) -> String {
    format!("'{value}'")
}

fn optional_string(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn string_or(raw: Option<String>, default: &str) -> String {
    match raw {
        Some(value) => value.trim().to_string(),
        None => default.to_string(),
    }
}

fn parse_dim(
    name: &str,
    raw: Option<&str>,
    default: usize,
    lo: usize,
    hi: usize,
) -> Result<usize, GscDecisionError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = raw.trim();
    let parsed: i64 = value.parse::<i64>().map_err(|_| {
        config_error(format!(
            "{name} must be an int in [{lo}, {hi}], got {}",
            quoted(value)
        ))
    })?;
    if parsed < lo as i64 || parsed > hi as i64 {
        return Err(config_error(format!(
            "{name} must be in [{lo}, {hi}], got {parsed}"
        )));
    }
    Ok(parsed as usize)
}

fn parse_float(
    name: &str,
    raw: Option<&str>,
    default: f64,
    lo: f64,
    hi: f64,
) -> Result<f64, GscDecisionError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = raw.trim();
    let parsed: f64 = value
        .parse::<f64>()
        .map_err(|_| config_error(format!("{name} must be a number in [{lo}, {hi}]")))?;
    if !parsed.is_finite() || parsed < lo || parsed > hi {
        return Err(config_error(format!(
            "{name} must be a number in [{lo}, {hi}]"
        )));
    }
    Ok(parsed)
}

fn parse_positive_float(
    name: &str,
    raw: Option<&str>,
    default: f64,
) -> Result<f64, GscDecisionError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = raw.trim();
    let parsed: f64 = value.parse::<f64>().map_err(|_| {
        config_error(format!(
            "{name} must be a positive number, got {}",
            quoted(value)
        ))
    })?;
    if !parsed.is_finite() {
        return Err(config_error(format!(
            "{name} must be a positive number, got {}",
            quoted(value)
        )));
    }
    if parsed <= 0.0 {
        return Err(config_error(format!("{name} must be > 0, got {parsed}")));
    }
    Ok(parsed)
}

fn parse_retries(raw: Option<&str>, default: usize) -> Result<usize, GscDecisionError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = raw.trim();
    let parsed: i64 = value.parse::<i64>().map_err(|_| {
        config_error(format!(
            "DECISION_BACKEND_RETRIES must be a non-negative int, got {}",
            quoted(value)
        ))
    })?;
    if parsed < 0 {
        return Err(config_error(format!(
            "DECISION_BACKEND_RETRIES must be >= 0, got {parsed}"
        )));
    }
    usize::try_from(parsed).map_err(|_| {
        config_error(format!(
            "DECISION_BACKEND_RETRIES must be >= 0, got {parsed}"
        ))
    })
}

fn parse_max_length(raw: &str) -> Result<Option<usize>, GscDecisionError> {
    let value = raw.trim().to_ascii_lowercase();
    if value.is_empty() || value == "none" || value == "0" {
        return Ok(None);
    }
    let parsed: i64 = value.parse::<i64>().map_err(|_| {
        config_error(format!(
            "DECISION_MAX_LENGTH must be a positive int or 'none', got {}",
            quoted(raw.trim())
        ))
    })?;
    if parsed >= 1 {
        Ok(Some(parsed as usize))
    } else {
        Ok(None)
    }
}

fn parse_env_int(
    name: &str,
    raw: Option<&str>,
    default: u64,
    lo: u64,
    hi: u64,
) -> Result<u64, GscDecisionError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = raw.trim();
    if value.is_empty() {
        return Ok(default);
    }
    let parsed: i64 = value
        .parse::<i64>()
        .map_err(|_| config_error(format!("{name} must be an int in [{lo}, {hi}]")))?;
    if parsed < 0 || (parsed as u64) < lo || (parsed as u64) > hi {
        return Err(config_error(format!("{name} must be in [{lo}, {hi}]")));
    }
    Ok(parsed as u64)
}

fn parse_seed(name: &str, raw: &str) -> Result<u64, GscDecisionError> {
    let value = raw.trim();
    value.parse::<u64>().map_err(|_| {
        config_error(format!(
            "{name} must be a non-negative int, got {}",
            quoted(value)
        ))
    })
}

fn parse_dtype(raw: Option<&str>) -> Result<String, GscDecisionError> {
    let value = raw.unwrap_or("float32").trim().to_ascii_lowercase();
    if DTYPES.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(config_error(format!(
            "DECISION_DTYPE must be one of ['bfloat16', 'float16', 'float32'], got {}",
            quoted(&value)
        )))
    }
}

fn resolve_encoder_kind(raw: Option<&str>) -> Result<String, GscDecisionError> {
    let value = raw.unwrap_or("encoder").trim().to_ascii_lowercase();
    if ENCODER_KINDS.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(config_error(format!(
            "unknown encoder kind {}; expected one of ('causal', 'encoder')",
            quoted(&value)
        )))
    }
}

fn resolve_untrained_policy(
    raw: Option<&str>,
    checkpoint_dir_present: bool,
) -> Result<String, GscDecisionError> {
    let value = raw.unwrap_or("auto").trim().to_ascii_lowercase();
    if value == "auto" {
        return Ok(if checkpoint_dir_present {
            "refuse".to_string()
        } else {
            "allow".to_string()
        });
    }
    if UNTRAINED_POLICIES.contains(&value.as_str()) {
        return Ok(value);
    }
    Err(config_error(format!(
        "DECISION_UNTRAINED must be one of ('allow', 'refuse', 'fallback', 'auto'), got {}",
        quoted(&value)
    )))
}

fn resolve_backend_kind(raw: Option<&str>) -> Result<String, GscDecisionError> {
    let value = raw.unwrap_or("local").trim().to_ascii_lowercase();
    if matches!(value.as_str(), "local" | "http" | "cascade") {
        Ok(value)
    } else {
        Err(config_error(format!(
            "DECISION_BACKEND must be one of 'local', 'http', 'cascade', got {}",
            quoted(&value)
        )))
    }
}

fn resolve_video_mode(raw: Option<&str>) -> Result<String, GscDecisionError> {
    let value = raw.unwrap_or("auto").trim().to_ascii_lowercase();
    if matches!(value.as_str(), "off" | "0" | "false" | "no") {
        return Ok("off".to_string());
    }
    if matches!(value.as_str(), "on" | "1" | "true" | "yes" | "require") {
        return Ok("on".to_string());
    }
    if value.is_empty() || value == "auto" {
        return Ok("auto".to_string());
    }
    Err(config_error(format!(
        "DECISION_VIDEO must be one of ('auto', 'on', 'off'), got {}",
        quoted(&value)
    )))
}

fn warmup_enabled(raw: Option<&str>) -> bool {
    let value = raw.unwrap_or("1").trim().to_ascii_lowercase();
    !matches!(value.as_str(), "0" | "false" | "no" | "off")
}

fn truthy_state(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1") | Some("true") | Some("yes")
    )
}

fn truthy_ext(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

fn parse_modalities(name: &str, value: &str) -> Result<(), GscDecisionError> {
    let mut unknown: BTreeSet<String> = BTreeSet::new();
    for part in value.split(',') {
        let token = part.trim().to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        if !MODALITIES.contains(&token.as_str()) {
            unknown.insert(token);
        }
    }
    if !unknown.is_empty() {
        let listed: Vec<String> = unknown.iter().map(|item| quoted(item)).collect();
        return Err(config_error(format!(
            "{name}: unknown modalities: [{}]",
            listed.join(", ")
        )));
    }
    Ok(())
}

fn check_dim(name: &str, value: usize, lo: usize, hi: usize) -> Result<(), GscDecisionError> {
    if value < lo || value > hi {
        Err(config_error(format!(
            "{name} must be in [{lo}, {hi}], got {value}"
        )))
    } else {
        Ok(())
    }
}

fn check_range_float(name: &str, value: f64, lo: f64, hi: f64) -> Result<(), GscDecisionError> {
    if !value.is_finite() || value < lo || value > hi {
        Err(config_error(format!(
            "{name} must be a number in [{lo}, {hi}]"
        )))
    } else {
        Ok(())
    }
}

fn check_positive_float(name: &str, value: f64) -> Result<(), GscDecisionError> {
    if !value.is_finite() || value <= 0.0 {
        Err(config_error(format!("{name} must be > 0, got {value}")))
    } else {
        Ok(())
    }
}

fn paths_equal(left: &str, right: &str) -> bool {
    let left_path = Path::new(left);
    let right_path = Path::new(right);
    match (
        std::fs::canonicalize(left_path),
        std::fs::canonicalize(right_path),
    ) {
        (Ok(left_canon), Ok(right_canon)) => left_canon == right_canon,
        _ => left.trim_end_matches('/') == right.trim_end_matches('/'),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect()
    }

    fn config_err(pairs: &[(&str, &str)]) -> GscDecisionError {
        DecisionConfig::from_map(&map(pairs)).expect_err("expected config error")
    }

    #[test]
    fn defaults_match_reference() {
        let cfg = DecisionConfig::from_map(&HashMap::new()).expect("defaults");
        assert_eq!(cfg, DecisionConfig::default());
        assert_eq!(cfg.checkpoint_dir, "checkpoints");
        assert_eq!(cfg.encoder_backend, EncoderBackendChoice::Auto);
        assert_eq!(cfg.encoder_kind, "encoder");
        assert_eq!(
            cfg.model_id,
            Some("ibm-granite/granite-embedding-311m-multilingual-r2".to_string())
        );
        assert_eq!(cfg.device, DeviceSpec::Auto);
        assert_eq!(cfg.dtype, "float32");
        assert_eq!(cfg.feature_dim, 768);
        assert_eq!(cfg.max_length, Some(256));
        assert_eq!(cfg.encode_batch, 16);
        assert_eq!(cfg.vision_dim, 512);
        assert_eq!(cfg.cache_size, 256);
        assert_eq!(cfg.heads_cache_size, 64);
        assert_eq!(cfg.choice_head, "linear");
        assert_eq!(cfg.untrained, "allow");
        assert!(cfg.warmup);
        assert_eq!(cfg.backend, "local");
        assert_eq!(cfg.backend_model, "remote");
        assert_eq!(cfg.backend_modalities, "text");
        assert_eq!(cfg.backend_timeout, 60.0);
        assert_eq!(cfg.backend_retries, 1);
        assert_eq!(cfg.cascade_policy, "");
        assert_eq!(cfg.cascade_threshold, 0.6);
        assert_eq!(cfg.decision_threshold, None);
        assert_eq!(cfg.cascade_feedback_shrinkage, 50.0);
        assert_eq!(cfg.cascade_error_cost, 1.0);
        assert_eq!(cfg.cascade_explore, 0.0);
        assert_eq!(cfg.cascade_remote_accuracy_bound, "point");
        assert_eq!(cfg.risk_few_shot_n, 10);
        assert_eq!(cfg.risk_gate_delta, 0.0);
        assert_eq!(cfg.question_router, "off");
        assert_eq!(cfg.question_router_threshold, 0.9);
        assert_eq!(cfg.abstain_confidence, 0.6);
        assert_eq!(cfg.feedback_backend, "jsonl");
        assert_eq!(cfg.decision_log_ttl_hours, 168);
        assert_eq!(cfg.decision_log_max_events, 100_000);
        assert_eq!(cfg.decision_log_max_bytes, 50_000_000);
        assert_eq!(cfg.video, "auto");
        assert_eq!(cfg.video_max_seconds, 120.0);
        assert_eq!(cfg.video_timeout, 10.0);
        assert_eq!(cfg.media_max_bytes, 10_000_000);
        assert_eq!(cfg.media_max_pixels, 40_000_000);
        assert_eq!(cfg.device_rank, DeviceRank::Performance);
        assert_eq!(cfg.device_cache.as_deref(), Some("data/device_rank.json"));
        assert_eq!(cfg.seed, 0);
        assert_eq!(cfg.limits, DecisionLimits::default());
        assert_eq!(cfg.limits.max_state_chars, 32768);
        assert_eq!(cfg.limits.max_questions, 256);
        assert_eq!(cfg.limits.max_body_bytes, 2_097_152);
        assert_eq!(cfg.limits.max_latency_ms, 5000.0);
    }

    #[test]
    fn from_map_reads_service_env() {
        let cfg = DecisionConfig::from_map(&map(&[
            ("DECISION_MODEL_ID", "org/model"),
            ("DECISION_ENCODER_KIND", "encoder"),
            ("DECISION_ENCODER_BACKEND", "cuda"),
            ("DECISION_FEATURE_DIM", "512"),
            ("DECISION_MAX_LENGTH", "none"),
            ("DECISION_ENCODE_BATCH", "8"),
            ("DECISION_DEVICE", "cuda:1"),
            ("DECISION_DTYPE", "bfloat16"),
            ("DECISION_CHOICE_HEAD", "option_scoring"),
            ("DECISION_UNTRAINED", "fallback"),
            ("DECISION_HEADS_CACHE_SIZE", "16"),
            ("DECISION_CACHE_SIZE", "0"),
            ("DECISION_WARMUP", "0"),
            ("DECISION_QUESTION_ROUTER", "exact"),
            ("DECISION_QUESTION_ROUTER_THRESHOLD", "0.75"),
        ]))
        .expect("service env");
        assert_eq!(cfg.model_id.as_deref(), Some("org/model"));
        assert_eq!(cfg.encoder_kind, "encoder");
        assert_eq!(cfg.encoder_backend, EncoderBackendChoice::Cuda);
        assert_eq!(cfg.feature_dim, 512);
        assert_eq!(cfg.max_length, None);
        assert_eq!(cfg.encode_batch, 8);
        assert_eq!(cfg.device, DeviceSpec::Cuda(Some(1)));
        assert_eq!(cfg.dtype, "bfloat16");
        assert_eq!(cfg.choice_head, "option_scoring");
        assert_eq!(cfg.untrained, "fallback");
        assert_eq!(cfg.heads_cache_size, 16);
        assert_eq!(cfg.cache_size, 0);
        assert!(!cfg.warmup);
        assert_eq!(cfg.question_router, "exact");
        assert_eq!(cfg.question_router_threshold, 0.75);
    }

    #[test]
    fn untrained_auto_follows_checkpoint_dir_presence() {
        let with_dir = DecisionConfig::from_map(&map(&[("DECISION_CHECKPOINT_DIR", "/tmp/heads")]))
            .expect("checkpoint dir");
        assert_eq!(with_dir.untrained, "refuse");
        assert_eq!(with_dir.checkpoint_dir, "/tmp/heads");

        let auto_without_dir =
            DecisionConfig::from_map(&map(&[("DECISION_UNTRAINED", "auto")])).expect("auto");
        assert_eq!(auto_without_dir.untrained, "allow");

        let explicit =
            DecisionConfig::from_map(&map(&[("DECISION_UNTRAINED", "refuse")])).expect("refuse");
        assert_eq!(explicit.untrained, "refuse");

        let err = config_err(&[("DECISION_UNTRAINED", "sometimes")]);
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(
            err.message.contains("DECISION_UNTRAINED"),
            "{}",
            err.message
        );
    }

    #[test]
    fn invalid_dim_and_float_values_report_variable_name() {
        let cases: &[(&str, &str, &str)] = &[
            (
                "DECISION_FEATURE_DIM",
                "abc",
                "DECISION_FEATURE_DIM must be an int in [1, 8192]",
            ),
            (
                "DECISION_ENCODE_BATCH",
                "0",
                "DECISION_ENCODE_BATCH must be in [1, 4096]",
            ),
            (
                "DECISION_MAX_STATE_CHARS",
                "0",
                "DECISION_MAX_STATE_CHARS must be in [1, 10000000]",
            ),
            (
                "DECISION_ABSTAIN_CONFIDENCE",
                "nan",
                "DECISION_ABSTAIN_CONFIDENCE must be a number in [0, 1]",
            ),
            (
                "DECISION_ABSTAIN_CONFIDENCE",
                "1.5",
                "DECISION_ABSTAIN_CONFIDENCE must be a number in [0, 1]",
            ),
            (
                "DECISION_BACKEND_TIMEOUT",
                "0",
                "DECISION_BACKEND_TIMEOUT must be > 0",
            ),
            (
                "DECISION_BACKEND_TIMEOUT",
                "abc",
                "DECISION_BACKEND_TIMEOUT must be a positive number",
            ),
            (
                "DECISION_BACKEND_RETRIES",
                "-1",
                "DECISION_BACKEND_RETRIES must be >= 0",
            ),
            (
                "DECISION_BACKEND_RETRIES",
                "x",
                "DECISION_BACKEND_RETRIES must be a non-negative int",
            ),
            (
                "DECISION_MAX_LENGTH",
                "many",
                "DECISION_MAX_LENGTH must be a positive int or 'none'",
            ),
            (
                "DECISION_QUESTION_ROUTER_THRESHOLD",
                "2",
                "DECISION_QUESTION_ROUTER_THRESHOLD must be in [0, 1]",
            ),
            (
                "DECISION_SEED",
                "-4",
                "DECISION_SEED must be a non-negative int",
            ),
        ];
        for (key, value, expected) in cases {
            let err = config_err(&[(*key, *value)]);
            assert_eq!(err.code, ErrorCode::RequestInvalid, "{key}");
            assert!(
                err.message.contains(*expected),
                "{key}={value}: {}",
                err.message
            );
        }
    }

    #[test]
    fn unknown_enum_values_are_rejected() {
        let cases: &[(&str, &str, &str)] = &[
            (
                "DECISION_DTYPE",
                "float64",
                "DECISION_DTYPE must be one of ['bfloat16', 'float16', 'float32']",
            ),
            (
                "DECISION_ENCODER_BACKEND",
                "metal",
                "DECISION_ENCODER_BACKEND must be one of",
            ),
            (
                "DECISION_DEVICE",
                "nvidia",
                "DECISION_DEVICE='nvidia' is not a valid device",
            ),
            (
                "DECISION_DEVICE_RANK",
                "fast",
                "DECISION_DEVICE_RANK must be one of ('performance', 'static')",
            ),
            (
                "DECISION_QUESTION_ROUTER",
                "magic",
                "DECISION_QUESTION_ROUTER must be one of ('off', 'exact', 'embedding')",
            ),
            (
                "DECISION_VIDEO",
                "maybe",
                "DECISION_VIDEO must be one of ('auto', 'on', 'off')",
            ),
            (
                "DECISION_FEEDBACK_BACKEND",
                "redis",
                "DECISION_FEEDBACK_BACKEND must be one of ('jsonl', 'sqlite')",
            ),
            (
                "DECISION_ENCODER_KIND",
                "decoder",
                "unknown encoder kind 'decoder'",
            ),
        ];
        for (key, value, expected) in cases {
            let err = config_err(&[(*key, *value)]);
            assert_eq!(err.code, ErrorCode::RequestInvalid, "{key}");
            assert!(
                err.message.contains(*expected),
                "{key}={value}: {}",
                err.message
            );
        }
    }

    #[test]
    fn limits_parse_overrides_and_bounds() {
        let cfg = DecisionConfig::from_map(&map(&[
            ("DECISION_MAX_STATE_CHARS", "1024"),
            ("DECISION_MAX_BODY_BYTES", "0"),
            ("DECISION_MAX_RISK_BUDGET", "0.5"),
            ("DECISION_MAX_LATENCY_MS", "100"),
        ]))
        .expect("limits overrides");
        assert_eq!(cfg.limits.max_state_chars, 1024);
        assert_eq!(cfg.limits.max_body_bytes, 0);
        assert_eq!(cfg.limits.max_risk_budget, 0.5);
        assert_eq!(cfg.limits.max_latency_ms, 100.0);

        let err = config_err(&[("DECISION_MAX_OPTIONS", "1")]);
        assert!(
            err.message
                .contains("DECISION_MAX_OPTIONS must be in [2, 4096]"),
            "{}",
            err.message
        );
        let err = config_err(&[("DECISION_MAX_QUESTIONS", "0")]);
        assert!(
            err.message.contains("DECISION_MAX_QUESTIONS"),
            "{}",
            err.message
        );
        let err = config_err(&[("DECISION_MAX_COST_USD", "1e9")]);
        assert!(
            err.message
                .contains("DECISION_MAX_COST_USD must be a number in [0, 1000000]"),
            "{}",
            err.message
        );
        let err = config_err(&[("DECISION_MAX_INSTRUCTIONS_CHARS", "x")]);
        assert!(
            err.message
                .contains("DECISION_MAX_INSTRUCTIONS_CHARS must be an int in [1, 1000000]"),
            "{}",
            err.message
        );
    }

    #[test]
    fn validate_reports_cross_field_errors() {
        let cfg = DecisionConfig::default().with_vision_model_id("clip-model");
        let err = cfg.validate().expect_err("vision without media root");
        assert!(
            err.message
                .contains("DECISION_MEDIA_ROOT is required when DECISION_VISION_MODEL_ID is set"),
            "{}",
            err.message
        );
        cfg.clone()
            .with_media_root("/tmp/media")
            .validate()
            .expect("vision ok");

        let err = DecisionConfig::default()
            .with_backend("http")
            .validate()
            .expect_err("http without url");
        assert!(
            err.message
                .contains("DECISION_BACKEND=http requires DECISION_BACKEND_URL"),
            "{}",
            err.message
        );
        DecisionConfig::default()
            .with_backend("http")
            .with_backend_url("http://127.0.0.1:8080")
            .validate()
            .expect("http ok");

        let err = DecisionConfig::default()
            .with_backend("cascade")
            .validate()
            .expect_err("cascade without fallback url");
        assert!(
            err.message
                .contains("DECISION_BACKEND=cascade requires DECISION_CASCADE_FALLBACK_URL"),
            "{}",
            err.message
        );
        let cascade = DecisionConfig::default()
            .with_backend("cascade")
            .with_cascade_fallback_url("http://127.0.0.1:9000");
        cascade.clone().validate().expect("cascade ok");

        let err = cascade
            .clone()
            .with_cascade_policy("benefit")
            .validate()
            .expect_err("benefit without accuracy");
        assert!(
            err.message.contains(
                "DECISION_CASCADE_POLICY=benefit requires DECISION_CASCADE_REMOTE_ACCURACY"
            ),
            "{}",
            err.message
        );
        let err = cascade
            .clone()
            .with_cascade_policy("benefit")
            .with_cascade_remote_accuracy("0.8")
            .with_cascade_remote_accuracy_bound("upper")
            .validate()
            .expect_err("bad bound");
        assert!(
            err.message
                .contains("DECISION_CASCADE_REMOTE_ACCURACY_BOUND must be 'point' or 'lower'"),
            "{}",
            err.message
        );
        cascade
            .with_cascade_policy("benefit")
            .with_cascade_remote_accuracy("0.8")
            .with_cascade_remote_accuracy_bound("lower")
            .validate()
            .expect("benefit ok");

        let err = DecisionConfig::default()
            .with_backend("grpc")
            .validate()
            .expect_err("bad backend");
        assert!(
            err.message
                .contains("DECISION_BACKEND must be one of 'local', 'http', 'cascade'"),
            "{}",
            err.message
        );
        let err = DecisionConfig::default()
            .with_cascade_policy("weird")
            .validate()
            .expect_err("bad policy");
        assert!(
            err.message
                .contains("DECISION_CASCADE_POLICY must be one of '', 'threshold'"),
            "{}",
            err.message
        );
        let err = DecisionConfig::default()
            .with_choice_head("bilinear")
            .validate()
            .expect_err("bad choice head");
        assert!(
            err.message
                .contains("DECISION_CHOICE_HEAD must be one of ('linear', 'option_scoring')"),
            "{}",
            err.message
        );
        let err = DecisionConfig::default()
            .with_backend_modalities("audio")
            .validate()
            .expect_err("bad modalities");
        assert!(
            err.message.contains("DECISION_BACKEND_MODALITIES")
                && err.message.contains("unknown modalities"),
            "{}",
            err.message
        );
    }

    #[test]
    fn validate_checks_dtype_device_paths_and_ranges() {
        let err = DecisionConfig::default()
            .with_device(DeviceSpec::Cpu)
            .with_dtype("float16")
            .validate()
            .expect_err("cpu float16");
        assert!(
            err.message.contains(
                "DECISION_DTYPE=float16 is not supported on CPU; use float32 or bfloat16"
            ),
            "{}",
            err.message
        );
        DecisionConfig::default()
            .with_device(DeviceSpec::Cpu)
            .with_dtype("bfloat16")
            .validate()
            .expect("cpu bfloat16 ok");

        let err = DecisionConfig::default()
            .with_pack_repo("owner/name")
            .with_checkpoint_dir("/tmp/custom-heads")
            .validate()
            .expect_err("pack repo plus checkpoint dir");
        assert!(
            err.message
                .contains("set either DECISION_PACK_REPO or DECISION_CHECKPOINT_DIR, not both"),
            "{}",
            err.message
        );
        DecisionConfig::default()
            .with_pack_repo("owner/name")
            .validate()
            .expect("pack repo with default checkpoint dir ok");

        let err = DecisionConfig::default()
            .with_checkpoint_dir("/tmp/same-heads")
            .with_heads_index_dir("/tmp/same-heads")
            .validate()
            .expect_err("index equals checkpoint dir");
        assert!(
            err.message.contains(
                "DECISION_HEADS_INDEX_DIR must not be the DECISION_CHECKPOINT_DIR itself"
            ),
            "{}",
            err.message
        );

        let err = DecisionConfig::default()
            .with_untrained("maybe")
            .validate()
            .expect_err("bad untrained");
        assert!(
            err.message.contains("DECISION_UNTRAINED"),
            "{}",
            err.message
        );

        let err = DecisionConfig::default()
            .with_feature_dim(0)
            .validate()
            .expect_err("feature dim out of range");
        assert!(
            err.message
                .contains("DECISION_FEATURE_DIM must be in [1, 8192], got 0"),
            "{}",
            err.message
        );

        let limits = DecisionLimits {
            max_media_items: 0,
            ..DecisionLimits::default()
        };
        let err = DecisionConfig::default()
            .with_limits(limits)
            .validate()
            .expect_err("limit out of range");
        assert!(
            err.message
                .contains("DECISION_MAX_MEDIA_ITEMS must be in [1, 1024], got 0"),
            "{}",
            err.message
        );
    }

    #[test]
    fn from_map_reads_cascade_log_and_device_env() {
        let cfg = DecisionConfig::from_map(&map(&[
            ("DECISION_BACKEND", "cascade"),
            ("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000"),
            ("DECISION_CASCADE_FALLBACK_MODEL", "remote-big"),
            ("DECISION_CASCADE_FALLBACK_MODALITIES", "text,image"),
            ("DECISION_CASCADE_THRESHOLD", "0.7"),
            ("DECISION_CASCADE_POLICY", "benefit"),
            ("DECISION_CASCADE_REMOTE_ACCURACY", "0.85"),
            ("DECISION_CASCADE_REMOTE_ACCURACY_BOUND", "lower"),
            ("DECISION_CASCADE_ESCALATION_COST", "0.02"),
            ("DECISION_CASCADE_ERROR_COST", "2.0"),
            ("DECISION_CASCADE_FEEDBACK_SHRINKAGE", "25"),
            ("DECISION_CASCADE_EXPLORE", "0.1"),
            ("DECISION_CASCADE_EXPLORE_SEED", "42"),
            ("DECISION_CASCADE_RISK_BUDGET", "0.25"),
            ("DECISION_RISK_FEW_SHOT_N", "5"),
            ("DECISION_RISK_GATE_DELTA", "-0.1"),
            ("DECISION_FEEDBACK_PATH", "/tmp/feedback.jsonl"),
            ("DECISION_FEEDBACK_BACKEND", "sqlite"),
            ("DECISION_DECISION_LOG", "/tmp/decision-log.jsonl"),
            ("DECISION_DECISION_LOG_STATE", "1"),
            ("DECISION_DECISION_LOG_KEY_FILE", "/tmp/key.bin"),
            ("DECISION_DECISION_LOG_TTL_HOURS", "24"),
            ("DECISION_DECISION_LOG_MAX_EVENTS", "10"),
            ("DECISION_DECISION_LOG_MAX_BYTES", "1000"),
            ("DECISION_VIDEO", "off"),
            ("DECISION_MAX_LENGTH", "0"),
            ("DECISION_DEVICE_RANK", "static"),
            ("DECISION_DEVICE_CACHE", ""),
            ("DECISION_SEED", "7"),
        ]))
        .expect("cascade env");
        assert_eq!(cfg.backend, "cascade");
        assert_eq!(
            cfg.cascade_fallback_url.as_deref(),
            Some("http://127.0.0.1:9000")
        );
        assert_eq!(cfg.cascade_fallback_model, "remote-big");
        assert_eq!(cfg.cascade_fallback_modalities, "text,image");
        assert_eq!(cfg.cascade_threshold, 0.7);
        assert_eq!(cfg.decision_threshold, Some(0.7));
        assert_eq!(cfg.cascade_policy, "benefit");
        assert_eq!(cfg.cascade_remote_accuracy.as_deref(), Some("0.85"));
        assert_eq!(cfg.cascade_remote_accuracy_bound, "lower");
        assert_eq!(cfg.cascade_escalation_cost, Some(0.02));
        assert_eq!(cfg.cascade_error_cost, 2.0);
        assert_eq!(cfg.cascade_feedback_shrinkage, 25.0);
        assert_eq!(cfg.cascade_explore, 0.1);
        assert_eq!(cfg.cascade_explore_seed, Some(42));
        assert_eq!(cfg.cascade_risk_budget, Some(0.25));
        assert_eq!(cfg.risk_few_shot_n, 5);
        assert_eq!(cfg.risk_gate_delta, -0.1);
        assert_eq!(cfg.feedback_path.as_deref(), Some("/tmp/feedback.jsonl"));
        assert_eq!(cfg.feedback_backend, "sqlite");
        assert_eq!(cfg.decision_log.as_deref(), Some("/tmp/decision-log.jsonl"));
        assert!(cfg.decision_log_state);
        assert_eq!(cfg.decision_log_key_file.as_deref(), Some("/tmp/key.bin"));
        assert_eq!(cfg.decision_log_ttl_hours, 24);
        assert_eq!(cfg.decision_log_max_events, 10);
        assert_eq!(cfg.decision_log_max_bytes, 1000);
        assert_eq!(cfg.video, "off");
        assert_eq!(cfg.max_length, None);
        assert_eq!(cfg.device_rank, DeviceRank::Static);
        assert_eq!(cfg.device_cache, None);
        assert_eq!(cfg.device_cache_path(), None);
        assert_eq!(cfg.seed, 7);
    }

    #[test]
    fn builder_chain_and_device_cache_path_helpers() {
        let cfg = DecisionConfig::default()
            .with_checkpoint_dir("/tmp/heads")
            .with_encoder_backend(EncoderBackendChoice::Cpu)
            .with_device(DeviceSpec::Cuda(Some(0)))
            .with_dtype("bfloat16")
            .with_model_id("org/model")
            .with_feature_dim(1024)
            .with_max_length(Some(128))
            .with_encode_batch(4)
            .with_backend("http")
            .with_backend_url("http://127.0.0.1:8080")
            .with_backend_timeout(30.0)
            .with_backend_retries(2)
            .with_cascade_policy("threshold")
            .with_cascade_threshold(0.55)
            .with_cascade_error_cost(0.5)
            .with_cascade_feedback_shrinkage(10.0)
            .with_cascade_explore(0.05)
            .with_feedback_path("/tmp/fb.jsonl")
            .with_choice_head("option_scoring")
            .with_untrained("refuse")
            .with_question_router("embedding")
            .with_question_router_threshold(0.8)
            .with_seed(11)
            .with_limits(DecisionLimits::default())
            .with_device_cache("data/custom-rank.json");
        cfg.validate().expect("builder config valid");
        assert_eq!(cfg.feature_dim, 1024);
        assert_eq!(cfg.max_length, Some(128));
        assert_eq!(cfg.device, DeviceSpec::Cuda(Some(0)));
        assert_eq!(cfg.device_cache_path(), Some("data/custom-rank.json"));
        assert_eq!(cfg.clone().without_device_cache().device_cache_path(), None);
        assert_eq!(
            DecisionConfig::default()
                .with_device_cache("  ")
                .device_cache_path(),
            None
        );
    }
}
