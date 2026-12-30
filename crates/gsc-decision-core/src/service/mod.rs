//! 决策服务与可内嵌库 API：特征/头缓存、checkpoint 解析、解释、策略拒答、
//! 审计/统计与同步 `DecisionEngine`（REQ-LIB-EMBED-1、REQ-ENC-CACHE-3、
//! REQ-PERF-BATCH-1、REQ-PERF-CONCURRENCY-2、REQ-EXPLAIN-PAYLOAD-1、
//! REQ-POLICY-ABSTAIN-2）。
//!
//! 行为真源：`~/code/tools/decision-cascade/api/server/service.py`、
//! `api/server/main.py` 的 `/decisions` 流程与 `api/server/policy.py`。
//!
//! 线程安全：`DecisionService` 与 `DecisionEngine` 的所有可变状态均在
//! `Mutex`/`Atomic` 内，无全局状态，同一进程可创建多个实例。

pub mod explain;
pub mod policy;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use indexmap::IndexMap;
use lru::LruCache;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

#[cfg(feature = "http-client")]
use crate::backend::benefit_cascade::{BenefitAwareCascadeBackend, BenefitConfig, Bound};
#[cfg(feature = "http-client")]
use crate::backend::cascade::CascadeBackend;
#[cfg(feature = "http-client")]
use crate::backend::conformal_cascade::ConformalCascadeBackend;
#[cfg(feature = "http-client")]
use crate::backend::http::{parse_modalities, HttpSystemOneBackend};
use crate::backend::local::{LocalEngine, LocalHeadsBackend};
use crate::backend::pricing::{load_price_table, PriceTable};
#[cfg(feature = "http-client")]
use crate::backend::risk_cascade::{RiskAwareCascadeBackend, RiskAwareConfig};
use crate::backend::router::route_questions;
use crate::backend::usage::{decorate_usage, UsageBackendKind, UsageDecoration};
use crate::backend::{Backend, MediaInput};
#[cfg(feature = "http-client")]
use crate::benefit::{load_remote_accuracy_with, BenefitParams, DEFAULT_LEDGER_SIZE};
use crate::config::{DecisionConfig, DecisionLimits};
#[cfg(feature = "http-client")]
use crate::conformal::validate_certificate;
use crate::encoder::{HashStateEncoder, ShardedFeatureCache, StateEncoder};
use crate::error::{ErrorCode, GscDecisionError};
use crate::heads::{build_option_embeddings, DecisionHeads};
use crate::media::{
    encode_media, fuse_features, media_settings_from_kwargs, resolve_media_ref,
    video::detect as detect_video, MediaSettings, VisionEncoder,
};
use crate::pack::{checkpoint_paths, find_checkpoint, UntrainedPolicy};
use crate::question::{
    build_prompt, questions_signature, spec_to_dict, validate_question_spec, QuestionSpec,
};
#[cfg(feature = "http-client")]
use crate::risk::{gate_verdict, ErrorRiskModel};
use crate::schema::DecisionResult;
use crate::store::audit::{AuditRecord, DecisionAuditLog};
use crate::store::feedback::{create_feedback_store, FeedbackStore};
use crate::store::stats::Stats;

use self::explain::{
    explain as build_explain_payload, pack_ece, pack_examples, pack_gate, ExplainRequest,
    NeighborSource, EXPLAIN_MAX_NEIGHBORS, EXPLAIN_MAX_SOURCE, EXPLAIN_NEIGHBORS,
};
use self::policy::{
    apply_policy, validate_cost_budget, validate_policy, Policy, PolicyContext, PolicyOutcome,
};

/// 头缓存条目：头、是否来自训练 checkpoint、来源路径。
struct HeadsEntry {
    heads: Arc<DecisionHeads>,
    trained: bool,
    source: Option<PathBuf>,
}

/// `DecisionService` 构造参数（线程安全服务可同进程多实例）。
#[derive(Clone)]
pub struct ServiceParams {
    /// 状态编码器（缺省 `HashStateEncoder(dim)`）。
    pub encoder: Option<Arc<dyn StateEncoder>>,
    /// 特征维度（与编码器输出一致）。
    pub dim: usize,
    /// 未训练头种子。
    pub seed: u64,
    /// checkpoint 根目录。
    pub checkpoint_dir: Option<PathBuf>,
    /// 特征缓存容量（0 关闭）。
    pub cache_size: usize,
    /// 头缓存容量（`1..=1024`）。
    pub heads_cache_size: usize,
    /// 视觉编码器（配置媒体时提供）。
    pub vision_encoder: Option<Arc<dyn VisionEncoder>>,
    /// 未训练头策略。
    pub untrained_policy: UntrainedPolicy,
    /// 选择头类型（`linear` | `option_scoring`）。
    pub choice_head: String,
    /// 问题路由模式（`off` | `exact` | `embedding`）。
    pub question_router: String,
    /// 问题路由阈值。
    pub question_router_threshold: f64,
    /// 显式决策阈值（explain calibration 用）。
    pub decision_threshold: Option<f64>,
    /// 共享 heads 索引（多 worker 进程共享）。
    pub shared_index: Option<Arc<crate::pack::SharedHeadsIndex>>,
    /// 媒体解析设置。
    pub media_settings: MediaSettings,
    /// 视频模式（`auto` | `on` | `off`）。
    pub video_mode: String,
    /// 视频最长秒数。
    pub video_max_seconds: f64,
    /// 视频抽帧超时秒数。
    pub video_timeout: f64,
    /// 编码器 HF id（hash 编码器为 `None`）。
    pub encoder_id: Option<String>,
}

impl Default for ServiceParams {
    fn default() -> Self {
        Self {
            encoder: None,
            dim: HashStateEncoder::DEFAULT_DIM,
            seed: 0,
            checkpoint_dir: None,
            cache_size: 256,
            heads_cache_size: 64,
            vision_encoder: None,
            untrained_policy: UntrainedPolicy::Allow,
            choice_head: "linear".to_string(),
            question_router: "off".to_string(),
            question_router_threshold: 0.9,
            decision_threshold: None,
            shared_index: None,
            media_settings: MediaSettings::default(),
            video_mode: "auto".to_string(),
            video_max_seconds: 120.0,
            video_timeout: 10.0,
            encoder_id: None,
        }
    }
}

/// 本地决策服务（缓存 + checkpoint 解析 + 头前向 + 解释）。
pub struct DecisionService {
    encoder: Arc<dyn StateEncoder>,
    dim: usize,
    #[allow(dead_code)]
    seed: u64,
    checkpoint_dir: Option<PathBuf>,
    cache_size: usize,
    heads_cache_size: usize,
    vision_encoder: Option<Arc<dyn VisionEncoder>>,
    untrained_policy: UntrainedPolicy,
    choice_head: String,
    question_router: String,
    question_router_threshold: f64,
    decision_threshold: Option<f64>,
    shared_index: Option<Arc<crate::pack::SharedHeadsIndex>>,
    media_settings: MediaSettings,
    video_mode: String,
    video_max_seconds: f64,
    video_timeout: f64,
    encoder_id: Option<String>,
    feature_cache: ShardedFeatureCache,
    heads_cache: Mutex<LruCache<String, Arc<HeadsEntry>>>,
    warmup_done: AtomicBool,
}

impl DecisionService {
    /// 按参数构造服务；校验头缓存容量、选择头类型与路由配置等启动期约束。
    pub fn new(params: ServiceParams) -> Result<Self, GscDecisionError> {
        let dim = params.dim;
        let encoder: Arc<dyn StateEncoder> = params
            .encoder
            .unwrap_or_else(|| Arc::new(HashStateEncoder::new(dim)));
        let heads_cache_size = params.heads_cache_size.clamp(1, 1024);
        let choice_head = params.choice_head.trim().to_ascii_lowercase();
        if !matches!(choice_head.as_str(), "linear" | "option_scoring") {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "choice_head must be one of [\"linear\", \"option_scoring\"], got {choice_head:?}"
                ),
            ));
        }
        let router = params.question_router.trim().to_ascii_lowercase();
        if !matches!(router.as_str(), "off" | "exact" | "embedding") {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!(
                    "question_router must be one of [\"off\", \"exact\", \"embedding\"], got {router:?}"
                ),
            ));
        }
        let threshold = params.question_router_threshold;
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("question_router_threshold must be in [0, 1], got {threshold}"),
            ));
        }
        let feature_cache = ShardedFeatureCache::new(params.cache_size);
        let heads_capacity = NonZeroUsize::new(heads_cache_size)
            .ok_or_else(|| GscDecisionError::new(ErrorCode::Internal, "heads cache capacity"))?;
        Ok(Self {
            encoder,
            dim,
            seed: params.seed,
            checkpoint_dir: params.checkpoint_dir,
            cache_size: params.cache_size,
            heads_cache_size,
            vision_encoder: params.vision_encoder,
            untrained_policy: params.untrained_policy,
            choice_head,
            question_router: router,
            question_router_threshold: threshold,
            decision_threshold: params.decision_threshold,
            shared_index: params.shared_index,
            media_settings: params.media_settings,
            video_mode: params.video_mode,
            video_max_seconds: params.video_max_seconds,
            video_timeout: params.video_timeout,
            encoder_id: params.encoder_id,
            feature_cache,
            heads_cache: Mutex::new(LruCache::new(heads_capacity)),
            warmup_done: AtomicBool::new(false),
        })
    }

    /// 用 `DecisionConfig` + 已构建编码器构造服务（`DecisionEngine` 的接线点）。
    pub fn from_config(
        config: &DecisionConfig,
        encoder: Arc<dyn StateEncoder>,
        vision_encoder: Option<Arc<dyn VisionEncoder>>,
    ) -> Result<Self, GscDecisionError> {
        let checkpoint_explicit = !config.checkpoint_dir.trim().is_empty();
        let untrained_policy =
            UntrainedPolicy::parse_with_checkpoint_dir(&config.untrained, checkpoint_explicit)?;
        let dim = encoder.feature_dim();
        let checkpoint_dir = if checkpoint_explicit {
            Some(PathBuf::from(config.checkpoint_dir.clone()))
        } else {
            None
        };
        let root = config
            .media_root
            .as_ref()
            .filter(|value| !value.trim().is_empty())
            .map(PathBuf::from);
        let media_settings = MediaSettings {
            root,
            max_bytes: config.media_max_bytes as u64,
            max_pixels: config.media_max_pixels as u64,
            vision_dim: config.vision_dim,
        };
        let params = ServiceParams {
            encoder: Some(encoder),
            dim,
            seed: config.seed,
            checkpoint_dir,
            cache_size: config.cache_size,
            heads_cache_size: config.heads_cache_size,
            vision_encoder,
            untrained_policy,
            choice_head: config.choice_head.clone(),
            question_router: config.question_router.clone(),
            question_router_threshold: config.question_router_threshold,
            decision_threshold: config.decision_threshold,
            shared_index: None,
            media_settings,
            video_mode: config.video.clone(),
            video_max_seconds: config.video_max_seconds,
            video_timeout: config.video_timeout,
            encoder_id: None,
        };
        Self::new(params)
    }

    /// 服务支持的输入模态（`text`，配置了视觉编码器时加 `image`/`video`）。
    pub fn modalities(&self) -> BTreeSet<String> {
        let mut supported = BTreeSet::new();
        supported.insert("text".to_string());
        if self.vision_encoder.is_some() {
            supported.insert("image".to_string());
            supported.insert("video".to_string());
        }
        supported
    }

    /// 已加载（缓存）头的问题名集合。
    pub fn known_questions(&self) -> BTreeSet<String> {
        let cache = self.heads_cache.lock();
        let mut names = BTreeSet::new();
        for (_, entry) in cache.iter() {
            names.extend(entry.heads.questions.keys().cloned());
        }
        names
    }

    /// 编码器 HF id（hash 编码器为 `None`）。
    pub fn encoder_id(&self) -> Option<String> {
        self.encoder_id.clone()
    }

    fn heads_key(dim: usize, questions: &IndexMap<String, QuestionSpec>) -> String {
        format!("{dim}:{}", questions_signature(questions))
    }

    fn trim_heads_cache(&self, cache: &mut LruCache<String, Arc<HeadsEntry>>) {
        while cache.len() > self.heads_cache_size {
            cache.pop_lru();
        }
    }

    fn checkpoint_dir_string(&self) -> Option<String> {
        self.checkpoint_dir
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned())
    }

    fn find_checkpoint_for(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
        dim: usize,
    ) -> Option<PathBuf> {
        let dir = self.checkpoint_dir.as_deref()?;
        find_checkpoint(
            dir,
            questions,
            dim,
            &self.choice_head,
            self.encoder_id.as_deref(),
            self.shared_index.as_deref(),
        )
    }

    /// 取（或构造并加载）某个问题集的头，返回 `(heads, trained)`。
    fn ensure_heads(
        &self,
        dim: usize,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<(Arc<DecisionHeads>, bool), GscDecisionError> {
        let key = Self::heads_key(dim, questions);
        {
            let mut cache = self.heads_cache.lock();
            if let Some(entry) = cache.get(&key).cloned() {
                return Ok((entry.heads.clone(), entry.trained));
            }
        }
        let option_embeddings = if self.choice_head == "option_scoring" {
            Some(build_option_embeddings(
                questions,
                &|prompts: &[String]| self.encode_prompts(prompts, true),
            )?)
        } else {
            None
        };
        let mut heads = DecisionHeads::new(
            dim,
            questions,
            &self.choice_head,
            option_embeddings.as_ref(),
        )?;
        let mut trained = false;
        let mut source = None;
        if let Some(path) = self.find_checkpoint_for(questions, dim) {
            // 不兼容或损坏的 checkpoint 被忽略：退回未训练头并由未训练策略裁决。
            if let Ok(loaded) = DecisionHeads::load_checkpoint(&path, option_embeddings.as_ref()) {
                if loaded.dim == dim && loaded.choice_head == self.choice_head {
                    heads = loaded;
                    trained = true;
                    source = Some(path);
                }
            }
        }
        let entry = Arc::new(HeadsEntry {
            heads: Arc::new(heads),
            trained,
            source,
        });
        {
            let mut cache = self.heads_cache.lock();
            cache.put(key, entry.clone());
            self.trim_heads_cache(&mut cache);
        }
        Ok((entry.heads.clone(), entry.trained))
    }

    /// 返回问题集对应的头（跨请求 LRU 缓存，容量 `1..=1024`）。
    pub fn get_heads(
        &self,
        dim: usize,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<Arc<DecisionHeads>, GscDecisionError> {
        self.ensure_heads(dim, questions).map(|(heads, _)| heads)
    }

    /// 当前问题集是否有已加载的 trained checkpoint（按服务 `dim` 查缓存）。
    pub fn is_trained(&self, questions: &IndexMap<String, QuestionSpec>) -> bool {
        let key = Self::heads_key(self.dim, questions);
        let cache = self.heads_cache.lock();
        cache.peek(&key).map(|entry| entry.trained).unwrap_or(false)
    }

    /// 服务配置与已加载头快照（信息快照 载荷）。
    #[must_use]
    pub fn info(&self) -> Value {
        let cache = self.heads_cache.lock();
        let heads: Vec<Value> = cache
            .iter()
            .map(|(key, entry)| {
                let (dim, signature) = key.split_once(':').unwrap_or(("0", ""));
                json!({
                    "dim": dim.parse::<usize>().unwrap_or(0),
                    "signature": signature,
                    "trained": entry.trained,
                    "source": entry.source.as_ref().map(|path| path.to_string_lossy().into_owned()),
                })
            })
            .collect();
        json!({
            "encoder": self.encoder.name(),
            "dim": self.dim,
            "untrained_policy": self.untrained_policy.as_str(),
            "choice_head": self.choice_head,
            "checkpoint_dir": self.checkpoint_dir_string(),
            "heads": heads,
            "heads_cache": {"size": cache.len(), "limit": self.heads_cache_size},
            "feature_cache": {"size": self.feature_cache.len(), "limit": self.feature_cache.capacity()},
            "heads_index": self
                .shared_index
                .as_ref()
                .map(|index| index.stats())
                .unwrap_or_else(|| json!({"enabled": false})),
        })
    }

    /// 服务就绪状态：编码器可用且（`refuse` 策略下）检查点可读。
    #[must_use]
    pub fn readiness(&self) -> Value {
        let mut reasons: Vec<String> = Vec::new();
        let encoder_name = self.encoder.name();
        let encoder_ready = !encoder_name.is_empty();
        if !encoder_ready {
            reasons.push("encoder is not loaded".to_string());
        }
        let vision_loaded = true;
        let packs = match &self.checkpoint_dir {
            Some(dir) if dir.is_dir() => checkpoint_paths(dir).len(),
            _ => 0,
        };
        let heads_loaded = {
            let cache = self.heads_cache.lock();
            cache.iter().filter(|(_, entry)| entry.trained).count()
        };
        if matches!(self.untrained_policy, UntrainedPolicy::Refuse) {
            if packs == 0 {
                reasons.push("no trained checkpoints for untrained_policy=refuse".to_string());
            } else if self.warmup_done.load(Ordering::Acquire) && heads_loaded == 0 {
                reasons.push("checkpoints are not readable by this service".to_string());
            }
        }
        json!({
            "ready": reasons.is_empty(),
            "reasons": reasons,
            "encoder": encoder_name,
            "encoder_loaded": encoder_ready,
            "vision_loaded": vision_loaded,
            "untrained_policy": self.untrained_policy.as_str(),
            "checkpoint_dir": self.checkpoint_dir_string(),
            "checkpoints": packs,
            "heads_loaded": heads_loaded,
        })
    }

    /// 来自实际加载 pack 的问题规格（用于问题路由目录）；同名冲突项剔除。
    pub fn known_specs(&self) -> IndexMap<String, QuestionSpec> {
        let mut cached: Vec<Arc<DecisionHeads>> = {
            let cache = self.heads_cache.lock();
            cache
                .iter()
                .filter(|(_, entry)| entry.source.is_some())
                .map(|(_, entry)| entry.heads.clone())
                .collect()
        };
        cached.sort_by_key(|heads| questions_signature(&heads.questions));
        let mut specs: IndexMap<String, QuestionSpec> = IndexMap::new();
        let mut conflicts: HashSet<String> = HashSet::new();
        for heads in cached {
            for (name, spec) in &heads.questions {
                match specs.get(name) {
                    Some(existing) if existing != spec => {
                        conflicts.insert(name.clone());
                    }
                    Some(_) => {}
                    None => {
                        specs.insert(name.clone(), spec.clone());
                    }
                }
            }
        }
        for name in conflicts {
            specs.shift_remove(&name);
        }
        specs
    }

    /// 应用 `DECISION_QUESTION_ROUTER` 到输入问题，返回 `(routed, transfers)`。
    pub fn route(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<(IndexMap<String, QuestionSpec>, IndexMap<String, String>), GscDecisionError> {
        if self.question_router == "off" {
            return Ok((questions.clone(), IndexMap::new()));
        }
        let catalog = self.known_specs();
        let threshold = self.question_router_threshold;
        if self.question_router == "embedding" {
            let encode = |texts: &[String]| self.encoder.encode(texts);
            route_questions(
                questions,
                &catalog,
                &self.question_router,
                threshold,
                Some(&encode),
            )
        } else {
            route_questions(questions, &catalog, &self.question_router, threshold, None)
        }
    }

    /// 对 prompt 批次编码（可带特征 LRU 缓存），返回按输入顺序的特征行。
    ///
    /// 缓存键为 prompt 字符串（参考实现 `_feature_cache`）；未命中的 prompt 去重后
    /// 一次批量编码，单次调用内重复 prompt 只编码一次。
    pub(crate) fn encode_prompts(
        &self,
        prompts: &[String],
        use_cache: bool,
    ) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        if !use_cache || self.cache_size == 0 {
            let rows = self.encoder.encode(prompts)?;
            if rows.len() != prompts.len() {
                return Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    format!(
                        "encoder returned {} rows for {} prompts",
                        rows.len(),
                        prompts.len()
                    ),
                ));
            }
            return Ok(rows);
        }
        let mut rows: Vec<Option<Vec<f32>>> = vec![None; prompts.len()];
        let mut missing_prompts: Vec<String> = Vec::new();
        for (index, prompt) in prompts.iter().enumerate() {
            if let Some(vector) = self.feature_cache.get(prompt) {
                rows[index] = Some(vector);
            } else if !missing_prompts.contains(prompt) {
                missing_prompts.push(prompt.clone());
            }
        }
        if !missing_prompts.is_empty() {
            let encoded = self.encoder.encode(&missing_prompts)?;
            if encoded.len() != missing_prompts.len() {
                return Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    format!(
                        "encoder returned {} rows for {} prompts",
                        encoded.len(),
                        missing_prompts.len()
                    ),
                ));
            }
            let mut by_prompt: HashMap<&str, &Vec<f32>> = HashMap::new();
            for (prompt, vector) in missing_prompts.iter().zip(encoded.iter()) {
                by_prompt.insert(prompt.as_str(), vector);
            }
            for (index, prompt) in prompts.iter().enumerate() {
                if rows[index].is_none() {
                    if let Some(vector) = by_prompt.get(prompt.as_str()) {
                        rows[index] = Some((*vector).clone());
                    }
                }
            }
            for (prompt, vector) in missing_prompts.iter().zip(encoded.iter()) {
                self.feature_cache.put(prompt.clone(), vector.clone());
            }
        }
        rows.into_iter()
            .map(|row| {
                row.ok_or_else(|| {
                    GscDecisionError::new(ErrorCode::Internal, "missing feature row after encode")
                })
            })
            .collect()
    }

    fn check_trained(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
        trained: bool,
    ) -> Result<(), GscDecisionError> {
        if trained || matches!(self.untrained_policy, UntrainedPolicy::Allow) {
            return Ok(());
        }
        Err(GscDecisionError::untrained_heads(
            questions_signature(questions),
            self.checkpoint_dir_string(),
        ))
    }

    fn encode_media_vector(
        &self,
        media: &MediaInput,
        max_frames: usize,
        weight: f64,
    ) -> Result<Option<Vec<f32>>, GscDecisionError> {
        let Some(vision) = self.vision_encoder.as_ref() else {
            if media.has_media() {
                return Err(GscDecisionError::new(
                    ErrorCode::ModalityNotSupported,
                    "service does not support modalities [\"image\", \"video\"]; \
                     configure a matching vision encoder",
                ));
            }
            return Ok(None);
        };
        let mut images: Vec<Vec<u8>> = Vec::new();
        if let Some(items) = &media.images {
            for item in items {
                images.push(resolve_media_ref(item, &self.media_settings)?.into_bytes());
            }
        }
        let mut videos: Vec<Vec<Vec<u8>>> = Vec::new();
        if let Some(items) = &media.videos {
            let tool = detect_video(
                &self.video_mode,
                self.video_max_seconds,
                Duration::from_secs_f64(self.video_timeout),
            )?
            .ok_or_else(|| {
                GscDecisionError::new(
                    ErrorCode::MediaInvalid,
                    "video analysis requires ffmpeg/ffprobe",
                )
            })?;
            for item in items {
                let bytes = resolve_media_ref(item, &self.media_settings)?.into_bytes();
                let path = write_temp_media(&bytes)?;
                let frames = tool.frames(&path, max_frames, self.media_settings.max_pixels);
                let _ = fs::remove_file(&path);
                videos.push(frames?);
            }
        }
        encode_media(
            if images.is_empty() {
                None
            } else {
                Some(images.as_slice())
            },
            if videos.is_empty() {
                None
            } else {
                Some(videos.as_slice())
            },
            vision.as_ref(),
            max_frames,
            weight,
        )
    }

    /// 单状态决策：编码 → 媒体融合 → 头前向（有媒体时不使用特征缓存）。
    pub fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<IndexMap<String, DecisionResult>, GscDecisionError> {
        if questions.is_empty() {
            return Ok(IndexMap::new());
        }
        let has_media = media.has_media();
        if has_media {
            let requested = media.requested_modalities();
            let supported = self.modalities();
            let missing: Vec<String> = requested
                .iter()
                .filter(|modality| !supported.contains(*modality))
                .cloned()
                .collect();
            if !missing.is_empty() {
                return Err(GscDecisionError::new(
                    ErrorCode::ModalityNotSupported,
                    format!(
                        "service does not support modalities {:?}; \
                         configure a matching vision encoder",
                        missing
                    ),
                ));
            }
        }
        let prompts: Vec<String> = questions
            .values()
            .map(|spec| build_prompt(state, spec))
            .collect();
        let mut features = self.encode_prompts(&prompts, !has_media)?;
        let (max_frames, weight) = media_settings_from_kwargs(media.media_kwargs.as_ref())?;
        if let Some(vector) = self.encode_media_vector(media, max_frames, weight)? {
            fuse_features(&mut features, &vector, weight);
        }
        let dim = features.first().map(|row| row.len()).unwrap_or(self.dim);
        let (heads, trained) = self.ensure_heads(dim, questions)?;
        self.check_trained(questions, trained)?;
        heads.evaluate(&features)
    }

    /// 批量决策：所有状态 × 问题一次编码（始终启用特征缓存），按状态切分结果。
    pub fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<Vec<IndexMap<String, DecisionResult>>, GscDecisionError> {
        if states.is_empty() || questions.is_empty() {
            return Ok(vec![IndexMap::new(); states.len()]);
        }
        let names: Vec<&String> = questions.keys().collect();
        let mut prompts: Vec<String> = Vec::with_capacity(states.len() * names.len());
        for state in states {
            for name in &names {
                prompts.push(build_prompt(state, &questions[*name]));
            }
        }
        let features = self.encode_prompts(&prompts, true)?;
        let dim = features.first().map(|row| row.len()).unwrap_or(self.dim);
        let (heads, trained) = self.ensure_heads(dim, questions)?;
        self.check_trained(questions, trained)?;
        let width = names.len();
        let mut output = Vec::with_capacity(states.len());
        for chunk in features.chunks(width) {
            output.push(heads.evaluate(chunk)?);
        }
        Ok(output)
    }

    /// 解释决策：选项概率、最近示例与校准信息（REQ-EXPLAIN-PAYLOAD-1）。
    pub fn explain(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        decisions: &IndexMap<String, DecisionResult>,
    ) -> Result<IndexMap<String, Value>, GscDecisionError> {
        self.explain_with_neighbors(state, questions, decisions, EXPLAIN_NEIGHBORS)
    }

    /// 同 [`Self::explain`]，可指定最近邻数量（上限 `EXPLAIN_MAX_NEIGHBORS`）。
    pub fn explain_with_neighbors(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        decisions: &IndexMap<String, DecisionResult>,
        neighbors: usize,
    ) -> Result<IndexMap<String, Value>, GscDecisionError> {
        if questions.is_empty() || decisions.is_empty() {
            return Ok(IndexMap::new());
        }
        let (routed, transfers) = self.route(questions)?;
        let prompts: Vec<String> = routed
            .values()
            .map(|spec| build_prompt(state, spec))
            .collect();
        let features = self.encode_prompts(&prompts, true)?;
        let dim = features.first().map(|row| row.len()).unwrap_or(self.dim);
        let key = Self::heads_key(dim, &routed);
        let (heads, _) = self.ensure_heads(dim, &routed)?;
        let temperatures = heads.temperatures();
        let signature = key.split_once(':').map(|(_, rest)| rest).unwrap_or("");
        let source = {
            let cache = self.heads_cache.lock();
            cache.peek(&key).and_then(|entry| entry.source.clone())
        };
        let metadata = source
            .as_deref()
            .map(|path| pack_metadata(path, signature))
            .filter(|payload| {
                payload
                    .as_object()
                    .map(|object| !object.is_empty())
                    .unwrap_or(false)
            });
        let limit = neighbors.min(EXPLAIN_MAX_NEIGHBORS);
        let mut neighbor_sources: HashMap<String, NeighborSource> = HashMap::new();
        if limit > 0 {
            if let Some(path) = source.as_deref() {
                for (name, spec) in &routed {
                    if let Some(loaded) = self.neighbor_examples(path, signature, name, spec)? {
                        neighbor_sources.insert(name.clone(), loaded);
                    }
                }
            }
        }
        let request = ExplainRequest {
            questions,
            decisions,
            routed: &routed,
            transfers: &transfers,
            features: &features,
            temperatures: &temperatures,
            metadata: metadata.as_ref(),
            threshold: self.decision_threshold,
            neighbors: limit,
            neighbor_sources: &neighbor_sources,
        };
        build_explain_payload(&request)
    }

    fn neighbor_examples(
        &self,
        source: &Path,
        signature: &str,
        name: &str,
        spec: &QuestionSpec,
    ) -> Result<Option<NeighborSource>, GscDecisionError> {
        let parent = source.parent().unwrap_or_else(|| Path::new("."));
        let metadata_path = parent.join("metadata.json");
        if metadata_path.is_file() {
            if let Ok(text) = fs::read_to_string(&metadata_path) {
                if let Ok(Value::Object(recorded)) = serde_json::from_str::<Value>(&text) {
                    if let Some(stored) =
                        recorded.get("questions_signature").and_then(Value::as_str)
                    {
                        if stored != signature {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        let dataset = parent.join("dataset.jsonl");
        if !dataset.is_file() {
            return Ok(None);
        }
        let Ok(text) = fs::read_to_string(&dataset) else {
            return Ok(None);
        };
        let mut rows: Vec<(String, Value)> = Vec::new();
        for line in text.lines() {
            if rows.len() >= EXPLAIN_MAX_SOURCE {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(payload) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            let Some(object) = payload.as_object() else {
                continue;
            };
            let Some(state) = object.get("state").and_then(Value::as_str) else {
                continue;
            };
            if state.trim().is_empty() {
                continue;
            }
            let Some(label) = object
                .get("labels")
                .and_then(Value::as_object)
                .and_then(|labels| labels.get(name))
            else {
                continue;
            };
            rows.push((state.to_string(), label.clone()));
        }
        if rows.is_empty() {
            return Ok(None);
        }
        let prompts: Vec<String> = rows
            .iter()
            .map(|(state, _)| build_prompt(state, spec))
            .collect();
        let features = self.encoder.encode(&prompts)?;
        let labels: Vec<Value> = rows.into_iter().map(|(_, label)| label).collect();
        Ok(Some(NeighborSource { features, labels }))
    }

    /// 来自已加载 pack 的问题目录（按 `(name, signature)` 排序）。
    #[must_use]
    pub fn catalog(&self) -> Vec<Value> {
        let cached: Vec<(String, Arc<DecisionHeads>, PathBuf)> = {
            let cache = self.heads_cache.lock();
            cache
                .iter()
                .filter_map(|(key, entry)| {
                    entry
                        .source
                        .as_ref()
                        .map(|source| (key.clone(), entry.heads.clone(), source.clone()))
                })
                .collect()
        };
        let mut entries: Vec<Value> = Vec::new();
        for (key, heads, source) in cached {
            let signature = key.split_once(':').map(|(_, rest)| rest).unwrap_or("");
            let metadata = pack_metadata(&source, signature);
            let pack = pack_name(&source, &metadata, signature);
            for (name, spec) in &heads.questions {
                let type_name = spec_to_dict(spec)
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                entries.push(json!({
                    "name": name,
                    "type": type_name,
                    "signature": signature,
                    "packs": [pack],
                    "examples": pack_examples(&metadata),
                    "ece": pack_ece(&metadata, name),
                    "gate": pack_gate(&metadata),
                }));
            }
        }
        entries.sort_by(|left, right| {
            let lname = left.get("name").and_then(Value::as_str).unwrap_or("");
            let rname = right.get("name").and_then(Value::as_str).unwrap_or("");
            let lsig = left.get("signature").and_then(Value::as_str).unwrap_or("");
            let rsig = right.get("signature").and_then(Value::as_str).unwrap_or("");
            (lname, lsig).cmp(&(rname, rsig))
        });
        entries
    }

    /// 预热 checkpoint：加载根 `*.pt` 与 `*/heads.pt` 到缓存，返回加载数量。
    pub fn warmup(&self) -> Result<usize, GscDecisionError> {
        self.warmup_done.store(true, Ordering::Release);
        let Some(dir) = self.checkpoint_dir.as_deref() else {
            return Ok(0);
        };
        let mut loaded = 0usize;
        for path in checkpoint_paths(dir) {
            if path.file_name().and_then(|name| name.to_str()) == Some("heads.pt") {
                if let Some(parent) = path.parent() {
                    let metadata_path = parent.join("metadata.json");
                    if metadata_path.is_file() {
                        if let Ok(text) = fs::read_to_string(&metadata_path) {
                            if let Ok(payload) = serde_json::from_str::<Value>(&text) {
                                if let Some(encoder) =
                                    payload.get("encoder").and_then(Value::as_str)
                                {
                                    if !encoder_matches(self.encoder_id.as_deref(), Some(encoder)) {
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let Ok(heads) = DecisionHeads::load_checkpoint(&path, None) else {
                continue;
            };
            if heads.dim != self.dim || heads.choice_head != self.choice_head {
                continue;
            }
            let key = Self::heads_key(heads.dim, &heads.questions);
            let mut cache = self.heads_cache.lock();
            if cache.peek(&key).is_some() {
                continue;
            }
            cache.put(
                key,
                Arc::new(HeadsEntry {
                    heads: Arc::new(heads),
                    trained: true,
                    source: Some(path),
                }),
            );
            self.trim_heads_cache(&mut cache);
            loaded += 1;
        }
        Ok(loaded)
    }

    /// 保存当前头到 checkpoint 文件（默认 `<checkpoint_dir>/<signature>.pt`）。
    pub fn save_heads(
        &self,
        dim: usize,
        questions: &IndexMap<String, QuestionSpec>,
        directory: Option<&Path>,
    ) -> Result<PathBuf, GscDecisionError> {
        let base = directory
            .map(Path::to_path_buf)
            .or_else(|| self.checkpoint_dir.clone())
            .unwrap_or_else(|| PathBuf::from("checkpoints"));
        fs::create_dir_all(&base).map_err(|error| {
            GscDecisionError::new(
                ErrorCode::Internal,
                format!("cannot create checkpoint directory: {error}"),
            )
        })?;
        let path = base.join(format!("{}.pt", questions_signature(questions)));
        let heads = self.get_heads(dim, questions)?;
        heads.save_checkpoint(&path)
    }
}

impl LocalEngine for DecisionService {
    fn modalities(&self) -> BTreeSet<String> {
        DecisionService::modalities(self)
    }

    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<IndexMap<String, DecisionResult>, GscDecisionError> {
        DecisionService::decide(self, state, questions, media)
    }

    fn trained(&self, questions: &IndexMap<String, QuestionSpec>) -> Option<bool> {
        Some(self.is_trained(questions))
    }

    fn known_specs(&self) -> IndexMap<String, QuestionSpec> {
        DecisionService::known_specs(self)
    }

    fn route(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<(IndexMap<String, QuestionSpec>, IndexMap<String, String>), GscDecisionError> {
        DecisionService::route(self, questions)
    }

    fn encode_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        self.encoder.encode(texts)
    }

    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<Vec<IndexMap<String, DecisionResult>>, GscDecisionError> {
        DecisionService::decide_many(self, states, questions)
    }

    fn choice_head(&self) -> Option<&str> {
        Some(self.choice_head.as_str())
    }

    fn readiness(&self) -> Value {
        DecisionService::readiness(self)
    }

    fn untrained_policy(&self) -> Option<&str> {
        Some(self.untrained_policy.as_str())
    }
}

/// `DecisionResponse`：类型化决策结果 + 服务器 usage + 拒答标记。
///
/// [`DecisionResponse::to_json`] 对齐 HTTP `/decisions` 响应形状：
/// `{decisions, usage, abstained?, abstentions?}`（`abstained`/`abstentions`
/// 仅在非空时出现）。
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionResponse {
    /// 问题名 → 类型化决策结果。
    pub decisions: IndexMap<String, DecisionResult>,
    /// 装饰后的 usage（`route`/`cost_units`/`cost_usd`/`latency_ms` 等）。
    pub usage: IndexMap<String, Value>,
    /// 被策略拒答的问题名（已排序）。
    pub abstained: Vec<String>,
    /// 问题名 → 拒答原因。
    pub abstentions: IndexMap<String, String>,
}

impl DecisionResponse {
    /// 转换为 JSON 载荷；`include_none` 为 false 时省略 usage 中的
    /// `null` 字段（对齐 `exclude_none=True`）。
    pub fn to_json(&self, include_none: bool) -> Value {
        let mut decisions = Map::new();
        for (name, result) in &self.decisions {
            if let Ok(value) = serde_json::to_value(result) {
                decisions.insert(name.clone(), value);
            }
        }
        let mut usage = Map::new();
        for (key, value) in &self.usage {
            if !include_none && value.is_null() {
                continue;
            }
            usage.insert(key.clone(), value.clone());
        }
        let mut payload = Map::new();
        payload.insert("decisions".to_string(), Value::Object(decisions));
        payload.insert("usage".to_string(), Value::Object(usage));
        if !self.abstained.is_empty() {
            payload.insert(
                "abstained".to_string(),
                Value::Array(self.abstained.iter().cloned().map(Value::String).collect()),
            );
        }
        if !self.abstentions.is_empty() {
            payload.insert(
                "abstentions".to_string(),
                Value::Object(
                    self.abstentions
                        .iter()
                        .map(|(name, reason)| (name.clone(), Value::String(reason.clone())))
                        .collect(),
                ),
            );
        }
        Value::Object(payload)
    }
}

/// 一条带标注的反馈示例的输入单元。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedbackExample {
    /// 问题名。
    pub question: String,
    /// 服务曾给出的决策。
    pub decision: DecisionResult,
    /// 该决策是否正确。
    pub correct: bool,
}

/// 同步可内嵌决策引擎（REQ-LIB-EMBED-1）。
///
/// 组合 `DecisionService`、后端（local/http/cascade）、统计、审计日志与反馈
/// 存储；不启动全局运行时/线程，可同进程多实例。返回类型化结构，不做 JSON
/// 强制序列化；调用方可用 [`DecisionResponse::to_json`] 桥接。
pub struct DecisionEngine {
    config: DecisionConfig,
    encoder_backend_name: String,
    service: Arc<DecisionService>,
    backend: Arc<dyn Backend>,
    stats: Stats,
    audit: Option<DecisionAuditLog>,
    feedback_store: Option<Arc<dyn FeedbackStore>>,
    price_table: Option<PriceTable>,
    backend_kind: UsageBackendKind,
    billable_model: Option<String>,
    escalation_cost: f64,
    price_per_call_usd: Option<f64>,
    shutdown: AtomicBool,
}

impl DecisionEngine {
    /// 按配置构建引擎：编码器 → 服务 → 后端 → 统计/审计/反馈存储。
    ///
    /// 配置非法、未知后端或缺少必需 URL/价格/证书都是启动错误（fail-closed）。
    pub fn new(config: DecisionConfig) -> Result<Self, GscDecisionError> {
        config.validate()?;
        let encoder = build_encoder(&config)?;
        let vision_encoder = build_vision_encoder(&config)?;
        let service = Arc::new(DecisionService::from_config(
            &config,
            encoder,
            vision_encoder,
        )?);
        let price_table = load_price_table(config.price_table.as_deref())?;
        let kind = config.backend.trim().to_ascii_lowercase();
        #[cfg_attr(not(feature = "http-client"), allow(unused_mut))]
        let mut backend_kind = UsageBackendKind::Local;
        #[cfg_attr(not(feature = "http-client"), allow(unused_mut))]
        let mut billable_model: Option<String> = None;
        #[cfg_attr(not(feature = "http-client"), allow(unused_mut))]
        let mut escalation_cost = config.cascade_escalation_cost.unwrap_or(0.0);
        #[cfg_attr(not(feature = "http-client"), allow(unused_mut))]
        let mut price_per_call_usd: Option<f64> = None;
        let backend: Arc<dyn Backend> = match kind.as_str() {
            "local" => {
                let local: Arc<dyn LocalEngine> = service.clone();
                Arc::new(LocalHeadsBackend::new(local))
            }
            #[cfg(feature = "http-client")]
            "http" => {
                let url = config.backend_url.clone().ok_or_else(|| {
                    GscDecisionError::new(
                        ErrorCode::RequestInvalid,
                        "DECISION_BACKEND=http requires DECISION_BACKEND_URL",
                    )
                })?;
                let model = config.backend_model.clone();
                require_price(&price_table, &model)?;
                let modalities = parse_modalities(&config.backend_modalities)?;
                backend_kind = UsageBackendKind::Http;
                billable_model = Some(model.clone());
                Arc::new(HttpSystemOneBackend::new(
                    &url,
                    &model,
                    &modalities,
                    config.backend_timeout,
                    config.backend_retries,
                )?)
            }
            #[cfg(not(feature = "http-client"))]
            "http" => {
                return Err(GscDecisionError::new(
                    ErrorCode::BackendUnavailable,
                    "DECISION_BACKEND=http requires crate feature `http-client` (disabled by default to keep hyper/tokio out of default builds); enable `features = [\"http-client\"]` or use DECISION_BACKEND=local",
                ));
            }
            #[cfg(feature = "http-client")]
            "cascade" => {
                let url = config.cascade_fallback_url.clone().ok_or_else(|| {
                    GscDecisionError::new(
                        ErrorCode::RequestInvalid,
                        "DECISION_BACKEND=cascade requires DECISION_CASCADE_FALLBACK_URL",
                    )
                })?;
                let local: Arc<dyn LocalEngine> = service.clone();
                let primary: Arc<dyn Backend> = Arc::new(LocalHeadsBackend::new(local));
                let fallback_model = config.cascade_fallback_model.clone();
                let fallback_price = require_price(&price_table, &fallback_model)?;
                let modalities = parse_modalities(&config.cascade_fallback_modalities)?;
                let fallback: Arc<dyn Backend> = Arc::new(HttpSystemOneBackend::new(
                    &url,
                    &fallback_model,
                    &modalities,
                    config.backend_timeout,
                    config.backend_retries,
                )?);
                backend_kind = UsageBackendKind::Cascade;
                if fallback_price.is_some() {
                    billable_model = Some(fallback_model.clone());
                }
                escalation_cost = config
                    .cascade_escalation_cost
                    .unwrap_or_else(|| fallback_price.unwrap_or(0.05));
                let policy = config.cascade_policy.trim().to_ascii_lowercase();
                match policy.as_str() {
                    "" | "threshold" | "confidence" => {
                        if fallback_price.is_some() && config.cascade_escalation_cost.is_none() {
                            price_per_call_usd = fallback_price;
                        }
                        Arc::new(CascadeBackend::new(
                            primary,
                            fallback,
                            config.cascade_threshold,
                        )?)
                    }
                    "benefit" | "benefit-aware" => {
                        let raw_accuracy = config
                            .cascade_remote_accuracy
                            .clone()
                            .filter(|value| !value.trim().is_empty())
                            .ok_or_else(|| {
                                GscDecisionError::new(
                                    ErrorCode::RequestInvalid,
                                    "DECISION_CASCADE_POLICY=benefit requires \
                                     DECISION_CASCADE_REMOTE_ACCURACY",
                                )
                            })?;
                        let bound_name = config
                            .cascade_remote_accuracy_bound
                            .trim()
                            .to_ascii_lowercase();
                        let (conservative, bound) = match bound_name.as_str() {
                            "point" => (false, Bound::Point),
                            "lower" => (true, Bound::Lower),
                            other => {
                                return Err(GscDecisionError::new(
                                    ErrorCode::RequestInvalid,
                                    format!(
                                        "DECISION_CASCADE_REMOTE_ACCURACY_BOUND must be \
                                         'point' or 'lower'; got {other:?}"
                                    ),
                                ))
                            }
                        };
                        let remote_accuracy =
                            load_remote_accuracy_with(&raw_accuracy, conservative)?;
                        let params = BenefitParams {
                            escalation_cost,
                            error_cost: config.cascade_error_cost,
                            feedback_shrinkage: config.cascade_feedback_shrinkage,
                            ledger_size: DEFAULT_LEDGER_SIZE,
                            explore: config.cascade_explore,
                        };
                        params.validate(&remote_accuracy)?;
                        if fallback_price.is_some() && config.cascade_escalation_cost.is_none() {
                            price_per_call_usd = fallback_price;
                        }
                        let benefit_config = BenefitConfig {
                            remote_accuracy,
                            escalation_cost,
                            error_cost: config.cascade_error_cost,
                            shrinkage: config.cascade_feedback_shrinkage,
                            explore: config.cascade_explore,
                            explore_seed: config.cascade_explore_seed,
                            ledger_size: DEFAULT_LEDGER_SIZE,
                            feedback_path: config.feedback_path.clone().map(PathBuf::from),
                            gate: None,
                            fallback_threshold: config.cascade_threshold,
                            bound,
                        };
                        Arc::new(BenefitAwareCascadeBackend::new(
                            primary,
                            fallback,
                            benefit_config,
                        )?)
                    }
                    "conformal" => {
                        let certificate_path = config
                            .conformal_path
                            .clone()
                            .filter(|value| !value.trim().is_empty())
                            .unwrap_or_else(|| format!("{}/conformal.json", config.checkpoint_dir));
                        let text = fs::read_to_string(&certificate_path).map_err(|_| {
                            GscDecisionError::new(
                                ErrorCode::RequestInvalid,
                                format!(
                                    "DECISION_CASCADE_POLICY=conformal requires a certificate \
                                     at {certificate_path} (set DECISION_CONFORMAL_PATH)"
                                ),
                            )
                        })?;
                        let certificate: Value = serde_json::from_str(&text).map_err(|error| {
                            GscDecisionError::new(
                                ErrorCode::RequestInvalid,
                                format!("cannot parse conformal certificate: {error}"),
                            )
                        })?;
                        validate_certificate(&certificate).map_err(|error| {
                            GscDecisionError::new(
                                ErrorCode::RequestInvalid,
                                format!("invalid conformal certificate: {error}"),
                            )
                        })?;
                        let risk_model = Arc::new(load_risk_model(&config, "conformal")?);
                        Arc::new(ConformalCascadeBackend::new(
                            primary,
                            fallback,
                            risk_model,
                            &certificate,
                            config.cascade_threshold,
                        )?)
                    }
                    other => match config.cascade_risk_budget {
                        Some(risk_budget) => {
                            let risk_model = load_risk_model(&config, "risk budget")?;
                            let (gate_accepted, _worse) =
                                gate_verdict(risk_model.gate.as_ref(), config.risk_gate_delta);
                            if !gate_accepted {
                                // hard gate 拒绝 risk 模型时不启用 risk 级联（回退阈值级联）。
                                let threshold = config.cascade_threshold;
                                return Self::finish(
                                    config,
                                    service,
                                    Arc::new(CascadeBackend::new(primary, fallback, threshold)?),
                                    price_table,
                                    UsageBackendKind::Cascade,
                                    billable_model,
                                    escalation_cost,
                                    price_per_call_usd,
                                );
                            }
                            let risk_cfg = RiskAwareConfig {
                                gate: risk_model.gate.clone(),
                                fallback_threshold: config.cascade_threshold,
                                gate_delta: config.risk_gate_delta,
                                few_shot_n: if config.risk_few_shot_n >= 2 {
                                    Some(config.risk_few_shot_n)
                                } else {
                                    None
                                },
                                reference: None,
                                feedback_path: config.feedback_path.clone().map(PathBuf::from),
                                max_examples_per_question: 1000,
                                max_questions: 256,
                            };
                            Arc::new(RiskAwareCascadeBackend::new(
                                primary,
                                fallback,
                                Arc::new(risk_model),
                                risk_budget,
                                risk_cfg,
                            )?)
                        }
                        None => {
                            return Err(GscDecisionError::new(
                                ErrorCode::RequestInvalid,
                                format!(
                                    "DECISION_CASCADE_POLICY must be one of '', 'threshold', \
                                     'confidence', 'benefit', 'benefit-aware', 'conformal'; \
                                     got {other:?}"
                                ),
                            ))
                        }
                    },
                }
            }
            #[cfg(not(feature = "http-client"))]
            "cascade" => {
                return Err(GscDecisionError::new(
                    ErrorCode::BackendUnavailable,
                    "DECISION_BACKEND=cascade requires crate feature `http-client` for its HTTP fallback; enable `features = [\"http-client\"]` or use DECISION_BACKEND=local",
                ));
            }
            other => {
                return Err(GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    format!(
                    "DECISION_BACKEND must be one of ['local', 'http', 'cascade'], got {other:?}"
                ),
                ))
            }
        };
        Self::finish(
            config,
            service,
            backend,
            price_table,
            backend_kind,
            billable_model,
            escalation_cost,
            price_per_call_usd,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        config: DecisionConfig,
        service: Arc<DecisionService>,
        backend: Arc<dyn Backend>,
        price_table: Option<PriceTable>,
        backend_kind: UsageBackendKind,
        billable_model: Option<String>,
        escalation_cost: f64,
        price_per_call_usd: Option<f64>,
    ) -> Result<Self, GscDecisionError> {
        let audit = match config.decision_log.clone() {
            Some(path) if !path.trim().is_empty() => Some(DecisionAuditLog::new(
                PathBuf::from(&path),
                config.decision_log_state,
                config.decision_log_key_file.as_deref().map(Path::new),
                config.decision_log_ttl_hours as i64,
                config.decision_log_max_events as usize,
                config.decision_log_max_bytes,
            )?),
            _ => None,
        };
        let feedback_store: Option<Arc<dyn FeedbackStore>> = match config.feedback_path.clone() {
            Some(path) if !path.trim().is_empty() => Some(Arc::from(create_feedback_store(
                &config.feedback_backend,
                Path::new(&path),
            )?)),
            _ => None,
        };
        let encoder_backend_name = crate::encoder::registry::resolve_backend_name(&config)?;
        let engine = Self {
            config,
            encoder_backend_name,
            service,
            backend,
            stats: Stats::new(),
            audit,
            feedback_store,
            price_table,
            backend_kind,
            billable_model,
            escalation_cost,
            price_per_call_usd,
            shutdown: AtomicBool::new(false),
        };
        if engine.config.warmup {
            let _ = engine.service.warmup();
        }
        Ok(engine)
    }

    fn ensure_running(&self) -> Result<(), GscDecisionError> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(GscDecisionError::new(
                ErrorCode::EngineShutdown,
                "decision engine is shut down",
            ));
        }
        Ok(())
    }

    fn check_cost_budget(&self, policy: Option<&Policy>) -> Result<(), GscDecisionError> {
        let priced = self
            .billable_model
            .as_deref()
            .and_then(|model| self.price_table.as_ref()?.price(model))
            .is_some();
        validate_cost_budget(policy, self.billable_model.as_deref(), priced)
    }

    fn check_modalities(&self, media: &MediaInput) -> Result<(), GscDecisionError> {
        let requested = media.requested_modalities();
        let supported = self.backend.capabilities().modalities;
        let missing: Vec<String> = requested
            .iter()
            .filter(|modality| !supported.contains(*modality))
            .cloned()
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(GscDecisionError::new(
            ErrorCode::ModalityNotSupported,
            format!(
                "backend {:?} does not support {:?}",
                self.backend.name(),
                missing
            ),
        )
        .with_extra("supported", json!(supported))
        .with_extra("requested", json!(requested)))
    }

    /// 当前配置（只读快照）。
    #[must_use]
    pub fn config(&self) -> &DecisionConfig {
        &self.config
    }

    /// 底层 `DecisionService`（本地头服务）。
    #[must_use]
    pub fn service(&self) -> Arc<DecisionService> {
        self.service.clone()
    }

    /// 底层后端名称。
    #[must_use]
    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    /// 单状态决策（`state` + `questions` + 媒体 + 可选策略）。
    ///
    /// 流程对齐 `main.py::create_decisions`：策略校验 → 成本预算校验 → 模态检查 →
    /// 后端决策 → usage 装饰 → 策略拒答 → 预算拒答 → 统计/审计。
    pub fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
        policy: Option<&Policy>,
    ) -> Result<DecisionResponse, GscDecisionError> {
        self.ensure_running()?;
        if let Some(policy) = policy {
            validate_policy(policy, &self.config.limits)?;
        }
        self.check_cost_budget(policy)?;
        self.check_modalities(media)?;
        let started = Instant::now();
        let result = self.backend.decide(state, questions, media)?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let response =
            self.decorate_result(result, policy, elapsed_ms, true, Some(state), questions)?;
        Ok(response)
    }

    /// 批量决策：每个状态返回一个 `DecisionResponse`（无媒体参数）。
    pub fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        policy: Option<&Policy>,
    ) -> Result<Vec<DecisionResponse>, GscDecisionError> {
        self.ensure_running()?;
        if let Some(policy) = policy {
            validate_policy(policy, &self.config.limits)?;
        }
        self.check_cost_budget(policy)?;
        let started = Instant::now();
        let results = self
            .backend
            .decide_many(states, questions, &MediaInput::default())?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut responses = Vec::with_capacity(results.len());
        for (index, result) in results.into_iter().enumerate() {
            let state = states.get(index).map(String::as_str);
            responses
                .push(self.decorate_result(result, policy, elapsed_ms, false, state, questions)?);
        }
        Ok(responses)
    }

    fn decorate_result(
        &self,
        result: crate::backend::BackendResult,
        policy: Option<&Policy>,
        elapsed_ms: f64,
        record_audit: bool,
        state: Option<&str>,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<DecisionResponse, GscDecisionError> {
        let raw_usage: Map<String, Value> = result
            .usage
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let decoration = UsageDecoration {
            backend_kind: self.backend_kind,
            decisions: result.decisions.len(),
            elapsed_ms,
            provider_calls: None,
            price_per_call_usd: self.price_per_call_usd,
            escalation_cost: self.escalation_cost,
            price_table: self.price_table.as_ref(),
            billable_model: self.billable_model.as_deref(),
        };
        let decorated = decorate_usage(Some(&raw_usage), &decoration)?;
        let mut usage: IndexMap<String, Value> = decorated.into_iter().collect();
        let outcome = self.apply_request_policy(policy, &result.decisions, &usage)?;
        if !outcome.abstained.is_empty() {
            usage.insert("abstained".to_string(), json!(outcome.abstained));
            usage.insert(
                "abstentions".to_string(),
                Value::Object(
                    outcome
                        .abstentions
                        .iter()
                        .map(|(name, reason)| (name.clone(), Value::String(reason.clone())))
                        .collect(),
                ),
            );
        }
        self.stats
            .observe(&result.decisions, Some(&usage), Some(&outcome.abstentions));
        let response = DecisionResponse {
            decisions: result.decisions,
            usage,
            abstained: outcome.abstained,
            abstentions: outcome.abstentions,
        };
        if record_audit {
            if let Some(state) = state {
                self.record_audit(state, questions, &response, policy);
            }
        }
        Ok(response)
    }

    fn apply_request_policy(
        &self,
        policy: Option<&Policy>,
        decisions: &IndexMap<String, DecisionResult>,
        usage: &IndexMap<String, Value>,
    ) -> Result<PolicyOutcome, GscDecisionError> {
        let risk_model = self.backend.risk_model();
        let backend_policy = self.backend.policy().map(str::to_string);
        let conformal_info = self.backend.conformal_info();
        let risk_budget = self.backend.risk_budget();
        let ctx = PolicyContext {
            risk_model: risk_model.as_deref(),
            risk_budget,
            backend_policy: backend_policy.as_deref(),
            conformal_info: conformal_info.as_ref(),
            abstain_confidence: self.config.abstain_confidence,
        };
        apply_policy(policy, decisions, usage, &ctx)
    }

    fn record_audit(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        response: &DecisionResponse,
        policy: Option<&Policy>,
    ) {
        let Some(log) = self.audit.as_ref() else {
            return;
        };
        let question_types: IndexMap<String, String> = questions
            .iter()
            .map(|(name, spec)| {
                let kind = spec_to_dict(spec)
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                (name.clone(), kind)
            })
            .collect();
        let usage: Map<String, Value> = response
            .usage
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let trained = response.usage.get("trained").and_then(Value::as_bool);
        let decision_id = format!("dec_{}", uuid::Uuid::new_v4().simple());
        let mut record = AuditRecord::new(
            decision_id,
            question_types,
            response.decisions.clone(),
            usage,
            trained,
            self.backend.name(),
        );
        if self.config.decision_log_state {
            record = record.with_state(state);
        }
        if let Some(policy) = policy {
            record = record.with_policy(policy.to_dict());
        }
        // 审计日志写入失败不影响决策响应（对齐参考实现 `_record_decision`）。
        let _ = log.try_record(&record);
    }

    /// 反馈/校准示例：风险/benefit 后端受支持时进入 few-shot 或 q 账本。
    ///
    /// 示例按问题分组调用 `add_examples`，并写入反馈统计；不支持反馈的后端返回
    /// `FEEDBACK_UNSUPPORTED`。
    pub fn feedback(&self, examples: &[FeedbackExample]) -> Result<Value, GscDecisionError> {
        self.ensure_running()?;
        if examples.is_empty() {
            return Ok(json!({"accepted": 0, "questions": []}));
        }
        if !self.backend.capabilities().accepts_feedback {
            return Err(GscDecisionError::new(
                ErrorCode::FeedbackUnsupported,
                format!("backend {:?} does not accept feedback", self.backend.name()),
            ));
        }
        let mut by_question: IndexMap<String, (Vec<DecisionResult>, Vec<bool>)> = IndexMap::new();
        for example in examples {
            let bucket = by_question
                .entry(example.question.clone())
                .or_insert_with(|| (Vec::new(), Vec::new()));
            bucket.0.push(example.decision.clone());
            bucket.1.push(example.correct);
        }
        let mut accepted = 0usize;
        let mut question_names: Vec<String> = Vec::new();
        for (question, (decisions, correct)) in by_question {
            self.backend.add_examples(&question, &decisions, &correct)?;
            accepted += decisions.len();
            question_names.push(question);
        }
        self.stats
            .observe_feedback_counts(question_names.len(), accepted as i64);
        Ok(json!({"accepted": accepted, "questions": question_names}))
    }

    /// 校准/诊断载荷：风险模型、conformal 证书、benefit 账本与示例计数。
    #[must_use]
    pub fn calibrate(&self) -> Value {
        json!({
            "risk": self.backend.risk_model().map(|model| model.to_dict()),
            "risk_budget": self.backend.risk_budget(),
            "conformal": self.backend.conformal_info(),
            "benefit": self.backend.benefit_info(),
            "examples": self.backend.example_counts(),
            "few_shot_questions": self.backend.few_shot_questions(),
        })
    }

    /// 引擎/服务/后端信息快照（信息快照 载荷）。
    #[must_use]
    pub fn info(&self) -> Value {
        json!({
            "service": self.service.info(),
            "config": {
                "encoder_backend": self.encoder_backend_name.as_str(),
                "device": self.config.device.as_spec_string(),
                "dtype": self.config.dtype.as_str(),
            },
            "backend": self.backend.name(),
            "backend_kind": match self.backend_kind {
                UsageBackendKind::Local => "local",
                UsageBackendKind::Http => "http",
                UsageBackendKind::Cascade => "cascade",
            },
            "price_table": self.price_table.as_ref().map(|table| table.as_dict()),
            "calibration": self.calibrate(),
        })
    }

    /// 就绪状态：服务就绪且后端就绪且未关闭才算整体就绪。
    #[must_use]
    pub fn readiness(&self) -> Value {
        let service = self.service.readiness();
        let backend = self.backend.readiness();
        let service_ready = service
            .get("ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let backend_ready = backend
            .get("ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        json!({
            "ready": service_ready && backend_ready && !self.shutdown.load(Ordering::Acquire),
            "service": service,
            "backend": backend,
        })
    }

    /// 目录条目（来自 pack 的已加载头）。
    #[must_use]
    pub fn catalog(&self) -> Vec<Value> {
        self.service.catalog()
    }

    /// 预热 checkpoint，返回加载数量。
    pub fn warmup(&self) -> Result<usize, GscDecisionError> {
        self.service.warmup()
    }

    /// 统计快照（cache/packs/calibration 由调用方补充）。
    #[must_use]
    pub fn stats_snapshot(&self) -> Value {
        self.stats.snapshot(None, None, None)
    }

    /// 反馈存储统计（未配置反馈存储或读取失败时为 `None`）。
    #[must_use]
    pub fn feedback_stats(&self) -> Option<Value> {
        let store = self.feedback_store.as_ref()?;
        store.stats().ok()
    }

    /// 关闭引擎：后续决策返回 `ENGINE_SHUTDOWN`，并关闭后端。
    pub fn shutdown(&self) {
        if !self.shutdown.swap(true, Ordering::AcqRel) {
            self.backend.close();
        }
    }
}

/// 异步包装：直接调用同步 `DecisionEngine`，不启动运行时也不 spawn
/// `spawn_blocking`（核心库不依赖 tokio）。
///
/// 调用方在自己的 runtime 内 `await` 时计算仍在当前线程完成；若需把重型编码
/// 移出事件循环，由调用方自行用其运行时机制包裹。
#[derive(Clone)]
pub struct AsyncDecisionEngine {
    engine: Arc<DecisionEngine>,
}

impl AsyncDecisionEngine {
    /// 包装同步引擎。
    pub fn new(engine: Arc<DecisionEngine>) -> Self {
        Self { engine }
    }

    /// 底层同步引擎。
    #[must_use]
    pub fn inner(&self) -> Arc<DecisionEngine> {
        self.engine.clone()
    }

    /// 异步单状态决策（直接转同步实现）。
    pub async fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
        policy: Option<&Policy>,
    ) -> Result<DecisionResponse, GscDecisionError> {
        self.engine.decide(state, questions, media, policy)
    }

    /// 异步批量决策（直接转同步实现）。
    pub async fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        policy: Option<&Policy>,
    ) -> Result<Vec<DecisionResponse>, GscDecisionError> {
        self.engine.decide_many(states, questions, policy)
    }

    /// 异步反馈（直接转同步实现）。
    pub async fn feedback(&self, examples: &[FeedbackExample]) -> Result<Value, GscDecisionError> {
        self.engine.feedback(examples)
    }

    /// 异步就绪快照。
    pub async fn readiness(&self) -> Value {
        self.engine.readiness()
    }

    /// 异步信息快照。
    pub async fn info(&self) -> Value {
        self.engine.info()
    }

    /// 异步关闭。
    pub async fn shutdown(&self) {
        self.engine.shutdown()
    }
}

fn encoder_matches(current: Option<&str>, pack: Option<&str>) -> bool {
    match (current, pack) {
        (Some(current), Some(other)) if !current.is_empty() && !other.is_empty() => {
            normalize_encoder_id(current) == normalize_encoder_id(other)
        }
        _ => true,
    }
}

fn normalize_encoder_id(value: &str) -> String {
    value
        .trim()
        .trim_end_matches('/')
        .to_ascii_lowercase()
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string()
}

/// 构建状态编码器：委托 [`crate::encoder::build_state_encoder`] 动态分派，
/// 非 Hash 编码器按需包装跨请求批合并器（Hash 保持同步零线程开销）。
fn build_encoder(config: &DecisionConfig) -> Result<Arc<dyn StateEncoder>, GscDecisionError> {
    let encoder = crate::encoder::build_state_encoder(config)?;
    if encoder.name() == "HashStateEncoder" {
        return Ok(encoder);
    }
    Ok(crate::encoder::CoalescingEncoder::from_env(
        encoder,
        config.encode_batch,
    )?)
}

/// 构建视觉编码器：仅 `DECISION_VISION_MODEL_ID` 显式配置时启用（对齐参考
/// `create_vision_encoder`），未编译 `vision` feature 时 fail-closed。
fn build_vision_encoder(
    config: &DecisionConfig,
) -> Result<Option<Arc<dyn VisionEncoder>>, GscDecisionError> {
    let Some(model_id) = config.vision_model_id.as_deref() else {
        return Ok(None);
    };
    let root_ok = config
        .media_root
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    if !root_ok {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_MEDIA_ROOT is required when DECISION_VISION_MODEL_ID is set",
        ));
    }
    #[cfg(feature = "vision")]
    {
        let encoder = crate::encoder::vision::ClipVisionEncoder::new(
            model_id,
            config.vision_dim,
            config.media_max_bytes,
            config.media_max_pixels as u64,
        )?;
        Ok(Some(Arc::new(encoder) as Arc<dyn VisionEncoder>))
    }
    #[cfg(not(feature = "vision"))]
    {
        let _ = model_id;
        Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "DECISION_VISION_MODEL_ID requires crate feature `vision` to be enabled",
        ))
    }
}

#[cfg(feature = "http-client")]
fn require_price(
    price_table: &Option<PriceTable>,
    model: &str,
) -> Result<Option<f64>, GscDecisionError> {
    let Some(table) = price_table.as_ref() else {
        return Ok(None);
    };
    match table.price(model) {
        Some(price) => Ok(Some(price)),
        None => Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!(
                "DECISION_PRICE_TABLE has no per-call price for model {model:?} \
                 (add it to 'models' or set 'default_per_call_usd')"
            ),
        )),
    }
}

#[cfg(feature = "http-client")]
fn load_risk_model(
    config: &DecisionConfig,
    reason: &str,
) -> Result<ErrorRiskModel, GscDecisionError> {
    let path = config
        .risk_model_path
        .clone()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| format!("{}/risk.json", config.checkpoint_dir));
    let text = fs::read_to_string(&path).map_err(|_| {
        GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!(
                "{reason} requires a fitted risk model at {path} \
                 (set DECISION_RISK_MODEL_PATH)"
            ),
        )
    })?;
    let payload: Value = serde_json::from_str(&text).map_err(|error| {
        GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!("cannot parse risk model: {error}"),
        )
    })?;
    ErrorRiskModel::from_dict(&payload)
}

/// 把视频字节暂存到临时目录供 ffprobe/ffmpeg 读取，调用方负责删除。
fn write_temp_media(bytes: &[u8]) -> Result<PathBuf, GscDecisionError> {
    let name = format!("gsc-decision-media-{}.bin", uuid::Uuid::new_v4().simple());
    let path = std::env::temp_dir().join(name);
    fs::write(&path, bytes).map_err(|error| {
        GscDecisionError::new(
            ErrorCode::MediaInvalid,
            format!("cannot stage media for video analysis: {error}"),
        )
    })?;
    Ok(path)
}

fn pack_metadata(source: &Path, signature: &str) -> Value {
    let metadata_path = source
        .parent()
        .map(|parent| parent.join("metadata.json"))
        .unwrap_or_else(|| PathBuf::from("metadata.json"));
    let Ok(text) = fs::read_to_string(&metadata_path) else {
        return json!({});
    };
    let Ok(payload) = serde_json::from_str::<Value>(&text) else {
        return json!({});
    };
    if let Some(stored) = payload.get("questions_signature").and_then(Value::as_str) {
        if stored != signature {
            return json!({});
        }
    }
    payload
}

fn pack_name(source: &Path, metadata: &Value, _signature: &str) -> String {
    if source.file_name().and_then(|name| name.to_str()) == Some("heads.pt") {
        return source
            .parent()
            .and_then(|parent| parent.file_name())
            .and_then(|name| name.to_str())
            .unwrap_or("unknown")
            .to_string();
    }
    if !metadata
        .as_object()
        .map(|object| object.is_empty())
        .unwrap_or(true)
    {
        if let Some(name) = source.parent().and_then(|parent| parent.file_name()) {
            if let Some(name) = name.to_str() {
                return name.to_string();
            }
        }
    }
    source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("unknown")
        .to_string()
}

/// 校验问题规格并限制问题数量/状态长度（供调用方复用的轻量入口）。
pub fn validate_request_limits(
    state: &str,
    questions: &IndexMap<String, QuestionSpec>,
    limits: &DecisionLimits,
) -> Result<(), GscDecisionError> {
    if state.chars().count() > limits.max_state_chars {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!("state exceeds max length {}", limits.max_state_chars),
        ));
    }
    if questions.len() > limits.max_questions {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!(
                "too many questions: {} > {}",
                questions.len(),
                limits.max_questions
            ),
        ));
    }
    for spec in questions.values() {
        validate_question_spec(spec)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    use crate::backend::MediaItem;
    use crate::media::HashVisionEncoder;
    use crate::schema::NoulResult;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!(
                "gsc-decision-service-{tag}-{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4().simple()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct CountingEncoder {
        inner: HashStateEncoder,
        calls: AtomicUsize,
        rows: AtomicUsize,
    }

    impl CountingEncoder {
        fn new(dim: usize) -> Self {
            Self {
                inner: HashStateEncoder::new(dim),
                calls: AtomicUsize::new(0),
                rows: AtomicUsize::new(0),
            }
        }
    }

    impl StateEncoder for CountingEncoder {
        fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.rows.fetch_add(states.len(), Ordering::SeqCst);
            self.inner.encode(states)
        }

        fn feature_dim(&self) -> usize {
            self.inner.feature_dim()
        }

        fn name(&self) -> &str {
            "CountingEncoder"
        }
    }

    fn noul_questions(name: &str, instructions: &str) -> IndexMap<String, QuestionSpec> {
        let mut map = IndexMap::new();
        map.insert(
            name.to_string(),
            QuestionSpec::Noul {
                instructions: instructions.to_string(),
                criteria: Some(["good".to_string(), "bad".to_string()]),
            },
        );
        map
    }

    fn base_config(dir: &Path) -> DecisionConfig {
        let mut config = DecisionConfig::default();
        config.checkpoint_dir = dir.to_string_lossy().into_owned();
        config.encoder_backend = crate::config::EncoderBackendChoice::Hash;
        config.feature_dim = HashStateEncoder::DEFAULT_DIM;
        config.warmup = false;
        config.device_cache = None;
        config
    }

    #[test]
    fn service_cache_dedupes_prompts_and_reuses_feature_cache() {
        let encoder = Arc::new(CountingEncoder::new(64));
        let params = ServiceParams {
            encoder: Some(encoder.clone()),
            dim: 64,
            cache_size: 8,
            ..ServiceParams::default()
        };
        let service = DecisionService::new(params).expect("service");
        let questions = noul_questions("q", "is it good?");
        let state = "hello world";
        let first = service
            .decide(state, &questions, &MediaInput::default())
            .expect("first decide");
        assert_eq!(first.len(), 1);
        assert_eq!(encoder.calls.load(Ordering::SeqCst), 1);
        assert_eq!(encoder.rows.load(Ordering::SeqCst), 1);
        // 第二次相同 state/问题：命中特征缓存，不再调用编码器。
        let second = service
            .decide(state, &questions, &MediaInput::default())
            .expect("cached decide");
        assert_eq!(encoder.calls.load(Ordering::SeqCst), 1);
        assert_eq!(first, second);
        // decide_many 的重复 prompt 只编码一次。
        let states = vec!["dup".to_string(), "dup".to_string()];
        let _ = service.decide_many(&states, &questions).expect("batch");
        assert_eq!(encoder.calls.load(Ordering::SeqCst), 2);
        assert_eq!(encoder.rows.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn service_feature_cache_disabled_when_size_zero() {
        let encoder = Arc::new(CountingEncoder::new(64));
        let params = ServiceParams {
            encoder: Some(encoder.clone()),
            dim: 64,
            cache_size: 0,
            ..ServiceParams::default()
        };
        let service = DecisionService::new(params).expect("service");
        let questions = noul_questions("q", "is it good?");
        for _ in 0..2 {
            service
                .decide("same state", &questions, &MediaInput::default())
                .expect("decide");
        }
        assert_eq!(encoder.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn service_heads_cache_evicts_lru_entry() {
        let params = ServiceParams {
            dim: 64,
            heads_cache_size: 1,
            ..ServiceParams::default()
        };
        let service = DecisionService::new(params).expect("service");
        let first_q = noul_questions("a", "is a good?");
        let second_q = noul_questions("b", "is b good?");
        let _ = service.get_heads(64, &first_q).expect("first heads");
        assert_eq!(service.info()["heads_cache"]["size"], json!(1));
        let _ = service.get_heads(64, &second_q).expect("second heads");
        let info = service.info();
        assert_eq!(info["heads_cache"]["size"], json!(1));
        let heads = info["heads"].as_array().expect("heads array");
        assert_eq!(heads.len(), 1);
        assert_eq!(heads[0]["signature"], json!(questions_signature(&second_q)));
        // LRU 淘汰后旧问题不再在已知问题集合中。
        assert!(!service.known_questions().contains("a"));
        assert!(service.known_questions().contains("b"));
    }

    #[test]
    fn service_untrained_policy_refuse_errors_with_signature() {
        let params = ServiceParams {
            dim: 64,
            untrained_policy: UntrainedPolicy::Refuse,
            ..ServiceParams::default()
        };
        let service = DecisionService::new(params).expect("service");
        let questions = noul_questions("q", "is it good?");
        let err = service
            .decide("hello", &questions, &MediaInput::default())
            .expect_err("refuse policy");
        assert_eq!(err.code, ErrorCode::UntrainedHeads);
        assert!(err.message.contains(&questions_signature(&questions)));
    }

    #[test]
    fn service_modalities_reflect_vision_encoder() {
        let plain = DecisionService::new(ServiceParams::default()).expect("plain");
        assert_eq!(plain.modalities(), BTreeSet::from(["text".to_string()]));
        let params = ServiceParams {
            vision_encoder: Some(Arc::new(
                HashVisionEncoder::new(64).expect("vision encoder"),
            )),
            ..ServiceParams::default()
        };
        let vision = DecisionService::new(params).expect("vision");
        assert_eq!(
            vision.modalities(),
            BTreeSet::from(["text".to_string(), "image".to_string(), "video".to_string()])
        );
    }

    #[test]
    fn service_media_requires_vision_encoder() {
        let service = DecisionService::new(ServiceParams::default()).expect("service");
        let questions = noul_questions("q", "is it good?");
        let media = MediaInput {
            images: Some(vec![MediaItem::Bytes(vec![1, 2, 3])]),
            ..MediaInput::default()
        };
        let err = service
            .decide("state", &questions, &media)
            .expect_err("no vision encoder");
        assert_eq!(err.code, ErrorCode::ModalityNotSupported);
    }

    #[test]
    fn service_media_fusion_and_kwargs_validation() {
        let params = ServiceParams {
            dim: 64,
            vision_encoder: Some(Arc::new(
                HashVisionEncoder::new(64).expect("vision encoder"),
            )),
            ..ServiceParams::default()
        };
        let service = DecisionService::new(params).expect("service");
        let questions = noul_questions("q", "is it good?");
        let mut kwargs = Map::new();
        kwargs.insert("media_weight".to_string(), json!(0.5));
        kwargs.insert("max_frames".to_string(), json!(4));
        let media = MediaInput {
            images: Some(vec![MediaItem::Bytes(b"abc".to_vec())]),
            videos: None,
            media_kwargs: Some(kwargs),
        };
        let fused = service
            .decide("state text", &questions, &media)
            .expect("media decide");
        assert_eq!(fused.len(), 1);
        let mut invalid = Map::new();
        invalid.insert("media_weight".to_string(), json!(2.0));
        let invalid_kwargs = MediaInput {
            images: Some(vec![MediaItem::Bytes(b"abc".to_vec())]),
            videos: None,
            media_kwargs: Some(invalid),
        };
        let err = service
            .decide("state text", &questions, &invalid_kwargs)
            .expect_err("invalid weight");
        assert_eq!(err.code, ErrorCode::MediaInvalid);
    }

    #[test]
    fn service_route_off_keeps_questions_and_transfers_empty() {
        let service = DecisionService::new(ServiceParams::default()).expect("service");
        let questions = noul_questions("q", "is it good?");
        let (routed, transfers) = service.route(&questions).expect("route off");
        assert_eq!(routed, questions);
        assert!(transfers.is_empty());
    }

    #[test]
    fn service_rejects_badchoice_head_and_router() {
        let bad_head = ServiceParams {
            choice_head: "bogus".to_string(),
            ..ServiceParams::default()
        };
        assert_eq!(
            DecisionService::new(bad_head).err().map(|err| err.code),
            Some(ErrorCode::RequestInvalid)
        );
        let bad_router = ServiceParams {
            question_router: "fuzzy".to_string(),
            ..ServiceParams::default()
        };
        assert_eq!(
            DecisionService::new(bad_router).err().map(|err| err.code),
            Some(ErrorCode::RequestInvalid)
        );
        let bad_threshold = ServiceParams {
            question_router_threshold: 1.5,
            ..ServiceParams::default()
        };
        assert_eq!(
            DecisionService::new(bad_threshold)
                .err()
                .map(|err| err.code),
            Some(ErrorCode::RequestInvalid)
        );
    }

    #[test]
    fn response_to_json_omits_empty_abstentions_and_nulls() {
        let mut decisions = IndexMap::new();
        decisions.insert(
            "q".to_string(),
            DecisionResult::Noul(NoulResult::new(0.9).expect("noul")),
        );
        let mut usage = IndexMap::new();
        usage.insert("route".to_string(), json!("local"));
        usage.insert("cost_usd".to_string(), Value::Null);
        let response = DecisionResponse {
            decisions,
            usage,
            abstained: vec!["q".to_string()],
            abstentions: IndexMap::from([("q".to_string(), "confidence".to_string())]),
        };
        let without_none = response.to_json(false);
        assert!(without_none["usage"].get("cost_usd").is_none());
        assert_eq!(without_none["abstained"], json!(["q"]));
        assert_eq!(without_none["abstentions"]["q"], json!("confidence"));
        let with_none = response.to_json(true);
        assert_eq!(with_none["usage"]["cost_usd"], Value::Null);
        let empty = DecisionResponse {
            decisions: IndexMap::new(),
            usage: IndexMap::new(),
            abstained: Vec::new(),
            abstentions: IndexMap::new(),
        };
        let json_value = empty.to_json(true);
        assert!(json_value.get("abstained").is_none());
        assert!(json_value.get("abstentions").is_none());
    }

    #[test]
    fn decision_engine_local_hash_end_to_end() {
        let dir = TempDir::new("e2e");
        let mut config = base_config(&dir.path);
        config.abstain_confidence = 0.99;
        let engine = DecisionEngine::new(config).expect("engine");
        assert_eq!(engine.backend_name(), "local");
        let questions = noul_questions("q", "is it good?");
        let response = engine
            .decide("hello world", &questions, &MediaInput::default(), None)
            .expect("decide");
        assert_eq!(response.decisions.len(), 1);
        assert!(matches!(
            response.decisions.get("q"),
            Some(DecisionResult::Noul(_))
        ));
        assert_eq!(response.usage.get("route"), Some(&json!("local")));
        assert_eq!(response.usage.get("cost_units"), Some(&json!(0.0)));
        assert!(response.usage.get("latency_ms").is_some());
        assert!(response.abstained.is_empty());

        // abstain 策略：未训练头概率 0.5 → confidence 0.5 < 0.99。
        let policy = Policy {
            mode: policy::PolicyMode::Abstain,
            ..Policy::default()
        };
        let abstained = engine
            .decide(
                "hello world",
                &questions,
                &MediaInput::default(),
                Some(&policy),
            )
            .expect("abstain decide");
        assert_eq!(abstained.abstained, vec!["q".to_string()]);
        assert_eq!(
            abstained.abstentions.get("q").map(String::as_str),
            Some("confidence")
        );
        let payload = abstained.to_json(false);
        assert_eq!(payload["abstentions"]["q"], json!("confidence"));

        // decide_many 返回每个状态一个响应。
        let batch = engine
            .decide_many(&["one".to_string(), "two".to_string()], &questions, None)
            .expect("batch");
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].decisions.len(), 1);
    }

    #[test]
    fn decision_engine_info_and_readiness_payloads() {
        let dir = TempDir::new("info");
        let engine = DecisionEngine::new(base_config(&dir.path)).expect("engine");
        let info = engine.info();
        assert_eq!(info["backend"], json!("local"));
        assert_eq!(info["service"]["untrained_policy"], json!("allow"));
        assert_eq!(info["service"]["choice_head"], json!("linear"));
        let readiness = engine.readiness();
        assert_eq!(readiness["ready"], json!(true));
        assert_eq!(readiness["service"]["checkpoints"], json!(0));
        assert_eq!(readiness["service"]["encoder_loaded"], json!(true));
        assert!(engine.catalog().is_empty());
        assert_eq!(engine.warmup().expect("warmup"), 0);
        let snapshot = engine.stats_snapshot();
        assert_eq!(snapshot["decisions"], json!(0));
        assert_eq!(snapshot["abstain_rate"], json!(0.0));
    }

    #[test]
    fn decision_engine_policy_requires_risk_model_for_risk_mode() {
        let dir = TempDir::new("policy");
        let engine = DecisionEngine::new(base_config(&dir.path)).expect("engine");
        let questions = noul_questions("q", "is it good?");
        let policy = Policy {
            mode: policy::PolicyMode::Risk,
            risk_budget: Some(0.5),
            ..Policy::default()
        };
        let err = engine
            .decide("hello", &questions, &MediaInput::default(), Some(&policy))
            .expect_err("risk needs model");
        assert_eq!(err.code, ErrorCode::PolicyUnsupported);
    }

    #[test]
    fn decision_engine_rejects_policy_over_limits() {
        let dir = TempDir::new("limits");
        let engine = DecisionEngine::new(base_config(&dir.path)).expect("engine");
        let questions = noul_questions("q", "is it good?");
        let policy = Policy {
            latency_ms: Some(9999.0),
            ..Policy::default()
        };
        let err = engine
            .decide("hello", &questions, &MediaInput::default(), Some(&policy))
            .expect_err("over limit");
        assert_eq!(err.code, ErrorCode::PolicyLimitExceeded);
    }

    #[test]
    fn decision_engine_budget_abstentions_mark_all_questions() {
        let dir = TempDir::new("budget");
        let engine = DecisionEngine::new(base_config(&dir.path)).expect("engine");
        let mut questions = noul_questions("a", "is a good?");
        questions.insert(
            "b".to_string(),
            QuestionSpec::Noul {
                instructions: "is b good?".to_string(),
                criteria: None,
            },
        );
        let policy = Policy {
            mode: policy::PolicyMode::Off,
            max_cost_usd: Some(0.0),
            ..Policy::default()
        };
        // 本地路由 cost_usd = 0.0 不超过 0.0；无外部计费模型时不要求价格表。
        let response = engine
            .decide("hello", &questions, &MediaInput::default(), Some(&policy))
            .expect("local budget ok");
        assert!(response.abstained.is_empty());

        let latency_policy = Policy {
            mode: policy::PolicyMode::Off,
            latency_ms: Some(0.0),
            ..Policy::default()
        };
        let response = engine
            .decide(
                "hello",
                &questions,
                &MediaInput::default(),
                Some(&latency_policy),
            )
            .expect("latency budget");
        if response
            .usage
            .get("latency_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            > 0.0
        {
            assert_eq!(response.abstained, vec!["a".to_string(), "b".to_string()]);
            assert!(response
                .abstentions
                .values()
                .all(|reason| reason == "latency"));
        }
    }

    #[test]
    fn decision_engine_rejects_unknown_backend_and_http_without_url() {
        let dir = TempDir::new("backend");
        let mut config = base_config(&dir.path);
        config.backend = "bogus".to_string();
        let err = DecisionEngine::new(config).err().expect("unknown backend");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        let mut http_config = base_config(&dir.path);
        http_config.backend = "http".to_string();
        let err = DecisionEngine::new(http_config)
            .err()
            .expect("http without url");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("DECISION_BACKEND_URL"));

        #[cfg(not(feature = "http-client"))]
        {
            let mut http_with_url = base_config(&dir.path);
            http_with_url.backend = "http".to_string();
            http_with_url.backend_url = Some("http://127.0.0.1:9".to_string());
            let err = DecisionEngine::new(http_with_url)
                .err()
                .expect("http feature disabled");
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
        }
    }

    #[test]
    fn decision_engine_shutdown_blocks_further_decisions() {
        let dir = TempDir::new("shutdown");
        let engine = DecisionEngine::new(base_config(&dir.path)).expect("engine");
        let questions = noul_questions("q", "is it good?");
        engine.shutdown();
        let err = engine
            .decide("hello", &questions, &MediaInput::default(), None)
            .expect_err("shutdown");
        assert_eq!(err.code, ErrorCode::EngineShutdown);
        assert_eq!(engine.readiness()["ready"], json!(false));
    }

    #[test]
    fn decision_engine_feedback_unsupported_for_local_backend() {
        let dir = TempDir::new("feedback");
        let engine = DecisionEngine::new(base_config(&dir.path)).expect("engine");
        let example = FeedbackExample {
            question: "q".to_string(),
            decision: DecisionResult::Noul(NoulResult::new(0.9).expect("noul")),
            correct: true,
        };
        let err = engine.feedback(&[example]).expect_err("unsupported");
        assert_eq!(err.code, ErrorCode::FeedbackUnsupported);
        assert!(engine
            .feedback(&[])
            .expect("empty feedback")
            .get("accepted")
            .is_some());
    }

    #[test]
    fn decision_engine_writes_audit_log_records() {
        let dir = TempDir::new("audit");
        let log_path = dir.path.join("decisions.jsonl");
        let mut config = base_config(&dir.path);
        config.decision_log = Some(log_path.to_string_lossy().into_owned());
        let engine = DecisionEngine::new(config).expect("engine");
        let questions = noul_questions("q", "is it good?");
        engine
            .decide("secret state", &questions, &MediaInput::default(), None)
            .expect("decide");
        let content = fs::read_to_string(&log_path).expect("audit log exists");
        assert!(content.contains("\"decisions\""));
        // state 未显式开启时不进入审计日志（INV-10）。
        assert!(!content.contains("secret state"));
    }

    #[test]
    fn async_engine_mirrors_sync_result() {
        let dir = TempDir::new("async");
        let engine = Arc::new(DecisionEngine::new(base_config(&dir.path)).expect("engine"));
        let async_engine = AsyncDecisionEngine::new(engine.clone());
        let questions = noul_questions("q", "is it good?");
        let sync_response = engine
            .decide("hello", &questions, &MediaInput::default(), None)
            .expect("sync");
        let async_response =
            block_on(async_engine.decide("hello", &questions, &MediaInput::default(), None))
                .expect("async");
        assert_eq!(sync_response.decisions, async_response.decisions);
        assert_eq!(async_engine.inner().backend_name(), "local");
    }

    /// 最小 `block_on`：核心库不依赖 tokio，测试里手动 poll 就绪 future。
    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut context = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(output) => return output,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    #[test]
    fn request_limits_validation_checks_state_and_questions() {
        let limits = DecisionLimits::default();
        let questions = noul_questions("q", "is it good?");
        validate_request_limits("short state", &questions, &limits).expect("within limits");
        let long_state = "x".repeat(limits.max_state_chars + 1);
        let err = validate_request_limits(&long_state, &questions, &limits).expect_err("too long");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn pack_metadata_helpers_reject_foreign_signature() {
        let dir = TempDir::new("metadata");
        let heads = dir.path.join("heads.pt");
        fs::write(&heads, b"stub").expect("write heads");
        fs::write(
            dir.path.join("metadata.json"),
            r#"{"questions_signature":"other","gate":{"accepted":true}}"#,
        )
        .expect("write metadata");
        let metadata = pack_metadata(&heads, "expected");
        assert!(metadata.as_object().expect("object").is_empty());
        let metadata = pack_metadata(&heads, "other");
        assert_eq!(pack_gate(&metadata), "ok");
        assert_eq!(
            pack_name(&heads, &metadata, "other"),
            dir.path.file_name().unwrap().to_str().unwrap()
        );
    }

    #[test]
    fn build_encoder_accepts_hash_and_rejects_feature_backends() {
        use crate::config::{DeviceSpec, EncoderBackendChoice};
        let mut config = DecisionConfig {
            device_cache: None,
            encoder_backend: EncoderBackendChoice::Hash,
            ..DecisionConfig::default()
        };
        let encoder = build_encoder(&config).expect("hash encoder");
        assert_eq!(encoder.name(), "HashStateEncoder");
        assert_eq!(encoder.feature_dim(), HashStateEncoder::DEFAULT_DIM);

        config.encoder_backend = EncoderBackendChoice::Auto;
        config.model_id = None;
        let encoder = build_encoder(&config).expect("auto without model id uses hash");
        assert_eq!(encoder.name(), "HashStateEncoder");

        for choice in [
            EncoderBackendChoice::Cuda,
            EncoderBackendChoice::Mlx,
            EncoderBackendChoice::Intel,
        ] {
            config.encoder_backend = choice;
            config.model_id = Some("owner/model".to_string());
            let err = build_encoder(&config)
                .err()
                .expect("unregistered backend must fail closed");
            assert_eq!(err.code, ErrorCode::BackendUnavailable);
        }

        config.encoder_backend = EncoderBackendChoice::Auto;
        config.device = DeviceSpec::Cpu;
        config.model_id = Some(format!(
            "/tmp/gsc-nonexistent-model-dir-{}",
            std::process::id()
        ));
        let err = build_encoder(&config)
            .err()
            .expect("missing model directory must fail");
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }

    #[cfg(not(feature = "vision"))]
    #[test]
    fn vision_model_id_requires_vision_feature_and_media_root() {
        let dir = TempDir::new("vision-cfg");
        let mut config = base_config(&dir.path);
        config.vision_model_id = Some("openai/clip-vit-base-patch32".to_string());
        config.media_root = None;
        let err = DecisionEngine::new(config)
            .err()
            .expect("media_root required");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        let mut config = base_config(&dir.path);
        config.vision_model_id = Some("openai/clip-vit-base-patch32".to_string());
        config.media_root = Some("   ".to_string());
        let err = DecisionEngine::new(config.clone())
            .err()
            .expect("blank media_root rejected");
        assert_eq!(err.code, ErrorCode::RequestInvalid);

        config.media_root = Some(dir.path.to_string_lossy().into_owned());
        let err = DecisionEngine::new(config.clone())
            .err()
            .expect("vision feature disabled");
        assert!(err.message.contains("vision") && err.message.contains("feature"));
    }
}
