//! 本地后端：把本地引擎（`DecisionService`）包装为 [`Backend`]，并处理问题
//! 路由（`transfers`）、trained 标记与关键 usage 字段。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/local.py`（v1.16.4）。
//! 契约锚：REQ-CASCADE-BACKENDS-1、REQ-ROUTER-MODES-1、REQ-CASCADE-USAGE-4。

use std::collections::BTreeSet;
use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{json, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::schema::DecisionResult;

use super::router::{route_questions, RouterConfig};
use super::{
    backend_readiness, decide_many_states, normalize_readiness, Backend, BackendResult,
    Capabilities, MediaInput,
};

/// 本地决策引擎接口（由 `service::DecisionService` 实现）。
///
/// `decide` 必须返回与传入 `questions` 键集完全一致的结果；缺失或多余都会
/// 被 [`LocalHeadsBackend`] 拒绝（fail-closed）。
pub trait LocalEngine: Send + Sync {
    /// 支持的输入模态集合。
    fn modalities(&self) -> BTreeSet<String>;

    /// 执行本地决策（按问题名返回类型化决策）。
    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<IndexMap<String, DecisionResult>, GscDecisionError>;

    /// 问题集合对应的头是否已训练（`None` 表示引擎不报告）。
    fn trained(&self, _questions: &IndexMap<String, QuestionSpec>) -> Option<bool> {
        None
    }

    /// 已知问题规格目录（问题路由的匹配目标）。
    fn known_specs(&self) -> IndexMap<String, QuestionSpec> {
        IndexMap::new()
    }

    /// 应用引擎自身的问题路由配置（默认透传）。
    fn route(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<(IndexMap<String, QuestionSpec>, IndexMap<String, String>), GscDecisionError> {
        let mut routed = IndexMap::with_capacity(questions.len());
        for (name, spec) in questions {
            routed.insert(name.clone(), spec.clone());
        }
        Ok((routed, IndexMap::new()))
    }

    /// 供 embedding 问题路由编码指令文本；默认不支持。
    fn encode_texts(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            "local engine does not provide text embeddings for question routing",
        ))
    }

    /// 批量决策（文本输入，无媒体）；默认逐状态调用 [`LocalEngine::decide`]。
    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<Vec<IndexMap<String, DecisionResult>>, GscDecisionError> {
        let media = MediaInput::default();
        let mut results = Vec::with_capacity(states.len());
        for state in states {
            results.push(self.decide(state, questions, &media)?);
        }
        Ok(results)
    }

    /// choice 头类型（`"linear"` 或 `"option_scoring"`；`None` 表示不报告）。
    fn choice_head(&self) -> Option<&str> {
        None
    }

    /// 引擎就绪报告（JSON 对象，至少含 `ready`）。
    fn readiness(&self) -> Value {
        json!({"ready": true})
    }

    /// 引擎未训练策略（`"allow"` / `"refuse"` / `"fallback"`）。
    fn untrained_policy(&self) -> Option<&str> {
        None
    }
}

/// 本地引擎后端：声明引擎模态、路由问题、补齐 usage 并重映射转接结果。
pub struct LocalHeadsBackend {
    engine: Arc<dyn LocalEngine>,
    name: String,
    router: RouterConfig,
}

impl LocalHeadsBackend {
    /// 以默认名称 `"local"` 与关闭的问题路由构造。
    pub fn new(engine: Arc<dyn LocalEngine>) -> Self {
        Self {
            engine,
            name: "local".to_string(),
            router: RouterConfig::off(),
        }
    }

    /// 指定后端名称。
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// 指定问题路由配置。
    pub fn with_router(mut self, router: RouterConfig) -> Self {
        self.router = router;
        self
    }

    /// 底层引擎引用。
    pub fn engine(&self) -> &Arc<dyn LocalEngine> {
        &self.engine
    }

    fn route_questions_for(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<(IndexMap<String, QuestionSpec>, IndexMap<String, String>), GscDecisionError> {
        if self.router.mode == "off" {
            return self.engine.route(questions);
        }
        let catalog = self.engine.known_specs();
        if self.router.mode == "embedding" {
            let engine = Arc::clone(&self.engine);
            let encode = move |texts: &[String]| engine.encode_texts(texts);
            let encoder: &dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> = &encode;
            route_questions(
                questions,
                &catalog,
                &self.router.mode,
                self.router.threshold,
                Some(encoder),
            )
        } else {
            route_questions(
                questions,
                &catalog,
                &self.router.mode,
                self.router.threshold,
                None,
            )
        }
    }

    fn usage_map(
        count: usize,
        trained: Option<bool>,
        transfers: &IndexMap<String, String>,
    ) -> IndexMap<String, Value> {
        let mut usage = IndexMap::new();
        usage.insert("questions".to_string(), Value::from(count as u64));
        usage.insert(
            "trained".to_string(),
            match trained {
                Some(flag) => Value::Bool(flag),
                None => Value::Null,
            },
        );
        if !transfers.is_empty() {
            usage.insert(
                "transferred".to_string(),
                Value::from(transfers.len() as u64),
            );
        }
        usage
    }

    fn apply_option_scoring_route(
        engine: &dyn LocalEngine,
        routed: &IndexMap<String, QuestionSpec>,
        usage: &mut IndexMap<String, Value>,
    ) {
        if engine.choice_head() == Some("option_scoring")
            && routed
                .values()
                .any(|spec| matches!(spec, QuestionSpec::Choice { .. }))
        {
            usage.insert(
                "route".to_string(),
                Value::String("option_scoring".to_string()),
            );
        }
    }

    fn validate_engine_decisions(
        routed: &IndexMap<String, QuestionSpec>,
        decisions: &IndexMap<String, DecisionResult>,
    ) -> Result<(), GscDecisionError> {
        let missing: Vec<&str> = routed
            .keys()
            .filter(|name| !decisions.contains_key(*name))
            .map(String::as_str)
            .collect();
        let extra: Vec<&str> = decisions
            .keys()
            .filter(|name| !routed.contains_key(*name))
            .map(String::as_str)
            .collect();
        if missing.is_empty() && extra.is_empty() {
            return Ok(());
        }
        Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "local engine decisions do not match routed questions \
                 (missing: [{}], extra: [{}])",
                missing.join(", "),
                extra.join(", ")
            ),
        ))
    }

    fn remap_decisions(
        decisions: &IndexMap<String, DecisionResult>,
        transfers: &IndexMap<String, String>,
    ) -> Result<IndexMap<String, DecisionResult>, GscDecisionError> {
        if transfers.is_empty() {
            return Ok(decisions.clone());
        }
        let mut by_target: IndexMap<String, Vec<String>> = IndexMap::new();
        for (original, target) in transfers {
            by_target
                .entry(target.clone())
                .or_default()
                .push(original.clone());
        }
        let mut remapped = IndexMap::new();
        for (name, result) in decisions {
            if !by_target.contains_key(name) {
                remapped.insert(name.clone(), result.clone());
            }
        }
        for (target, originals) in &by_target {
            let result = decisions.get(target).ok_or_else(|| {
                GscDecisionError::new(
                    ErrorCode::Internal,
                    "local engine decisions are missing a routed transfer target",
                )
            })?;
            for original in originals {
                remapped.insert(original.clone(), result.clone());
            }
        }
        Ok(remapped)
    }
}

impl Backend for LocalHeadsBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            modalities: self.engine.modalities(),
            accepts_feedback: false,
        }
    }

    fn readiness(&self) -> Value {
        let mut report = normalize_readiness(self.engine.readiness());
        if let Value::Object(map) = &mut report {
            map.entry("backend".to_string())
                .or_insert_with(|| Value::String(self.name.clone()));
        }
        report
    }

    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        let original_count = questions.len();
        let (routed, transfers) = self.route_questions_for(questions)?;
        let decisions = self.engine.decide(state, &routed, media)?;
        Self::validate_engine_decisions(&routed, &decisions)?;
        let mut usage = Self::usage_map(original_count, self.engine.trained(&routed), &transfers);
        Self::apply_option_scoring_route(&*self.engine, &routed, &mut usage);
        let remapped = Self::remap_decisions(&decisions, &transfers)?;
        Ok(BackendResult::new(remapped, usage))
    }

    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        let text_only =
            media.images.is_none() && media.videos.is_none() && media.media_kwargs.is_none();
        if !text_only {
            return decide_many_states(self, states, questions, media);
        }
        let original_count = questions.len();
        let (routed, transfers) = self.route_questions_for(questions)?;
        let decisions_list = self.engine.decide_many(states, &routed)?;
        // trained 在运行后读取：头可能此时才加载完成。
        let base_usage = Self::usage_map(original_count, self.engine.trained(&routed), &transfers);
        let mut base_usage = base_usage;
        Self::apply_option_scoring_route(&*self.engine, &routed, &mut base_usage);
        let mut results = Vec::with_capacity(decisions_list.len());
        for decisions in decisions_list {
            Self::validate_engine_decisions(&routed, &decisions)?;
            let remapped = Self::remap_decisions(&decisions, &transfers)?;
            results.push(BackendResult::new(remapped, base_usage.clone()));
        }
        Ok(results)
    }

    fn untrained_policy(&self) -> Option<&str> {
        self.engine.untrained_policy()
    }
}

/// 参考 `base.py::backend_readiness` 的统一入口（对 `LocalHeadsBackend` 同样适用）。
pub fn local_backend_readiness(backend: &dyn Backend) -> Value {
    backend_readiness(backend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{IMAGE, TEXT};
    use crate::schema::NoulResult;
    use parking_lot::Mutex;

    fn noul(confidence: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult {
            r#type: "noul".to_string(),
            noul: confidence,
            confidence,
        })
    }

    fn questions(names: &[&str]) -> IndexMap<String, QuestionSpec> {
        let mut map = IndexMap::new();
        for name in names {
            map.insert(
                (*name).to_string(),
                QuestionSpec::Noul {
                    instructions: format!("?{name}"),
                    criteria: None,
                },
            );
        }
        map
    }

    struct StubEngine {
        modalities: BTreeSet<String>,
        trained: Option<bool>,
        choice_head: Option<String>,
        route_target: Option<(String, String)>,
        decisions_by_name: std::collections::HashMap<String, f64>,
        seen: Mutex<Vec<(String, Vec<String>)>>,
        extra_decision: bool,
        drop_decision: bool,
        known: IndexMap<String, QuestionSpec>,
        untrained_policy: Option<String>,
    }

    impl StubEngine {
        fn new() -> Self {
            let mut modalities = BTreeSet::new();
            modalities.insert(TEXT.to_string());
            Self {
                modalities,
                trained: Some(false),
                choice_head: None,
                route_target: None,
                decisions_by_name: std::collections::HashMap::new(),
                seen: Mutex::new(Vec::new()),
                extra_decision: false,
                drop_decision: false,
                known: IndexMap::new(),
                untrained_policy: None,
            }
        }
    }

    impl LocalEngine for StubEngine {
        fn modalities(&self) -> BTreeSet<String> {
            self.modalities.clone()
        }

        fn decide(
            &self,
            state: &str,
            questions: &IndexMap<String, QuestionSpec>,
            _media: &MediaInput,
        ) -> Result<IndexMap<String, DecisionResult>, GscDecisionError> {
            self.seen
                .lock()
                .push((state.to_string(), questions.keys().cloned().collect()));
            let mut decisions = IndexMap::new();
            for name in questions.keys() {
                if self.drop_decision && name == "b" {
                    continue;
                }
                let confidence = self.decisions_by_name.get(name).copied().unwrap_or(0.9);
                decisions.insert(name.clone(), noul(confidence));
            }
            if self.extra_decision {
                decisions.insert("ghost".to_string(), noul(0.5));
            }
            Ok(decisions)
        }

        fn trained(&self, _questions: &IndexMap<String, QuestionSpec>) -> Option<bool> {
            self.trained
        }

        fn known_specs(&self) -> IndexMap<String, QuestionSpec> {
            self.known.clone()
        }

        fn route(
            &self,
            questions: &IndexMap<String, QuestionSpec>,
        ) -> Result<(IndexMap<String, QuestionSpec>, IndexMap<String, String>), GscDecisionError>
        {
            match &self.route_target {
                Some((original, target)) if questions.contains_key(original) => {
                    let mut routed = questions.clone();
                    let spec = routed.shift_remove(original).expect("present");
                    routed.insert(target.clone(), spec);
                    let mut transfers = IndexMap::new();
                    transfers.insert(original.clone(), target.clone());
                    Ok((routed, transfers))
                }
                _ => Ok((questions.clone(), IndexMap::new())),
            }
        }

        fn choice_head(&self) -> Option<&str> {
            self.choice_head.as_deref()
        }

        fn untrained_policy(&self) -> Option<&str> {
            self.untrained_policy.as_deref()
        }
    }

    #[test]
    fn local_backend_capabilities_and_readiness() {
        let mut engine = StubEngine::new();
        engine.modalities.insert(IMAGE.to_string());
        let backend = LocalHeadsBackend::new(Arc::new(engine));
        assert_eq!(backend.name(), "local");
        let caps = backend.capabilities();
        assert_eq!(caps.modalities.len(), 2);
        assert!(caps.modalities.contains(IMAGE));
        assert!(!caps.accepts_feedback);
        let readiness = backend.readiness();
        assert_eq!(readiness["ready"], Value::Bool(true));
        assert_eq!(readiness["backend"], Value::String("local".to_string()));
    }

    #[test]
    fn local_backend_decide_usage_and_route_fields() {
        let mut engine = StubEngine::new();
        engine.choice_head = Some("option_scoring".to_string());
        engine.trained = Some(false);
        let backend = LocalHeadsBackend::new(Arc::new(engine));
        let mut qs = questions(&["a"]);
        qs.insert(
            "c".to_string(),
            QuestionSpec::Choice {
                instructions: "pick".to_string(),
                options: vec!["x".to_string(), "y".to_string()],
                criteria: None,
            },
        );
        let result = backend
            .decide("state", &qs, &MediaInput::default())
            .expect("decide");
        assert_eq!(result.decisions.len(), 2);
        assert_eq!(result.usage["questions"], Value::from(2u64));
        assert_eq!(result.usage["trained"], Value::Bool(false));
        assert_eq!(
            result.usage["route"],
            Value::String("option_scoring".to_string())
        );
        assert!(result.usage.get("transferred").is_none());
    }

    #[test]
    fn local_backend_remaps_transfers_and_sets_usage() {
        let mut engine = StubEngine::new();
        engine.trained = None;
        engine.route_target = Some(("para".to_string(), "known".to_string()));
        let mut known = IndexMap::new();
        known.insert(
            "known".to_string(),
            QuestionSpec::Noul {
                instructions: "?".to_string(),
                criteria: None,
            },
        );
        engine.known = known;
        let backend = LocalHeadsBackend::new(Arc::new(engine));
        let qs = questions(&["para", "other"]);
        let result = backend
            .decide("s", &qs, &MediaInput::default())
            .expect("decide");
        assert!(result.decisions.contains_key("para"));
        assert!(result.decisions.contains_key("other"));
        assert!(!result.decisions.contains_key("known"));
        assert_eq!(result.usage["questions"], Value::from(2u64));
        assert_eq!(result.usage["trained"], Value::Null);
        assert_eq!(result.usage["transferred"], Value::from(1u64));
    }

    #[test]
    fn local_backend_rejects_missing_or_extra_decisions() {
        let mut engine = StubEngine::new();
        engine.drop_decision = true;
        let backend = LocalHeadsBackend::new(Arc::new(engine));
        let error = backend
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect_err("missing decision must fail");
        assert_eq!(error.code, ErrorCode::Internal);

        let mut engine = StubEngine::new();
        engine.extra_decision = true;
        let backend = LocalHeadsBackend::new(Arc::new(engine));
        let error = backend
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect_err("extra decision must fail");
        assert_eq!(error.code, ErrorCode::Internal);
    }

    #[test]
    fn local_backend_decide_many_and_router_config() {
        let mut engine = StubEngine::new();
        let mut known = IndexMap::new();
        known.insert(
            "known".to_string(),
            QuestionSpec::Noul {
                instructions: "Is it urgent?".to_string(),
                criteria: None,
            },
        );
        engine.known = known;
        let mut qs = IndexMap::new();
        qs.insert(
            "para".to_string(),
            QuestionSpec::Noul {
                instructions: "is it urgent??".to_string(),
                criteria: None,
            },
        );
        let engine = Arc::new(engine);
        let engine_ref = Arc::clone(&engine);
        let backend = LocalHeadsBackend::new(engine)
            .with_router(RouterConfig::new("exact", 0.9).expect("router"));
        let results = backend
            .decide_many(
                &["s1".to_string(), "s2".to_string()],
                &qs,
                &MediaInput::default(),
            )
            .expect("decide_many");
        assert_eq!(results.len(), 2);
        for result in &results {
            assert!(result.decisions.contains_key("para"));
            assert_eq!(result.usage["transferred"], Value::from(1u64));
        }
        assert_eq!(engine_ref.seen.lock().len(), 2);
    }
}
