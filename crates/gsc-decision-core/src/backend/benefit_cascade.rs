//! benefit-aware 级联：按期望收益升级，而不是按置信度阈值
//! （REQ-BENEFIT-POLICY-1、REQ-BENEFIT-FEEDBACK-2、REQ-BENEFIT-EXPLORE-3）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/benefit.py`（v1.16.4）
//! 与它继承的 `CascadeBackend`（`src/backends/cascade.py`）。
//!
//! 策略比较两个动作的期望效用：设 `p` 为本地正确概率（校准置信度），`q` 为
//! 外部模型在该问题上正确的概率，`D` 为错误成本，`C` 为升级成本，则升级在
//! `p < q - C / (1 + D)` 时有利。`q` 由先验与外部模型反馈的 IPS 加权观测做
//! 贝叶斯收缩得到；`explore` 控制探索性升级的比例，用于无偏估计 `q`。
//!
//! 并发：无 Python 的 `threading.local`；每次 `decide`/`decide_many` 内的
//! propensity 以局部 `HashMap` 传递到 `on_escalated`，不跨请求共享。

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use indexmap::IndexMap;
use parking_lot::Mutex;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{Map, Number, Value};

use crate::backend::{
    backend_readiness, missing_modalities, python_truthy, requested_modalities, Backend,
    BackendResult, Capabilities, MediaInput,
};
use crate::benefit::{
    decision_fingerprint, expected_gain, explore_weight, shrink_accuracy, threshold_for,
    validate_benefit_params, BenefitParams, RemoteAccuracy,
};
use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::risk::ErrorRiskModel;
use crate::schema::DecisionResult;
use crate::store::feedback::{check_record, create_feedback_store, FeedbackStore, KIND_BENEFIT};

fn config_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::PolicyUnsupported, message)
}

/// `DECISION_CASCADE_REMOTE_ACCURACY_BOUND`：`q` 取点估计还是 Wilson 下界。
///
/// 下界在加载 `q` 时经 [`crate::benefit::load_remote_accuracy_with`] 应用；
/// 本字段记录配置来源，供构造校验与诊断保留。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// 点估计（`per_question` / `accuracy`）。
    Point,
    /// Wilson 下界（`per_question_lower` / `accuracy_lower`）。
    Lower,
}

/// 决策指纹的可哈希形式：`(type, choice | round(value, 6), round(confidence, 6))`。
///
/// 浮点值按 `decision_fingerprint` 的 6 位十进制舍入后取位模式比较；`-0.0`
/// 归一化为 `0.0`（Python 元组比较中 `-0.0 == 0.0`）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Fingerprint {
    kind: String,
    value: String,
    confidence_bits: u64,
}

impl Fingerprint {
    fn from_decision(decision: &DecisionResult) -> Self {
        let (kind, value, confidence) = decision_fingerprint(decision);
        let normalized = if confidence == 0.0 { 0.0 } else { confidence };
        Self {
            kind,
            value,
            confidence_bits: normalized.to_bits(),
        }
    }
}

/// benefit 级联配置（构造校验见 [`BenefitAwareCascadeBackend::new`]）。
#[derive(Clone, Debug)]
pub struct BenefitConfig {
    /// 外部模型精度 `q`（标量或按问题映射）。
    pub remote_accuracy: RemoteAccuracy,
    /// 升级成本 `C`（与错误成本同单位）。
    pub escalation_cost: f64,
    /// 错误成本 `D`。
    pub error_cost: f64,
    /// 先验 `q` 的伪观测权重 `W`（参考实现 `feedback_shrinkage`）。
    pub shrinkage: f64,
    /// 探索性升级比例 `epsilon ∈ [0, 1]`。
    pub explore: f64,
    /// 探索 RNG 种子；`None` 时随机初始化。
    pub explore_seed: Option<u64>,
    /// 每个问题 escalation ledger 的最大长度。
    pub ledger_size: usize,
    /// 反馈日志路径；`None` 表示不落盘（计数只在内存）。
    pub feedback_path: Option<PathBuf>,
    /// 保留字段（对齐级联配置形状；benefit 策略自身不做 hard gate）。
    pub gate: Option<Value>,
    /// 保留字段（对齐级联配置形状；benefit 不退回置信度阈值）。
    pub fallback_threshold: f64,
    /// `q` 的边界选择（`Point` / `Lower`；加载期生效，仅记录来源）。
    pub bound: Bound,
}

struct BenefitState {
    /// 问题 -> `(正确数, 总数)`（`info()` 的 `benefit_feedback` 与 `example_counts`）。
    observed: HashMap<String, (u64, u64)>,
    /// 问题 -> `(Σ 权重, Σ 权重·正确)`（IPS 估计）。
    weighted: HashMap<String, (f64, f64)>,
    /// 问题 -> 最近升级的 `(fingerprint, propensity)` 队列，容量 `ledger_size`。
    remote_log: HashMap<String, VecDeque<(Fingerprint, f64)>>,
    /// 探索用 RNG。
    rng: ChaCha8Rng,
}

/// benefit-aware 级联后端。
///
/// `name()` 为 `benefit-cascade[primary->fallback]`；`policy()` 为 `"benefit"`；
/// `accepts_feedback` 为 `true`。反馈只更新经 ledger 匹配到外部升级的问题，
/// 不改本地决策的统计。
pub struct BenefitAwareCascadeBackend {
    primary: Arc<dyn Backend>,
    fallback: Arc<dyn Backend>,
    name: String,
    capabilities: Capabilities,
    remote_accuracy: RemoteAccuracy,
    default_remote_accuracy: f64,
    escalation_cost: f64,
    error_cost: f64,
    shrinkage: f64,
    ledger_size: usize,
    explore: f64,
    bound: Bound,
    gate: Option<Value>,
    fallback_threshold: f64,
    state: Mutex<BenefitState>,
    explore_calls: AtomicU64,
    restored_examples: usize,
    feedback_store: Option<Arc<dyn FeedbackStore>>,
}

impl BenefitAwareCascadeBackend {
    /// 构造级联：先校验 benefit 参数与 `remote_accuracy`，再打开反馈日志并恢复
    /// 已落盘的观测（`kind = "benefit"`）。
    ///
    /// 参数非法/反馈日志不可打开均在此失败（启动期 fail-closed）。
    pub fn new(
        primary: Arc<dyn Backend>,
        fallback: Arc<dyn Backend>,
        config: BenefitConfig,
    ) -> Result<Self, GscDecisionError> {
        let params = BenefitParams {
            escalation_cost: config.escalation_cost,
            error_cost: config.error_cost,
            feedback_shrinkage: config.shrinkage,
            ledger_size: config.ledger_size,
            explore: config.explore,
        };
        validate_benefit_params(&params, &config.remote_accuracy)?;
        if !(0.0..=1.0).contains(&config.fallback_threshold) {
            return Err(config_error(format!(
                "fallback_threshold must be in [0.0, 1.0], got {}",
                config.fallback_threshold
            )));
        }
        let default_accuracy = config.remote_accuracy.default_accuracy()?;
        let name = format!("benefit-cascade[{}->{}]", primary.name(), fallback.name());
        let mut modalities: BTreeSet<String> = primary.capabilities().modalities;
        modalities.extend(fallback.capabilities().modalities);
        let feedback_store = match &config.feedback_path {
            Some(path) => Some(Arc::from(create_feedback_store("jsonl", path)?)),
            None => None,
        };
        let seed = config
            .explore_seed
            .unwrap_or_else(|| rand::thread_rng().gen::<u64>());
        let mut this = Self {
            primary,
            fallback,
            name,
            capabilities: Capabilities {
                modalities,
                accepts_feedback: true,
            },
            remote_accuracy: config.remote_accuracy,
            default_remote_accuracy: default_accuracy,
            escalation_cost: config.escalation_cost,
            error_cost: config.error_cost,
            shrinkage: config.shrinkage,
            ledger_size: config.ledger_size,
            explore: config.explore,
            bound: config.bound,
            gate: config.gate,
            fallback_threshold: config.fallback_threshold,
            state: Mutex::new(BenefitState {
                observed: HashMap::new(),
                weighted: HashMap::new(),
                remote_log: HashMap::new(),
                rng: ChaCha8Rng::seed_from_u64(seed),
            }),
            explore_calls: AtomicU64::new(0),
            restored_examples: 0,
            feedback_store,
        };
        if let Some(store) = this.feedback_store.clone() {
            this.restored_examples = this.restore_observations(store.as_ref())?;
        }
        Ok(this)
    }

    /// 策略名（信息快照用）：`"benefit"`。
    pub fn policy_name(&self) -> &'static str {
        "benefit"
    }

    /// 配置的 `q` 边界类型（诊断用）。
    pub fn bound(&self) -> Bound {
        self.bound
    }

    /// 保留的 hard gate 配置（benefit 策略本身不做 gate 判定）。
    pub fn gate(&self) -> Option<&Value> {
        self.gate.as_ref()
    }

    /// 保留的回退阈值（benefit 策略不使用置信度阈值）。
    pub fn fallback_threshold(&self) -> f64 {
        self.fallback_threshold
    }

    /// 先验 `q`：映射命中取映射值，否则默认 `q`。
    fn prior_accuracy(&self, question: &str) -> f64 {
        match &self.remote_accuracy {
            RemoteAccuracy::Scalar(value) => *value,
            RemoteAccuracy::PerQuestion(per_question) => per_question
                .get(question)
                .copied()
                .unwrap_or(self.default_remote_accuracy),
        }
    }

    /// 已持锁状态下的 `q`：先验 + IPS 加权反馈的贝叶斯收缩。
    fn accuracy_from_state(&self, state: &BenefitState, question: &str) -> f64 {
        let prior = self.prior_accuracy(question);
        let (weight_sum, weighted_correct) =
            state.weighted.get(question).copied().unwrap_or((0.0, 0.0));
        shrink_accuracy(prior, self.shrinkage, weight_sum, weighted_correct)
    }

    /// 问题 `question` 的当前 `q`（含反馈收缩）。
    pub fn remote_accuracy_for(&self, question: &str) -> f64 {
        let state = self.state.lock();
        self.accuracy_from_state(&state, question)
    }

    /// 升级阈值 `q - C / (1 + D)`（`q` 为当前收缩后的精度）。
    pub fn threshold_for(&self, question: &str) -> f64 {
        threshold_for(
            self.remote_accuracy_for(question),
            self.escalation_cost,
            self.error_cost,
        )
    }

    /// 升级的期望收益 `(q - confidence) - C / (1 + D)`；正值才升级。
    pub fn expected_gain(&self, question: &str, confidence: f64) -> f64 {
        expected_gain(
            self.remote_accuracy_for(question),
            confidence,
            self.escalation_cost,
            self.error_cost,
        )
    }

    /// 计算待升级问题名与 propensity（策略升级 1.0，探索升级 `explore`）。
    ///
    /// 对应参考实现 `_uncertain_names`：先清空本次请求的 propensities，再按
    /// 决策插入顺序判定。
    fn uncertain_names(
        &self,
        decisions: &IndexMap<String, DecisionResult>,
    ) -> (Vec<String>, HashMap<String, f64>) {
        let mut propensities: HashMap<String, f64> = HashMap::new();
        let mut names: Vec<String> = Vec::new();
        let mut state = self.state.lock();
        for (name, decision) in decisions {
            let q = self.accuracy_from_state(&state, name);
            let gain = expected_gain(
                q,
                decision.confidence(),
                self.escalation_cost,
                self.error_cost,
            );
            if gain > 0.0 {
                names.push(name.clone());
                propensities.insert(name.clone(), 1.0);
            } else if self.explore > 0.0 && state.rng.gen::<f64>() < self.explore {
                names.push(name.clone());
                propensities.insert(name.clone(), self.explore);
            }
        }
        (names, propensities)
    }

    /// 记录升级到外部模型的决策：追加 `(fingerprint, propensity)` 到 ledger；
    /// 非策略升级（`propensity < 1`）计一次 `explore_calls`。
    fn on_escalated(
        &self,
        decisions: &IndexMap<String, DecisionResult>,
        propensities: &mut HashMap<String, f64>,
    ) {
        let mut state = self.state.lock();
        for (name, decision) in decisions {
            let propensity = propensities.remove(name).unwrap_or(1.0);
            let ledger = state.remote_log.entry(name.clone()).or_default();
            // `ledger_size` 构造期校验 > 0；循环条件仍检查非空避免死循环。
            while ledger.len() >= self.ledger_size && !ledger.is_empty() {
                ledger.pop_front();
            }
            ledger.push_back((Fingerprint::from_decision(decision), propensity));
            if propensity < 1.0 {
                self.explore_calls.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    /// 从反馈日志恢复 `_observed`/`_weighted`（不恢复 ledger）。
    ///
    /// 装订时无法解析的记录被跳过（对应参考实现记录 warning），返回恢复数。
    fn restore_observations(&self, store: &dyn FeedbackStore) -> Result<usize, GscDecisionError> {
        let records = store.load(KIND_BENEFIT)?;
        let mut restored = 0usize;
        let mut state = self.state.lock();
        for record in records {
            let Some(map) = record.as_object() else {
                continue;
            };
            let Some(question) = map.get("question").and_then(Value::as_str) else {
                continue;
            };
            let Some(correct_value) = map.get("correct") else {
                continue;
            };
            let correct = python_truthy(correct_value);
            let propensity = match map.get("propensity") {
                None | Some(Value::Null) => 1.0,
                Some(value) => match value.as_f64() {
                    Some(propensity) => propensity,
                    None => continue,
                },
            };
            let Ok(weight) = explore_weight(propensity) else {
                continue;
            };
            update_observation(&mut state, question, correct, weight);
            restored += 1;
        }
        Ok(restored)
    }

    /// `benefit_info()`：`engine.info()` 的策略参数（键为 1.x 契约）。
    ///
    /// `remote_accuracy` 按配置形态回显（按问题映射或标量）；
    /// `remote_accuracy_default` 恒为标量；阈值与反馈按问题名排序。
    pub fn benefit_info(&self) -> Value {
        let thresholds: Map<String, Value> = sorted_keys_of_remote_accuracy(&self.remote_accuracy)
            .into_iter()
            .map(|name| {
                let value = threshold_for(
                    self.remote_accuracy_for(&name),
                    self.escalation_cost,
                    self.error_cost,
                );
                (name, finite_number(value))
            })
            .collect();
        let (feedback, explore_calls) = {
            let state = self.state.lock();
            let feedback: Map<String, Value> = sorted_pairs(
                state
                    .observed
                    .iter()
                    .map(|(name, stats)| (name.clone(), Number::from(stats.1))),
            )
            .into_iter()
            .map(|(name, count)| (name, Value::Number(count)))
            .collect();
            (feedback, self.explore_calls.load(Ordering::SeqCst))
        };
        let remote_accuracy = match &self.remote_accuracy {
            RemoteAccuracy::PerQuestion(per_question) if !per_question.is_empty() => {
                let mut map = Map::new();
                for (name, value) in per_question {
                    map.insert(name.clone(), finite_number(*value));
                }
                Value::Object(map)
            }
            _ => finite_number(self.default_remote_accuracy),
        };
        let mut info = Map::new();
        info.insert("policy".to_string(), Value::String("benefit".to_string()));
        info.insert("remote_accuracy".to_string(), remote_accuracy);
        info.insert(
            "remote_accuracy_default".to_string(),
            finite_number(self.default_remote_accuracy),
        );
        info.insert(
            "escalation_cost".to_string(),
            finite_number(self.escalation_cost),
        );
        info.insert("error_cost".to_string(), finite_number(self.error_cost));
        info.insert(
            "feedback_shrinkage".to_string(),
            finite_number(self.shrinkage),
        );
        info.insert(
            "benefit_threshold".to_string(),
            finite_number(self.threshold_for("")),
        );
        info.insert("benefit_thresholds".to_string(), Value::Object(thresholds));
        info.insert("benefit_feedback".to_string(), Value::Object(feedback));
        info.insert("explore_rate".to_string(), finite_number(self.explore));
        info.insert(
            "explore_calls".to_string(),
            Value::Number(Number::from(explore_calls)),
        );
        Value::Object(info)
    }

    /// 合并 primary 与 fallback usage（参考实现 `_merge_usage`）。
    fn merge_usage(
        primary_usage: &IndexMap<String, Value>,
        fallback_usage: &IndexMap<String, Value>,
        escalated: usize,
        reason: Option<&str>,
    ) -> IndexMap<String, Value> {
        let mut usage = primary_usage.clone();
        let fallback_object: Map<String, Value> = fallback_usage
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        usage.insert("fallback".to_string(), Value::Object(fallback_object));
        usage.insert(
            "escalated".to_string(),
            Value::Number(Number::from(escalated as u64)),
        );
        if let Some(reason) = reason {
            usage.insert("reason".to_string(), Value::String(reason.to_string()));
        }
        usage
    }

    /// primary 未训练时是否整单升级：仅当 primary 声明
    /// `untrained_policy == "fallback"`（参考实现 `untrained_falls_back`）。
    fn untrained_falls_back(&self) -> bool {
        self.primary.untrained_policy() == Some("fallback")
    }

    fn whole_fallback_decision(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
        reason: &str,
    ) -> Result<BackendResult, GscDecisionError> {
        let result = self.fallback.decide(state, questions, media)?;
        let mut propensities = HashMap::new();
        self.on_escalated(&result.decisions, &mut propensities);
        let usage = Self::merge_usage(
            &IndexMap::new(),
            &result.usage,
            questions.len(),
            Some(reason),
        );
        Ok(BackendResult {
            decisions: result.decisions,
            usage,
        })
    }

    fn whole_fallback_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
        reason: &str,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        let results = self.fallback.decide_many(states, questions, media)?;
        let mut out = Vec::with_capacity(results.len());
        for result in results {
            let mut propensities = HashMap::new();
            self.on_escalated(&result.decisions, &mut propensities);
            let usage = Self::merge_usage(
                &IndexMap::new(),
                &result.usage,
                questions.len(),
                Some(reason),
            );
            out.push(BackendResult {
                decisions: result.decisions,
                usage,
            });
        }
        Ok(out)
    }

    fn decide_single(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        let requested = requested_modalities(true, media);
        let supported = self.primary.capabilities().modalities;
        if !missing_modalities(&requested, &supported).is_empty() {
            return self.whole_fallback_decision(state, questions, media, "modality");
        }
        let primary_result = match self.primary.decide(state, questions, media) {
            Ok(result) => result,
            Err(error)
                if error.code == ErrorCode::UntrainedHeads && self.untrained_falls_back() =>
            {
                return self.whole_fallback_decision(state, questions, media, "untrained");
            }
            Err(error) => return Err(error),
        };
        let BackendResult {
            decisions,
            usage: primary_usage,
        } = primary_result;
        let (uncertain, mut propensities) = self.uncertain_names(&decisions);
        if uncertain.is_empty() {
            let mut usage = primary_usage;
            usage.insert("escalated".to_string(), Value::from(0_u64));
            return Ok(BackendResult { decisions, usage });
        }
        let subset: IndexMap<String, QuestionSpec> = uncertain
            .iter()
            .filter_map(|name| questions.get(name).map(|spec| (name.clone(), spec.clone())))
            .collect();
        let fallback_result = self.fallback.decide(state, &subset, media)?;
        self.on_escalated(&fallback_result.decisions, &mut propensities);
        let mut merged = decisions;
        for (name, decision) in fallback_result.decisions {
            merged.insert(name, decision);
        }
        let usage = Self::merge_usage(
            &primary_usage,
            &fallback_result.usage,
            uncertain.len(),
            Some("benefit"),
        );
        Ok(BackendResult {
            decisions: merged,
            usage,
        })
    }
}

fn finite_number(value: f64) -> Value {
    Number::from_f64(value)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

fn sorted_keys_of_remote_accuracy(remote_accuracy: &RemoteAccuracy) -> Vec<String> {
    match remote_accuracy {
        RemoteAccuracy::Scalar(_) => Vec::new(),
        RemoteAccuracy::PerQuestion(per_question) => {
            let mut names: Vec<String> = per_question.keys().cloned().collect();
            names.sort();
            names
        }
    }
}

fn sorted_pairs(values: impl Iterator<Item = (String, Number)>) -> Vec<(String, Number)> {
    let mut pairs: Vec<(String, Number)> = values.collect();
    pairs.sort_by(|left, right| left.0.cmp(&right.0));
    pairs
}

/// 更新 `_observed` 与 `_weighted`（调用方持有状态锁）。
fn update_observation(state: &mut BenefitState, question: &str, correct: bool, weight: f64) {
    {
        let observed = state.observed.entry(question.to_string()).or_insert((0, 0));
        if correct {
            observed.0 += 1;
        }
        observed.1 += 1;
    }
    {
        let weighted = state
            .weighted
            .entry(question.to_string())
            .or_insert((0.0, 0.0));
        weighted.0 += weight;
        if correct {
            weighted.1 += weight;
        }
    }
}

impl Backend for BenefitAwareCascadeBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    /// 级联就绪：primary 就绪即就绪；fallback 不可用标记 `degraded`。
    fn readiness(&self) -> Value {
        let primary = backend_readiness(self.primary.as_ref());
        let fallback = backend_readiness(self.fallback.as_ref());
        let primary_ready = primary
            .get("ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let fallback_ready = fallback
            .get("ready")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut report = Map::new();
        report.insert("ready".to_string(), Value::Bool(primary_ready));
        report.insert("backend".to_string(), Value::String(self.name.clone()));
        report.insert("primary".to_string(), primary);
        report.insert("fallback".to_string(), fallback);
        if !fallback_ready {
            report.insert("degraded".to_string(), Value::Bool(true));
        }
        Value::Object(report)
    }

    fn decide(
        &self,
        state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        self.decide_single(state, questions, media)
    }

    /// 批处理级联：primary 一次批调用，逐状态按收益规则升级不确的题。
    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let requested = requested_modalities(true, media);
        let supported = self.primary.capabilities().modalities;
        if !missing_modalities(&requested, &supported).is_empty() {
            return self.whole_fallback_many(states, questions, media, "modality");
        }
        let primary_results = match self.primary.decide_many(states, questions, media) {
            Ok(results) => results,
            Err(error)
                if error.code == ErrorCode::UntrainedHeads && self.untrained_falls_back() =>
            {
                return self.whole_fallback_many(states, questions, media, "untrained");
            }
            Err(error) => return Err(error),
        };
        let mut results = Vec::with_capacity(primary_results.len());
        for (state, primary_result) in states.iter().zip(primary_results) {
            let BackendResult {
                decisions,
                usage: primary_usage,
            } = primary_result;
            let (uncertain, mut propensities) = self.uncertain_names(&decisions);
            if uncertain.is_empty() {
                let mut usage = primary_usage;
                usage.insert("escalated".to_string(), Value::from(0_u64));
                results.push(BackendResult { decisions, usage });
                continue;
            }
            let subset: IndexMap<String, QuestionSpec> = uncertain
                .iter()
                .filter_map(|name| questions.get(name).map(|spec| (name.clone(), spec.clone())))
                .collect();
            let fallback_result = self.fallback.decide(state, &subset, media)?;
            self.on_escalated(&fallback_result.decisions, &mut propensities);
            let mut merged = decisions;
            for (name, decision) in fallback_result.decisions {
                merged.insert(name, decision);
            }
            let usage = Self::merge_usage(
                &primary_usage,
                &fallback_result.usage,
                uncertain.len(),
                Some("benefit"),
            );
            results.push(BackendResult {
                decisions: merged,
                usage,
            });
        }
        Ok(results)
    }

    fn policy(&self) -> Option<&str> {
        Some("benefit")
    }

    fn benefit_info(&self) -> Option<Value> {
        Some(self.benefit_info())
    }

    /// 升级原因：benefit 策略恒为 `"benefit"`（仅实际升级时写入 usage）。
    fn escalation_reason(&self) -> Option<String> {
        Some("benefit".to_string())
    }

    /// 每个问题已累计的外部回答标注数（`_observed` 的计数）。
    fn example_counts(&self) -> IndexMap<String, usize> {
        let state = self.state.lock();
        let mut names: Vec<String> = state.observed.keys().cloned().collect();
        names.sort();
        names
            .into_iter()
            .filter_map(|name| {
                state
                    .observed
                    .get(&name)
                    .map(|stats| (name, stats.1 as usize))
            })
            .collect()
    }

    fn feedback_restored(&self) -> usize {
        self.restored_examples
    }

    fn explore_calls(&self) -> u64 {
        self.explore_calls.load(Ordering::SeqCst)
    }

    /// 记录外部回答的反馈（REQ-BENEFIT-FEEDBACK-2-AC03）。
    ///
    /// 只匹配 ledger 中发往外部模型的决策指纹（逐条首个匹配）；未匹配忽略；
    /// 仅当有匹配时写反馈日志并更新 `_observed`/`_weighted`，从 ledger 移除
    /// 匹配项。一律返回 `Ok(None)`（benefit 不重训风险模型）。
    fn add_examples(
        &self,
        question: &str,
        decisions: &[DecisionResult],
        correct: &[bool],
    ) -> Result<Option<Arc<ErrorRiskModel>>, GscDecisionError> {
        if decisions.len() != correct.len() {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "decisions and correct must have the same length",
            ));
        }
        let mut state = self.state.lock();
        let mut remaining: Vec<(Fingerprint, f64)> = match state.remote_log.get(question) {
            Some(ledger) if !ledger.is_empty() => ledger.iter().cloned().collect(),
            _ => return Ok(None),
        };
        let mut accepted: Vec<(Map<String, Value>, f64)> = Vec::new();
        for (decision, flag) in decisions.iter().zip(correct.iter()) {
            let fingerprint = Fingerprint::from_decision(decision);
            let Some(position) = remaining
                .iter()
                .position(|(known, _)| known == &fingerprint)
            else {
                continue;
            };
            let (_, propensity) = remaining.remove(position);
            let weight = explore_weight(propensity)?;
            let mut record = Map::new();
            record.insert("kind".to_string(), Value::String(KIND_BENEFIT.to_string()));
            record.insert("question".to_string(), Value::String(question.to_string()));
            record.insert(
                "correct".to_string(),
                Value::Number(Number::from(if *flag { 1_u64 } else { 0_u64 })),
            );
            record.insert("propensity".to_string(), finite_number(propensity));
            let checked = check_record(&Value::Object(record), KIND_BENEFIT)?;
            accepted.push((checked, weight));
        }
        if accepted.is_empty() {
            return Ok(None);
        }
        if let Some(store) = &self.feedback_store {
            let records: Vec<Value> = accepted
                .iter()
                .map(|(record, _)| Value::Object(record.clone()))
                .collect();
            store.append(&records)?;
        }
        if let Some(ledger) = state.remote_log.get_mut(question) {
            ledger.clear();
            ledger.extend(remaining);
        }
        for (record, weight) in &accepted {
            let flag = record
                .get("correct")
                .and_then(Value::as_i64)
                .map(|value| value != 0)
                .unwrap_or(false);
            update_observation(&mut state, question, flag, *weight);
        }
        Ok(None)
    }

    fn feedback_store(&self) -> Option<Arc<dyn FeedbackStore>> {
        self.feedback_store.clone()
    }

    fn close(&self) {
        self.primary.close();
        self.fallback.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::NoulResult;
    use serde_json::json;
    use std::fs;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering as TestOrdering};

    struct StubBackend {
        name: String,
        values: Mutex<IndexMap<String, f64>>,
        calls: Mutex<Vec<(String, Vec<String>)>>,
        usage: IndexMap<String, Value>,
        modalities: BTreeSet<String>,
        untrained: bool,
        untrained_policy: Option<String>,
    }

    impl StubBackend {
        fn new(name: &str, pairs: &[(&str, f64)]) -> Self {
            let mut values = IndexMap::new();
            for (question, value) in pairs {
                values.insert((*question).to_string(), *value);
            }
            let mut usage = IndexMap::new();
            usage.insert("calls".to_string(), Value::from(1));
            Self {
                name: name.to_string(),
                values: Mutex::new(values),
                calls: Mutex::new(Vec::new()),
                usage,
                modalities: BTreeSet::from([crate::backend::TEXT.to_string()]),
                untrained: false,
                untrained_policy: None,
            }
        }

        fn with_modalities(mut self, modalities: &[&str]) -> Self {
            self.modalities = modalities.iter().map(|item| (*item).to_string()).collect();
            self
        }

        fn untrained(mut self) -> Self {
            self.untrained = true;
            self
        }

        fn with_untrained_policy(mut self, policy: Option<&str>) -> Self {
            self.untrained_policy = policy.map(str::to_string);
            self
        }

        fn calls(&self) -> Vec<(String, Vec<String>)> {
            self.calls.lock().clone()
        }
    }

    impl Backend for StubBackend {
        fn name(&self) -> &str {
            &self.name
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                modalities: self.modalities.clone(),
                accepts_feedback: false,
            }
        }

        fn readiness(&self) -> Value {
            json!({"ready": true, "backend": self.name})
        }

        fn untrained_policy(&self) -> Option<&str> {
            self.untrained_policy.as_deref()
        }

        fn decide(
            &self,
            state: &str,
            questions: &IndexMap<String, QuestionSpec>,
            _media: &MediaInput,
        ) -> Result<BackendResult, GscDecisionError> {
            self.calls
                .lock()
                .push((state.to_string(), questions.keys().cloned().collect()));
            if self.untrained {
                return Err(GscDecisionError::new(
                    ErrorCode::UntrainedHeads,
                    "no trained checkpoint",
                ));
            }
            let values = self.values.lock();
            let mut decisions = IndexMap::new();
            for name in questions.keys() {
                let value = values.get(name).copied().unwrap_or(0.0);
                decisions.insert(
                    name.clone(),
                    DecisionResult::Noul(NoulResult {
                        r#type: "noul".to_string(),
                        noul: value,
                        confidence: value,
                    }),
                );
            }
            Ok(BackendResult {
                decisions,
                usage: self.usage.clone(),
            })
        }

        fn decide_many(
            &self,
            states: &[String],
            questions: &IndexMap<String, QuestionSpec>,
            media: &MediaInput,
        ) -> Result<Vec<BackendResult>, GscDecisionError> {
            let mut results = Vec::with_capacity(states.len());
            for state in states {
                results.push(self.decide(state, questions, media)?);
            }
            Ok(results)
        }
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

    fn base_config(q: f64) -> BenefitConfig {
        BenefitConfig {
            remote_accuracy: RemoteAccuracy::Scalar(q),
            escalation_cost: 0.05,
            error_cost: 1.0,
            shrinkage: 50.0,
            explore: 0.0,
            explore_seed: Some(0),
            ledger_size: 4096,
            feedback_path: None,
            gate: None,
            fallback_threshold: 0.6,
            bound: Bound::Point,
        }
    }

    fn cascade_with<P, F>(
        primary: Arc<P>,
        fallback: Arc<F>,
        config: BenefitConfig,
    ) -> BenefitAwareCascadeBackend
    where
        P: Backend + 'static,
        F: Backend + 'static,
    {
        let primary: Arc<dyn Backend> = primary;
        let fallback: Arc<dyn Backend> = fallback;
        BenefitAwareCascadeBackend::new(primary, fallback, config).expect("valid benefit cascade")
    }

    fn noul(value: f64, confidence: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult {
            r#type: "noul".to_string(),
            noul: value,
            confidence,
        })
    }

    struct TempPath {
        path: PathBuf,
    }

    impl TempPath {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let id = COUNTER.fetch_add(1, TestOrdering::SeqCst);
            let dir = std::env::temp_dir().join(format!(
                "gsc-benefit-test-{}-{}-{}",
                std::process::id(),
                id,
                tag
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self {
                path: dir.join("feedback.jsonl"),
            }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            if let Some(parent) = self.path.parent() {
                let _ = fs::remove_dir_all(parent);
            }
        }
    }

    #[test]
    fn escalates_only_below_measured_threshold() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95), ("b", 0.70)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let mut config = base_config(0.9);
        config.escalation_cost = 0.2;
        config.error_cost = 1.0;
        let cascade = cascade_with(primary.clone(), fallback.clone(), config);
        assert_eq!(cascade.name(), "benefit-cascade[local->remote]");

        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(
            fallback.calls(),
            vec![("s".to_string(), vec!["b".to_string()])]
        );
        assert!((result.decisions["b"].confidence() - 0.99).abs() < 1e-12);
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(1)));
        assert_eq!(result.usage.get("reason"), Some(&Value::from("benefit")));
        assert!((cascade.threshold_for("a") - 0.8).abs() < 1e-12);
    }

    #[test]
    fn per_question_accuracy_and_default_mean() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.6), ("b", 0.6)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.9), ("b", 0.2)]));
        let mut per_question = IndexMap::new();
        per_question.insert("a".to_string(), 0.9);
        per_question.insert("b".to_string(), 0.2);
        let mut config = base_config(0.0);
        config.remote_accuracy = RemoteAccuracy::PerQuestion(per_question);
        config.escalation_cost = 0.0;
        let cascade = cascade_with(primary.clone(), fallback.clone(), config);

        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(
            fallback.calls(),
            vec![("s".to_string(), vec!["a".to_string()])]
        );
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(1)));
        assert!((cascade.remote_accuracy_for("c") - 0.55).abs() < 1e-12);
    }

    #[test]
    fn never_escalates_when_remote_is_not_better() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.99)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0)]));
        let mut config = base_config(0.4);
        config.escalation_cost = 0.05;
        let cascade = cascade_with(primary, fallback.clone(), config);
        let result = cascade
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("decide");
        assert!(fallback.calls().is_empty());
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(0)));
        assert!(result.usage.get("reason").is_none());
    }

    #[test]
    fn expected_gain_sign_matches_decision() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.5)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0)]));
        let mut config = base_config(0.9);
        config.escalation_cost = 0.1;
        config.error_cost = 0.0;
        let cascade = cascade_with(primary, fallback, config);
        assert!((cascade.expected_gain("a", 0.5) - 0.3).abs() < 1e-12);
        assert!((cascade.expected_gain("a", 0.85) + 0.05).abs() < 1e-12);
        assert!((cascade.threshold_for("a") - 0.8).abs() < 1e-12);
    }

    #[test]
    fn batch_uses_same_rule() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95), ("b", 0.40)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.0)]));
        let cascade = cascade_with(primary, fallback.clone(), base_config(0.9));
        let results = cascade
            .decide_many(
                &["s1".to_string(), "s2".to_string()],
                &questions(&["a", "b"]),
                &MediaInput::default(),
            )
            .expect("decide_many");
        assert_eq!(
            fallback.calls(),
            vec![
                ("s1".to_string(), vec!["b".to_string()]),
                ("s2".to_string(), vec!["b".to_string()])
            ]
        );
        assert_eq!(results[0].usage.get("escalated"), Some(&Value::from(1)));
        assert_eq!(results[1].usage.get("escalated"), Some(&Value::from(1)));
        assert!((results[0].decisions["a"].confidence() - 0.95).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_parameters() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.5)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.5)]));
        let check = |mutate: &dyn Fn(&mut BenefitConfig)| {
            let mut config = base_config(0.9);
            mutate(&mut config);
            match BenefitAwareCascadeBackend::new(primary.clone(), fallback.clone(), config) {
                Err(error) => error,
                Ok(_) => panic!("invalid config"),
            }
        };
        assert_eq!(
            check(&|config| config.remote_accuracy = RemoteAccuracy::Scalar(1.5)).code,
            ErrorCode::PolicyUnsupported
        );
        let empty_fallback =
            check(&|config| config.remote_accuracy = RemoteAccuracy::PerQuestion(IndexMap::new()));
        assert!(empty_fallback.message.contains("remote_accuracy"));
        let zero_q = check(&|config| config.remote_accuracy = RemoteAccuracy::Scalar(0.0));
        assert!(zero_q.message.contains("remote_accuracy must be > 0"));
        assert!(check(&|config| config.escalation_cost = -0.1)
            .message
            .contains("escalation_cost"));
        assert!(check(&|config| config.error_cost = -1.0)
            .message
            .contains("error_cost"));
        assert!(check(&|config| config.shrinkage = 0.0)
            .message
            .contains("feedback_shrinkage"));
        assert!(check(&|config| config.ledger_size = 0)
            .message
            .contains("ledger_size"));
        assert!(check(&|config| config.explore = 1.5)
            .message
            .contains("explore"));
        assert_eq!(
            check(&|config| config.fallback_threshold = 1.5).code,
            ErrorCode::PolicyUnsupported
        );
    }

    #[test]
    fn feedback_updates_q_only_for_escalated_answers() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95), ("b", 0.40)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.0), ("b", 0.99)]));
        let cascade = cascade_with(primary, fallback, base_config(0.9));
        assert!(cascade.capabilities().accepts_feedback);
        let result = cascade
            .decide("s", &questions(&["a", "b"]), &MediaInput::default())
            .expect("decide");
        assert!(cascade.example_counts().is_empty());

        let remote_decision = result.decisions["b"].clone();
        cascade
            .add_examples("b", std::slice::from_ref(&remote_decision), &[true])
            .expect("feedback b");
        let counts = cascade.example_counts();
        assert_eq!(counts.get("b"), Some(&1));
        assert_eq!(counts.len(), 1);
        let prior = 0.9;
        let weight = cascade.shrinkage;
        assert!(
            (cascade.remote_accuracy_for("b") - (prior * weight + 1.0) / (weight + 1.0)).abs()
                < 1e-12
        );
        // 本地回答的反馈不计入外部模型统计。
        cascade
            .add_examples("a", std::slice::from_ref(&result.decisions["a"]), &[false])
            .expect("feedback a");
        assert_eq!(cascade.example_counts().len(), 1);
        // 同一决策的重复反馈不重复计数。
        cascade
            .add_examples("b", std::slice::from_ref(&remote_decision), &[true])
            .expect("repeat feedback");
        assert_eq!(cascade.example_counts().get("b"), Some(&1));
        assert!((cascade.remote_accuracy_for("c") - 0.9).abs() < 1e-12);
    }

    #[test]
    fn feedback_can_stop_escalation() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.5)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let mut config = base_config(0.9);
        config.escalation_cost = 0.0;
        config.shrinkage = 1.0;
        let cascade = cascade_with(primary, fallback.clone(), config);
        let first = cascade
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("first");
        assert_eq!(first.usage.get("escalated"), Some(&Value::from(1)));
        let fallback_decision = fallback
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("fallback decision")
            .decisions["a"]
            .clone();
        cascade
            .add_examples("a", &[fallback_decision], &[false])
            .expect("feedback");
        assert!((cascade.remote_accuracy_for("a") - 0.45).abs() < 1e-12);
        let second = cascade
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("second");
        assert_eq!(second.usage.get("escalated"), Some(&Value::from(0)));
    }

    #[test]
    fn unmatched_feedback_leaves_ledger_untouched() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.4)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.5)]));
        let cascade = cascade_with(primary, fallback, base_config(0.9));
        let result = cascade
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("decide");
        let ledger_len = cascade
            .state
            .lock()
            .remote_log
            .get("a")
            .map(VecDeque::len)
            .unwrap_or(0);
        assert_eq!(ledger_len, 1);
        cascade
            .add_examples("a", &[noul(0.7, 0.7)], &[true])
            .expect("unmatched feedback");
        assert!(cascade.example_counts().is_empty());
        assert_eq!(
            cascade
                .state
                .lock()
                .remote_log
                .get("a")
                .map(VecDeque::len)
                .unwrap_or(0),
            1
        );
        cascade
            .add_examples("a", &[result.decisions["a"].clone()], &[true])
            .expect("matched feedback");
        assert_eq!(cascade.example_counts().get("a"), Some(&1));
        assert_eq!(
            cascade
                .state
                .lock()
                .remote_log
                .get("a")
                .map(VecDeque::len)
                .unwrap_or(0),
            0
        );
        let mismatch = cascade
            .add_examples("a", &[noul(0.5, 0.5)], &[])
            .expect_err("length mismatch");
        assert_eq!(mismatch.code, ErrorCode::RequestInvalid);
    }

    #[test]
    fn ledger_respects_configured_size() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.4)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let mut config = base_config(0.9);
        config.ledger_size = 1;
        let cascade = cascade_with(primary, fallback, config);
        for _ in 0..3 {
            cascade
                .decide("s", &questions(&["a"]), &MediaInput::default())
                .expect("decide");
        }
        let state = cascade.state.lock();
        assert_eq!(state.remote_log.get("a").map(VecDeque::len), Some(1));
    }

    #[test]
    fn exploration_off_by_default() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let cascade = cascade_with(primary, fallback, base_config(0.9));
        let info = cascade.benefit_info();
        assert_eq!(info["explore_rate"], json!(0.0));
        assert_eq!(info["explore_calls"], json!(0));
        assert_eq!(cascade.explore_calls(), 0);
    }

    #[test]
    fn exploration_escalates_and_weights_feedback_across_restart() {
        let temp = TempPath::new("explore");
        let mut chosen_seed = None;
        let mut chosen_cascade = None;
        let mut chosen_result = None;
        for seed in 0_u64..64 {
            let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
            let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
            let mut config = base_config(0.9);
            config.explore = 0.5;
            config.explore_seed = Some(seed);
            config.feedback_path = Some(temp.path().to_path_buf());
            let cascade = cascade_with(primary, fallback, config);
            // 策略不会升级 0.95 > 0.875；只有探索掷中才会升级。
            let result = cascade
                .decide("s", &questions(&["a"]), &MediaInput::default())
                .expect("decide");
            if result.usage.get("escalated") == Some(&Value::from(1)) {
                chosen_seed = Some(seed);
                chosen_cascade = Some(cascade);
                chosen_result = Some(result);
                break;
            }
        }
        let seed = chosen_seed.expect("some seed explores on first draw");
        let cascade = chosen_cascade.expect("cascade");
        let result = chosen_result.expect("result");
        assert_eq!(result.usage.get("reason"), Some(&Value::from("benefit")));
        assert_eq!(cascade.explore_calls(), 1);
        let decision = result.decisions["a"].clone();
        cascade
            .add_examples("a", std::slice::from_ref(&decision), &[true])
            .expect("feedback");
        let weight = 2.0_f64; // 1 / explore
        assert_eq!(cascade.example_counts().get("a"), Some(&1));
        assert!(
            (cascade.remote_accuracy_for("a") - (0.9 * 50.0 + weight) / (50.0 + weight)).abs()
                < 1e-12
        );
        let raw = fs::read_to_string(temp.path()).expect("feedback file");
        let row: Value = serde_json::from_str(raw.lines().next().expect("one row")).expect("json");
        assert_eq!(row["kind"], json!("benefit"));
        assert_eq!(row["v"], json!(1));
        assert!((row["propensity"].as_f64().expect("number") - 0.5).abs() < 1e-12);

        // 重启恢复计数与 IPS 权重，q 不回退到先验。
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let mut config = base_config(0.9);
        config.explore = 0.5;
        config.explore_seed = Some(seed);
        config.feedback_path = Some(temp.path().to_path_buf());
        let again = cascade_with(primary, fallback, config);
        assert_eq!(again.example_counts().get("a"), Some(&1));
        assert_eq!(again.feedback_restored(), 1);
        assert!((again.remote_accuracy_for("a") - cascade.remote_accuracy_for("a")).abs() < 1e-12);
        assert!(again.feedback_store().is_some());
    }

    #[test]
    fn exploration_is_seeded_for_same_sequence() {
        fn run() -> (usize, u64) {
            let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
            let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
            let mut config = base_config(0.9);
            config.explore = 0.5;
            config.explore_seed = Some(42);
            let cascade = cascade_with(primary, fallback.clone(), config);
            for _ in 0..100 {
                cascade
                    .decide("s", &questions(&["a"]), &MediaInput::default())
                    .expect("decide");
            }
            (fallback.calls().len(), cascade.explore_calls())
        }
        let first = run();
        let second = run();
        assert_eq!(first, second);
        assert!(first.1 > 0 && first.1 < 100, "unexpected {first:?}");
    }

    #[test]
    fn missing_modality_falls_back_for_whole_request() {
        let primary =
            Arc::new(StubBackend::new("local", &[("a", 0.95)]).with_modalities(&["text"]));
        let fallback = Arc::new(
            StubBackend::new("remote", &[("a", 0.99)]).with_modalities(&["text", "image"]),
        );
        let cascade = cascade_with(primary, fallback.clone(), base_config(0.9));
        let media = MediaInput {
            images: Some(vec![crate::backend::MediaItem::Text("img".to_string())]),
            videos: None,
            media_kwargs: None,
        };
        let result = cascade
            .decide("s", &questions(&["a"]), &media)
            .expect("decide");
        assert_eq!(fallback.calls().len(), 1);
        assert_eq!(result.usage.get("reason"), Some(&Value::from("modality")));
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(1)));
        let ledger_len = cascade
            .state
            .lock()
            .remote_log
            .get("a")
            .map(VecDeque::len)
            .unwrap_or(0);
        assert_eq!(ledger_len, 1);
    }

    #[test]
    fn untrained_primary_falls_back_with_reason() {
        let primary = Arc::new(
            StubBackend::new("local", &[("a", 0.95)])
                .untrained()
                .with_untrained_policy(Some("fallback")),
        );
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let cascade = cascade_with(primary, fallback.clone(), base_config(0.9));
        let result = cascade
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("fallback");
        assert_eq!(fallback.calls().len(), 1);
        assert_eq!(result.usage.get("reason"), Some(&Value::from("untrained")));
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(1)));
        let results = cascade
            .decide_many(
                &["s1".to_string()],
                &questions(&["a"]),
                &MediaInput::default(),
            )
            .expect("batch fallback");
        assert_eq!(
            results[0].usage.get("reason"),
            Some(&Value::from("untrained"))
        );

        // 未声明 fallback 策略时 UNTRAINED 必须传播（refuse 语义）。
        let refuse_primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]).untrained());
        let refuse_fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let refuse = cascade_with(refuse_primary, refuse_fallback.clone(), base_config(0.9));
        let error = refuse
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect_err("untrained propagates");
        assert_eq!(error.code, ErrorCode::UntrainedHeads);
        assert!(refuse_fallback.calls().is_empty());
    }

    #[test]
    fn benefit_info_surface_and_per_question_thresholds() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.4)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let mut per_question = IndexMap::new();
        per_question.insert("topic".to_string(), 0.8);
        per_question.insert("business".to_string(), 0.4);
        let mut config = base_config(0.0);
        config.remote_accuracy = RemoteAccuracy::PerQuestion(per_question);
        config.escalation_cost = 0.05;
        let cascade = cascade_with(primary, fallback, config);
        let result = cascade
            .decide("s", &questions(&["a"]), &MediaInput::default())
            .expect("decide");
        assert_eq!(result.usage.get("escalated"), Some(&Value::from(1)));
        let info = cascade.benefit_info();
        assert_eq!(info["policy"], json!("benefit"));
        assert_eq!(
            info["remote_accuracy"],
            json!({"topic": 0.8, "business": 0.4})
        );
        assert!((info["remote_accuracy_default"].as_f64().expect("num") - 0.6).abs() < 1e-12);
        assert!((info["escalation_cost"].as_f64().expect("num") - 0.05).abs() < 1e-12);
        assert!((info["error_cost"].as_f64().expect("num") - 1.0).abs() < 1e-12);
        assert!((info["feedback_shrinkage"].as_f64().expect("num") - 50.0).abs() < 1e-12);
        assert!((info["benefit_threshold"].as_f64().expect("num") - 0.575).abs() < 1e-12);
        assert!((info["benefit_thresholds"]["topic"].as_f64().expect("num") - 0.775).abs() < 1e-12);
        assert!(
            (info["benefit_thresholds"]["business"]
                .as_f64()
                .expect("num")
                - 0.375)
                .abs()
                < 1e-12
        );
        assert_eq!(info["benefit_feedback"], json!({}));
        assert_eq!(info["explore_rate"], json!(0.0));
        assert_eq!(info["explore_calls"], json!(0));
        assert!(cascade.feedback_store().is_none());

        let scalar_primary = Arc::new(StubBackend::new("local", &[("a", 0.5)]));
        let scalar_fallback = Arc::new(StubBackend::new("remote", &[("a", 0.5)]));
        let scalar = cascade_with(scalar_primary, scalar_fallback, base_config(0.86));
        let scalar_info = scalar.benefit_info();
        assert!((scalar_info["remote_accuracy"].as_f64().expect("num") - 0.86).abs() < 1e-12);
        assert_eq!(scalar_info["benefit_thresholds"], json!({}));
    }

    #[test]
    fn readiness_reports_degraded_when_fallback_not_ready() {
        struct UnreadyBackend;
        impl Backend for UnreadyBackend {
            fn name(&self) -> &str {
                "remote"
            }
            fn capabilities(&self) -> Capabilities {
                Capabilities {
                    modalities: BTreeSet::from([crate::backend::TEXT.to_string()]),
                    accepts_feedback: false,
                }
            }
            fn readiness(&self) -> Value {
                json!({"ready": false, "reason": "ConnectError"})
            }
            fn decide(
                &self,
                _state: &str,
                _questions: &IndexMap<String, QuestionSpec>,
                _media: &MediaInput,
            ) -> Result<BackendResult, GscDecisionError> {
                Err(GscDecisionError::backend_unavailable("remote", None))
            }
            fn decide_many(
                &self,
                _states: &[String],
                _questions: &IndexMap<String, QuestionSpec>,
                _media: &MediaInput,
            ) -> Result<Vec<BackendResult>, GscDecisionError> {
                Err(GscDecisionError::backend_unavailable("remote", None))
            }
        }
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
        let cascade = cascade_with(
            primary,
            Arc::new(StubBackend::new("remote", &[("a", 0.99)])),
            base_config(0.9),
        );
        let ready = cascade.readiness();
        assert_eq!(ready["ready"], json!(true));
        assert_eq!(ready["backend"], json!("benefit-cascade[local->remote]"));
        assert!(ready.get("degraded").is_none());

        struct ReadyPrimary;
        impl Backend for ReadyPrimary {
            fn name(&self) -> &str {
                "local"
            }
            fn capabilities(&self) -> Capabilities {
                Capabilities {
                    modalities: BTreeSet::from([crate::backend::TEXT.to_string()]),
                    accepts_feedback: false,
                }
            }
            fn readiness(&self) -> Value {
                json!({"ready": true})
            }
            fn decide(
                &self,
                _state: &str,
                _questions: &IndexMap<String, QuestionSpec>,
                _media: &MediaInput,
            ) -> Result<BackendResult, GscDecisionError> {
                Err(GscDecisionError::new(ErrorCode::Internal, "unused"))
            }
            fn decide_many(
                &self,
                _states: &[String],
                _questions: &IndexMap<String, QuestionSpec>,
                _media: &MediaInput,
            ) -> Result<Vec<BackendResult>, GscDecisionError> {
                Err(GscDecisionError::new(ErrorCode::Internal, "unused"))
            }
        }
        let degraded = cascade_with(
            Arc::new(ReadyPrimary),
            Arc::new(UnreadyBackend),
            base_config(0.9),
        );
        let report = degraded.readiness();
        assert_eq!(report["ready"], json!(true));
        assert_eq!(report["degraded"], json!(true));
        assert_eq!(report["fallback"]["reason"], json!("ConnectError"));
    }

    #[test]
    fn empty_batch_returns_empty() {
        let primary = Arc::new(StubBackend::new("local", &[("a", 0.95)]));
        let fallback = Arc::new(StubBackend::new("remote", &[("a", 0.99)]));
        let cascade = cascade_with(primary, fallback.clone(), base_config(0.9));
        let results = cascade
            .decide_many(&[], &questions(&["a"]), &MediaInput::default())
            .expect("empty batch");
        assert!(results.is_empty());
        assert!(fallback.calls().is_empty());
    }
}
