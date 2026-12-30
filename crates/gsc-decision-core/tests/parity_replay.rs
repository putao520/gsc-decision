#![allow(clippy::result_large_err)]
//! Golden 对拍回放（任务 5.1，REQ-COMPAT-GOLDEN-1 / REQ-COMPAT-ERRORS-2 / REQ-COMPAT-PACK-3）。
//!
//! 读取 `scripts/parity/golden/cases.json`，按 `kind` 调用 core 公开 API 回放，
//! 与 Python 参考实现生成的期望输出递归比较（键集合精确，浮点容差 1e-5，
//! 整数/字符串/布尔精确）。未知 `kind`/`op`/`mode` 一律 panic，不静默跳过。

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use gsc_decision_core::backend::cascade::CascadeBackend;
use gsc_decision_core::backend::conformal_cascade::ConformalCascadeBackend;
use gsc_decision_core::backend::protocol::{answer_to_result, result_to_answer, spec_to_request};
use gsc_decision_core::backend::usage::strip_server_usage;
use gsc_decision_core::backend::{Backend, BackendResult, Capabilities, MediaInput, MediaItem};
use gsc_decision_core::benefit;
use gsc_decision_core::config::{DecisionConfig, DecisionLimits, EncoderBackendChoice};
use gsc_decision_core::conformal;
use gsc_decision_core::encoder::{HashStateEncoder, StateEncoder};
use gsc_decision_core::error::GscDecisionError;
use gsc_decision_core::heads::{ChoiceHead, DecisionHeads, Head, NoulHead, ScoreHead};
use gsc_decision_core::pack;
use gsc_decision_core::question::{
    build_option_prompt, build_prompt, questions_signature, spec_from_dict, template_signature,
    QuestionSpec,
};
use gsc_decision_core::risk::{fit_logistic, ErrorRiskModel, FEATURE_NAMES};
use gsc_decision_core::schema::DecisionResult;
use gsc_decision_core::service::policy::{validate_cost_budget, validate_policy, Policy};
use gsc_decision_core::service::{DecisionEngine, DecisionService, FeedbackExample, ServiceParams};
use gsc_decision_core::store::feedback::{
    check_record, decision_to_record, predicted_probability, record_to_decision,
};
use gsc_decision_core::train;

const FLOAT_TOLERANCE: f64 = 1e-5;

struct Outcome {
    value: Value,
    is_err: bool,
    err_code: Option<String>,
    err_extra: Option<Map<String, Value>>,
    err_message: String,
    checkpoint_dir: Option<String>,
}

impl Outcome {
    fn ok(value: Value) -> Self {
        Self {
            value,
            is_err: false,
            err_code: None,
            err_extra: None,
            err_message: String::new(),
            checkpoint_dir: None,
        }
    }

    fn err_parts(code: Option<String>, extra: Option<Map<String, Value>>, message: String) -> Self {
        Self {
            value: Value::Null,
            is_err: true,
            err_code: code,
            err_extra: extra,
            err_message: message,
            checkpoint_dir: None,
        }
    }

    fn from_gsc(res: Result<Value, GscDecisionError>) -> Self {
        match res {
            Ok(value) => Self::ok(value),
            Err(e) => Self::err_parts(Some(e.code.code_str().to_string()), e.extra, e.message),
        }
    }

    fn with_checkpoint_dir(mut self, dir: &Path) -> Self {
        self.checkpoint_dir = Some(dir.to_string_lossy().into_owned());
        self
    }
}

fn assert_json_eq(actual: &Value, expected: &Value, tol: f64, path: &str) {
    match expected {
        Value::Null | Value::Bool(_) | Value::String(_) => {
            assert_eq!(actual, expected, "value mismatch at {path}");
        }
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                assert_eq!(actual, expected, "integer mismatch at {path}");
            } else {
                let a = actual
                    .as_f64()
                    .unwrap_or_else(|| panic!("expected float at {path}, got {actual}"));
                let e = expected.as_f64().expect("expected number");
                assert!(
                    (a - e).abs() <= tol,
                    "float mismatch at {path}: actual={a}, expected={e}, tol={tol}"
                );
            }
        }
        Value::Array(items) => {
            let arr = actual
                .as_array()
                .unwrap_or_else(|| panic!("expected array at {path}, got {actual}"));
            assert_eq!(arr.len(), items.len(), "array length mismatch at {path}");
            for (i, item) in items.iter().enumerate() {
                assert_json_eq(&arr[i], item, tol, &format!("{path}[{i}]"));
            }
        }
        Value::Object(map) => {
            let obj = actual
                .as_object()
                .unwrap_or_else(|| panic!("expected object at {path}, got {actual}"));
            assert_eq!(
                obj.len(),
                map.len(),
                "object key count mismatch at {path}: actual keys {:?}, expected keys {:?}",
                obj.keys().collect::<Vec<_>>(),
                map.keys().collect::<Vec<_>>()
            );
            for (k, v) in map {
                let child = obj
                    .get(k)
                    .unwrap_or_else(|| panic!("missing key {path}.{k}"));
                assert_json_eq(child, v, tol, &format!("{path}.{k}"));
            }
        }
    }
}

fn f32_vec(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("expected f32 array")
        .iter()
        .map(|v| v.as_f64().expect("numeric array element") as f32)
        .collect()
}

fn f64_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("expected f64 array")
        .iter()
        .map(|v| v.as_f64().expect("numeric array element"))
        .collect()
}

fn parse_questions(value: &Value) -> IndexMap<String, QuestionSpec> {
    let mut out = IndexMap::new();
    for (name, raw) in value.as_object().expect("specs object") {
        let spec = spec_from_dict(raw).expect("valid golden question spec");
        out.insert(name.clone(), spec);
    }
    out
}

fn decisions_to_json(map: &IndexMap<String, DecisionResult>) -> Value {
    let mut obj = Map::new();
    for (name, decision) in map {
        obj.insert(
            name.clone(),
            serde_json::to_value(decision).expect("serialize DecisionResult"),
        );
    }
    Value::Object(obj)
}

fn usage_to_json(map: &IndexMap<String, Value>) -> Value {
    Value::Object(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
}

fn head_dim(spec: &QuestionSpec, w: &Value) -> usize {
    let weight_len = w["weight"].as_array().expect("head weight array").len();
    let k = match spec {
        QuestionSpec::Noul { .. } => 1,
        QuestionSpec::Choice { options, .. } => options.len(),
        QuestionSpec::Score { levels, .. } => levels.len(),
    };
    weight_len / k
}

fn single_head_from_weights(spec: &QuestionSpec, w: &Value) -> Head {
    let weight = f32_vec(&w["weight"]);
    let temperature = w["temperature"].as_f64().expect("golden temperature");
    match spec {
        QuestionSpec::Noul { .. } => {
            let bias = w["bias"].as_f64().expect("noul scalar bias") as f32;
            Head::Noul(NoulHead {
                weight,
                bias,
                temperature,
            })
        }
        QuestionSpec::Choice { options, .. } => Head::Choice(ChoiceHead {
            weight,
            bias: f32_vec(&w["bias"]),
            options: options.clone(),
            temperature,
        }),
        QuestionSpec::Score { levels, .. } => Head::Score(ScoreHead {
            weight,
            bias: f32_vec(&w["bias"]),
            levels: levels.clone(),
            temperature,
        }),
    }
}

fn build_heads(questions: &IndexMap<String, QuestionSpec>, weights: &Value) -> DecisionHeads {
    let mut heads = IndexMap::new();
    let mut dim = None;
    for (name, spec) in questions {
        let w = &weights[name];
        dim.get_or_insert_with(|| head_dim(spec, w));
        heads.insert(name.clone(), single_head_from_weights(spec, w));
    }
    DecisionHeads {
        dim: dim.expect("non-empty golden questions"),
        choice_head: "linear".to_string(),
        questions: questions.clone(),
        heads,
    }
}

fn save_direct_checkpoint(heads: &DecisionHeads, dir: &Path) -> PathBuf {
    let signature = questions_signature(&heads.questions);
    let path = dir.join(format!("{signature}.pt"));
    heads
        .save_checkpoint(&path)
        .expect("save deterministic checkpoint");
    path
}

fn hash_engine_config(checkpoint_dir: &Path, untrained: &str) -> DecisionConfig {
    DecisionConfig::default()
        .with_checkpoint_dir(checkpoint_dir.to_string_lossy().into_owned())
        .with_encoder_backend(EncoderBackendChoice::Hash)
        .with_feature_dim(64)
        .with_untrained(untrained)
        .with_warmup(false)
}

struct MockBackend {
    name: String,
    modalities: BTreeSet<String>,
    decisions: IndexMap<String, DecisionResult>,
    usage: IndexMap<String, Value>,
    untrained_error: bool,
    untrained_policy: Option<String>,
}

impl MockBackend {
    fn from_input(value: &Value) -> Self {
        let mut decisions = IndexMap::new();
        if let Some(obj) = value["decisions"].as_object() {
            for (k, v) in obj {
                decisions.insert(
                    k.clone(),
                    serde_json::from_value::<DecisionResult>(v.clone())
                        .expect("mock decision result"),
                );
            }
        }
        let mut usage = IndexMap::new();
        if let Some(obj) = value["usage"].as_object() {
            for (k, v) in obj {
                usage.insert(k.clone(), v.clone());
            }
        }
        Self {
            name: value["name"].as_str().expect("mock name").to_string(),
            modalities: value["modalities"]
                .as_array()
                .expect("modalities array")
                .iter()
                .map(|m| m.as_str().expect("modality string").to_string())
                .collect(),
            decisions,
            usage,
            untrained_error: value["untrained_error"].as_bool().unwrap_or(false),
            untrained_policy: value["untrained_policy"].as_str().map(str::to_string),
        }
    }

    fn filtered_decisions(
        &self,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> IndexMap<String, DecisionResult> {
        let mut out = IndexMap::new();
        for name in questions.keys() {
            if let Some(d) = self.decisions.get(name) {
                out.insert(name.clone(), d.clone());
            }
        }
        out
    }
}

impl Backend for MockBackend {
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
        json!({"ready": true})
    }

    fn decide(
        &self,
        _state: &str,
        questions: &IndexMap<String, QuestionSpec>,
        _media: &MediaInput,
    ) -> Result<BackendResult, GscDecisionError> {
        if self.untrained_error {
            return Err(GscDecisionError::untrained_heads("mock_sig", None));
        }
        Ok(BackendResult::new(
            self.filtered_decisions(questions),
            self.usage.clone(),
        ))
    }

    fn decide_many(
        &self,
        states: &[String],
        questions: &IndexMap<String, QuestionSpec>,
        media: &MediaInput,
    ) -> Result<Vec<BackendResult>, GscDecisionError> {
        states
            .iter()
            .map(|state| self.decide(state, questions, media))
            .collect()
    }

    fn untrained_policy(&self) -> Option<&str> {
        self.untrained_policy.as_deref()
    }
}

fn backend_result_json(result: &BackendResult) -> Value {
    json!({
        "decisions": decisions_to_json(&result.decisions),
        "usage": usage_to_json(&result.usage),
    })
}

fn run_prompt_signature(input: &Value) -> Outcome {
    let state = input["state"].as_str().expect("state string");
    let questions = parse_questions(&input["specs"]);
    let mut prompts = Map::new();
    let mut dicts = Map::new();
    for (name, spec) in &questions {
        prompts.insert(name.clone(), Value::String(build_prompt(state, spec)));
        dicts.insert(
            name.clone(),
            gsc_decision_core::question::spec_to_dict(spec),
        );
    }
    let option_prompt = match input.get("option_query") {
        Some(Value::Object(q)) => {
            let qname = q["question"].as_str().expect("option_query.question");
            let option = q["option"].as_str().expect("option_query.option");
            let spec = questions.get(qname).expect("option_query question exists");
            match build_option_prompt(spec, option) {
                Ok(p) => Value::String(p),
                Err(e) => return Outcome::from_gsc(Err(e)),
            }
        }
        _ => Value::Null,
    };
    Outcome::ok(json!({
        "prompts": prompts,
        "spec_to_dict": dicts,
        "signature": questions_signature(&questions),
        "template_signature": template_signature(&questions),
        "option_prompt": option_prompt,
    }))
}

fn run_hash_encode(input: &Value) -> Outcome {
    let dim = input["dim"].as_u64().expect("dim") as usize;
    let texts: Vec<String> = input["texts"]
        .as_array()
        .expect("texts array")
        .iter()
        .map(|t| t.as_str().expect("text string").to_string())
        .collect();
    let encoder = HashStateEncoder::new(dim);
    match encoder.encode(&texts) {
        Ok(rows) => Outcome::ok(json!({"features": rows, "feature_dim": encoder.feature_dim()})),
        Err(e) => Outcome::from_gsc(Err(e)),
    }
}

fn run_decide(input: &Value) -> Outcome {
    let state = input["state"].as_str().expect("state string");
    let questions = parse_questions(&input["specs"]);
    let mode = input["mode"].as_str().expect("decide mode");
    match mode {
        "heads" => {
            let heads = build_heads(&questions, &input["weights"]);
            let encoder = HashStateEncoder::new(heads.dim);
            let prompts: Vec<String> = questions.values().map(|s| build_prompt(state, s)).collect();
            let features = match encoder.encode(&prompts) {
                Ok(rows) => rows,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            match heads.evaluate(&features) {
                Ok(dec) => Outcome::ok(json!({"decisions": decisions_to_json(&dec)})),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "service_checkpoint" => {
            let tmp = tempfile::tempdir().expect("tempdir");
            let heads = build_heads(&questions, &input["weights"]);
            save_direct_checkpoint(&heads, tmp.path());
            let service = match DecisionService::new(ServiceParams {
                dim: 64,
                checkpoint_dir: Some(tmp.path().to_path_buf()),
                ..ServiceParams::default()
            }) {
                Ok(s) => s,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            match service.decide(state, &questions, &MediaInput::default()) {
                Ok(dec) => Outcome::ok(json!({"decisions": decisions_to_json(&dec)})),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "engine_checkpoint" => {
            let tmp = tempfile::tempdir().expect("tempdir");
            let heads = build_heads(&questions, &input["weights"]);
            save_direct_checkpoint(&heads, tmp.path());
            let cfg = hash_engine_config(tmp.path(), "allow");
            let engine = match DecisionEngine::new(cfg) {
                Ok(e) => e,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let policy: Option<Policy> = match input.get("policy") {
                Some(Value::Null) | None => None,
                Some(raw) => Some(serde_json::from_value(raw.clone()).expect("valid policy")),
            };
            match engine.decide(state, &questions, &MediaInput::default(), policy.as_ref()) {
                Ok(resp) => {
                    assert_eq!(
                        resp.usage
                            .get("latency_ms")
                            .and_then(Value::as_f64)
                            .map(|v| v.is_finite() && v >= 0.0),
                        Some(true),
                        "latency_ms must be a finite non-negative number (format check)"
                    );
                    Outcome::ok(json!({
                        "decisions": decisions_to_json(&resp.decisions),
                        "usage_trained": resp.usage.get("trained").cloned().unwrap_or(Value::Null),
                        "usage_questions": resp.usage.get("questions").cloned().unwrap_or(Value::Null),
                        "usage_route": resp.usage.get("route").cloned().unwrap_or(Value::Null),
                        "usage_cost_units": resp.usage.get("cost_units").cloned().unwrap_or(Value::Null),
                        "usage_cost_usd": resp.usage.get("cost_usd").cloned().unwrap_or(Value::Null),
                        "abstained": resp.abstained,
                        "abstentions": serde_json::to_value(&resp.abstentions).expect("abstentions json"),
                    }))
                }
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        other => panic!("unknown decide mode: {other}"),
    }
}

fn run_decide_many(input: &Value) -> Outcome {
    let states: Vec<String> = input["states"]
        .as_array()
        .expect("states array")
        .iter()
        .map(|s| s.as_str().expect("state string").to_string())
        .collect();
    let questions = parse_questions(&input["specs"]);
    let tmp = tempfile::tempdir().expect("tempdir");
    let heads = build_heads(&questions, &input["weights"]);
    save_direct_checkpoint(&heads, tmp.path());
    let use_engine = input["use_engine"].as_bool().expect("use_engine bool");
    if use_engine {
        let engine = match DecisionEngine::new(hash_engine_config(tmp.path(), "allow")) {
            Ok(e) => e,
            Err(e) => return Outcome::from_gsc(Err(e)),
        };
        match engine.decide_many(&states, &questions, None) {
            Ok(resps) => {
                let mut rows = Vec::new();
                for r in &resps {
                    assert_eq!(
                        r.usage.get("trained").and_then(Value::as_bool),
                        Some(true),
                        "checkpoint-loaded engine must report trained=true"
                    );
                    rows.push(decisions_to_json(&r.decisions));
                }
                Outcome::ok(json!({"results": rows}))
            }
            Err(e) => Outcome::from_gsc(Err(e)),
        }
    } else {
        let service = match DecisionService::new(ServiceParams {
            dim: 64,
            checkpoint_dir: Some(tmp.path().to_path_buf()),
            ..ServiceParams::default()
        }) {
            Ok(s) => s,
            Err(e) => return Outcome::from_gsc(Err(e)),
        };
        match service.decide_many(&states, &questions) {
            Ok(rows) => {
                let mapped: Vec<Value> = rows.iter().map(decisions_to_json).collect();
                Outcome::ok(json!({"results": mapped}))
            }
            Err(e) => Outcome::from_gsc(Err(e)),
        }
    }
}

fn run_protocol(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("protocol op");
    match op {
        "result_to_answer" => {
            let result: DecisionResult = match serde_json::from_value(input["value"].clone()) {
                Ok(r) => r,
                Err(e) => return Outcome::err_parts(None, None, e.to_string()),
            };
            Outcome::ok(result_to_answer(&result))
        }
        "answer_to_result" => match answer_to_result(&input["value"]) {
            Ok(r) => Outcome::ok(serde_json::to_value(&r).expect("result json")),
            Err(e) => Outcome::from_gsc(Err(e)),
        },
        "spec_to_request" => match spec_from_dict(&input["value"]) {
            Ok(spec) => Outcome::ok(spec_to_request(&spec)),
            Err(e) => Outcome::from_gsc(Err(e)),
        },
        "strip_server_usage" => {
            let obj = input["value"].as_object();
            Outcome::ok(
                strip_server_usage(obj)
                    .map(Value::Object)
                    .unwrap_or(Value::Null),
            )
        }
        other => panic!("unknown protocol op: {other}"),
    }
}

fn media_from_input(input: &Value) -> MediaInput {
    let images: Vec<MediaItem> = input["images"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|v| MediaItem::Text(v.as_str().expect("image ref string").to_string()))
                .collect()
        })
        .unwrap_or_default();
    MediaInput {
        images: if images.is_empty() {
            None
        } else {
            Some(images)
        },
        ..MediaInput::default()
    }
}

fn run_cascade(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("cascade op");
    match op {
        "threshold_decide" => {
            let primary = Arc::new(MockBackend::from_input(&input["primary"]));
            let fallback = Arc::new(MockBackend::from_input(&input["fallback"]));
            let threshold = input["threshold"].as_f64().expect("threshold");
            let cb = match CascadeBackend::new(primary, fallback, threshold) {
                Ok(c) => c,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let questions = parse_questions(&input["specs"]);
            let state = input["state"].as_str().expect("state string");
            let media = media_from_input(input);
            match cb.decide(state, &questions, &media) {
                Ok(r) => Outcome::ok(backend_result_json(&r)),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "threshold_decide_many" => {
            let primary = Arc::new(MockBackend::from_input(&input["primary"]));
            let fallback = Arc::new(MockBackend::from_input(&input["fallback"]));
            let threshold = input["threshold"].as_f64().expect("threshold");
            let cb = match CascadeBackend::new(primary, fallback, threshold) {
                Ok(c) => c,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let questions = parse_questions(&input["specs"]);
            let states: Vec<String> = input["states"]
                .as_array()
                .expect("states array")
                .iter()
                .map(|s| s.as_str().expect("state string").to_string())
                .collect();
            let media = media_from_input(input);
            match cb.decide_many(&states, &questions, &media) {
                Ok(list) => {
                    Outcome::ok(Value::Array(list.iter().map(backend_result_json).collect()))
                }
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "benefit_policy" => {
            let q = input["q"].as_f64().expect("q");
            let c = input["c"].as_f64().expect("c");
            let d = input["d"].as_f64().expect("d");
            let confidence = input["confidence"].as_f64().expect("confidence");
            let threshold = benefit::threshold_for(q, c, d);
            let gain = benefit::expected_gain(q, confidence, c, d);
            let escalate = benefit::should_escalate(gain);
            let propensity = input["propensity"].as_f64().expect("propensity");
            let explore_weight = match benefit::explore_weight(propensity) {
                Ok(w) => w,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let shrink = benefit::shrink_accuracy(
                input["prior"].as_f64().expect("prior"),
                input["weight"].as_f64().expect("weight"),
                input["weight_sum"].as_f64().expect("weight_sum"),
                input["weighted_correct"]
                    .as_f64()
                    .expect("weighted_correct"),
            );
            Outcome::ok(json!({
                "threshold": threshold,
                "gain": gain,
                "explore_weight": explore_weight,
                "shrink_accuracy": shrink,
                "escalate": escalate,
            }))
        }
        "conformal_escalate" => {
            let weights = f64_vec(&input["risk_model"]["weights"]);
            let bias = input["risk_model"]["bias"].as_f64().expect("risk bias");
            let feature_names: Vec<String> =
                FEATURE_NAMES.iter().map(|s| (*s).to_string()).collect();
            let model = ErrorRiskModel::new(weights, bias, feature_names, None);
            let decision: DecisionResult = match serde_json::from_value(input["decision"].clone()) {
                Ok(d) => d,
                Err(e) => return Outcome::err_parts(None, None, e.to_string()),
            };
            let predict_error = model.predict_error(&decision);
            let primary = Arc::new(MockBackend::from_input(&json!({
                "name": "local", "modalities": ["text"], "decisions": {}, "usage": {}
            })));
            let fallback = Arc::new(MockBackend::from_input(&json!({
                "name": "remote", "modalities": ["text"], "decisions": {}, "usage": {}
            })));
            let fb_thr = input["fallback_threshold"]
                .as_f64()
                .expect("fallback_threshold");
            let cb = match ConformalCascadeBackend::new(
                primary,
                fallback,
                Arc::new(model),
                &input["certificate"],
                fb_thr,
            ) {
                Ok(c) => c,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let question = input["question"].as_str().expect("question");
            Outcome::ok(json!({
                "escalate": cb.escalate(question, &decision),
                "gate_rejected": cb.gate_rejected(),
                "predict_error": predict_error,
            }))
        }
        other => panic!("unknown cascade op: {other}"),
    }
}

fn run_feedback(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("feedback op");
    match op {
        "check_record" => {
            let expected_kind = input["expected_kind"].as_str().expect("expected_kind");
            match check_record(&input["record"], expected_kind) {
                Ok(map) => Outcome::ok(Value::Object(map)),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "decision_to_record" => {
            let d: DecisionResult = match serde_json::from_value(input["decision"].clone()) {
                Ok(d) => d,
                Err(e) => return Outcome::err_parts(None, None, e.to_string()),
            };
            Outcome::ok(decision_to_record(&d))
        }
        "record_to_decision" => match record_to_decision(&input["record"]) {
            Ok(d) => Outcome::ok(serde_json::to_value(&d).expect("decision json")),
            Err(e) => Outcome::from_gsc(Err(e)),
        },
        "predicted_probability" => {
            let d: DecisionResult = match serde_json::from_value(input["decision"].clone()) {
                Ok(d) => d,
                Err(e) => return Outcome::err_parts(None, None, e.to_string()),
            };
            Outcome::ok(json!(predicted_probability(&d)))
        }
        "benefit_fingerprint" => {
            let d: DecisionResult = match serde_json::from_value(input["decision"].clone()) {
                Ok(d) => d,
                Err(e) => return Outcome::err_parts(None, None, e.to_string()),
            };
            let (kind, value, confidence) = benefit::decision_fingerprint(&d);
            // Rust `decision_fingerprint` 把 noul/score 数值预格式化为 Python repr 字符串，
            // 回放时按 kind 还原成参考实现元组中的数值标量再与 golden 比较。
            let value_json = if kind == "choice" {
                Value::String(value)
            } else {
                json!(value.parse::<f64>().expect("numeric fingerprint value"))
            };
            Outcome::ok(json!([kind, value_json, confidence]))
        }
        other => panic!("unknown feedback op: {other}"),
    }
}

fn run_pack(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("pack op");
    match op {
        "parse_source" => {
            let raw = input["value"].as_str().expect("source string");
            match pack::parse_source(raw) {
                Ok(ps) => Outcome::ok(json!({"repo": ps.repo, "revision": ps.revision})),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "canonical_payload" => {
            let bytes = pack::canonical_payload(&input["manifest"]);
            Outcome::ok(json!({"canonical_hex": hex::encode(bytes)}))
        }
        "sign_manifest" => {
            let seed_hex = input["private_seed_hex"].as_str().expect("seed hex");
            let sk = match pack::parse_private_key(seed_hex) {
                Ok(k) => k,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let signed = match pack::sign_manifest(&input["manifest"], &sk) {
                Ok(v) => v,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let pk =
                match pack::parse_public_key(input["public_key_b64"].as_str().expect("pubkey b64"))
                {
                    Ok(k) => k,
                    Err(e) => return Outcome::from_gsc(Err(e)),
                };
            let kid = pack::key_id(&pk);
            let mut keyring = BTreeMap::new();
            keyring.insert(kid.clone(), pk);
            match pack::verify_manifest_signature(&signed, Some(&keyring), true) {
                Ok(verified) => Outcome::ok(json!({
                    "signed": signed,
                    "verified_key_id": verified,
                    "key_id": kid,
                })),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "verify_manifest_files" => {
            let tmp = tempfile::tempdir().expect("tempdir");
            let root = tmp.path();
            let manifest_text =
                serde_json::to_string_pretty(&input["manifest"]).expect("manifest json");
            if let Err(e) = fs::write(root.join("manifest.json"), manifest_text) {
                return Outcome::err_parts(None, None, e.to_string());
            }
            for (rel, content) in input["files"].as_object().expect("files map") {
                let bytes = match base64::engine::general_purpose::STANDARD
                    .decode(content.as_str().expect("b64 string"))
                {
                    Ok(b) => b,
                    Err(e) => return Outcome::err_parts(None, None, e.to_string()),
                };
                let path = root.join(rel);
                if let Some(parent) = path.parent() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        return Outcome::err_parts(None, None, e.to_string());
                    }
                }
                if let Err(e) = fs::write(&path, bytes) {
                    return Outcome::err_parts(None, None, e.to_string());
                }
            }
            let require_sig = input["require_signature"]
                .as_bool()
                .expect("require_signature");
            match pack::verify_manifest(root, require_sig) {
                Ok(m) => Outcome::ok(json!({
                    "schema_version": m.schema_version,
                    "pack_names": m.pack_names(),
                })),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "reference_checkpoint" => {
            let rel_path = Path::new(input["path"].as_str().expect("checkpoint path"));
            let path = if rel_path.is_absolute() {
                rel_path.to_path_buf()
            } else {
                Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path)
            };
            let heads = match DecisionHeads::load_checkpoint(&path, None) {
                Ok(h) => h,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let mut rows = Vec::new();
            for name in heads.questions.keys() {
                rows.push(f32_vec(&input["features"][name]));
            }
            match heads.evaluate(&rows) {
                Ok(dec) => Outcome::ok(json!({
                    "dim": heads.dim,
                    "choice_head": heads.choice_head,
                    "decisions": decisions_to_json(&dec),
                })),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        other => panic!("unknown pack op: {other}"),
    }
}

fn run_train_calibrate(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("train_calibrate op");
    match op {
        "temperature" => {
            let spec = match spec_from_dict(&input["spec"]) {
                Ok(s) => s,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let head = single_head_from_weights(&spec, &input["head"]);
            let features: Vec<Vec<f32>> = input["features"]
                .as_array()
                .expect("features array")
                .iter()
                .map(f32_vec)
                .collect();
            let labels = input["labels"].as_array().expect("labels array");
            match train::fit_temperature(&head, &spec, &features, labels) {
                Ok(t) => Outcome::ok(json!({"temperature": t})),
                Err(e) => Outcome::from_gsc(Err(e)),
            }
        }
        "accept_calibration" => {
            let before = gsc_decision_core::train::QuestionMetrics {
                n: 0,
                accuracy: 0.0,
                ece: input["before"]["ece"].as_f64().expect("before ece"),
                brier: input["before"]["brier"].as_f64().expect("before brier"),
            };
            let after = gsc_decision_core::train::QuestionMetrics {
                n: 0,
                accuracy: 0.0,
                ece: input["after"]["ece"].as_f64().expect("after ece"),
                brier: input["after"]["brier"].as_f64().expect("after brier"),
            };
            Outcome::ok(json!({"accept": train::accept_calibration(&before, &after)}))
        }
        "risk_fit" => {
            let rows: Vec<[f64; 6]> = input["features"]
                .as_array()
                .expect("feature rows")
                .iter()
                .map(|row| {
                    let arr = f64_vec(row);
                    let mut fixed = [0.0_f64; 6];
                    fixed.copy_from_slice(&arr);
                    fixed
                })
                .collect();
            let labels = f64_vec(&input["labels"]);
            let c = input["c"].as_f64().expect("C");
            let max_iter = input["max_iter"].as_u64().expect("max_iter") as usize;
            let tol = input["tol"].as_f64().expect("tol");
            let (weights, bias) = fit_logistic(&rows, &labels, c, max_iter, tol);
            Outcome::ok(json!({"weights": weights, "bias": bias}))
        }
        "min_certifiable_n" => {
            let alpha = input["alpha"].as_f64().expect("alpha");
            let delta = input["delta"].as_f64().expect("delta");
            match conformal::min_certifiable_n(alpha, delta) {
                Ok(n) => Outcome::ok(json!({"n": n})),
                Err(e) => Outcome::err_parts(None, None, e.to_string()),
            }
        }
        "clopper_pearson_upper" => {
            let errors = input["errors"].as_u64().expect("errors") as usize;
            let total = input["total"].as_u64().expect("total") as usize;
            let delta = input["delta"].as_f64().expect("delta");
            match conformal::clopper_pearson_upper(errors, total, delta) {
                Ok(u) => Outcome::ok(json!({"upper": u})),
                Err(e) => Outcome::err_parts(None, None, e.to_string()),
            }
        }
        other => panic!("unknown train_calibrate op: {other}"),
    }
}

fn run_error(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("error op");
    match op {
        "untrained_heads_engine" => {
            let tmp = tempfile::tempdir().expect("tempdir");
            let engine = match DecisionEngine::new(hash_engine_config(tmp.path(), "refuse")) {
                Ok(e) => e,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let questions = parse_questions(&input["specs"]);
            let state = input["state"].as_str().expect("state string");
            let res = engine.decide(state, &questions, &MediaInput::default(), None);
            Outcome::from_gsc(res.map(|_| Value::Null)).with_checkpoint_dir(tmp.path())
        }
        "modality_not_supported_engine" => {
            let tmp = tempfile::tempdir().expect("tempdir");
            let engine = match DecisionEngine::new(hash_engine_config(tmp.path(), "allow")) {
                Ok(e) => e,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let questions = parse_questions(&input["specs"]);
            let state = input["state"].as_str().expect("state string");
            let media = MediaInput {
                images: Some(vec![MediaItem::Text("input.png".to_string())]),
                ..MediaInput::default()
            };
            Outcome::from_gsc(
                engine
                    .decide(state, &questions, &media, None)
                    .map(|_| Value::Null),
            )
        }
        "validate_policy" => {
            let policy: Policy = match serde_json::from_value(input["policy"].clone()) {
                Ok(p) => p,
                Err(e) => {
                    return Outcome::err_parts(
                        Some("REQUEST_INVALID".to_string()),
                        None,
                        e.to_string(),
                    )
                }
            };
            Outcome::from_gsc(
                validate_policy(&policy, &DecisionLimits::default()).map(|()| Value::Null),
            )
        }
        "validate_cost_budget" => {
            let policy: Policy = serde_json::from_value(input["policy"].clone()).expect("policy");
            let billable_model = input["billable_model"].as_str();
            let priced = input["priced"].as_bool().expect("priced");
            Outcome::from_gsc(
                validate_cost_budget(Some(&policy), billable_model, priced).map(|()| Value::Null),
            )
        }
        "feedback_unsupported_engine" => {
            let tmp = tempfile::tempdir().expect("tempdir");
            let engine = match DecisionEngine::new(hash_engine_config(tmp.path(), "allow")) {
                Ok(e) => e,
                Err(e) => return Outcome::from_gsc(Err(e)),
            };
            let decision: DecisionResult = match serde_json::from_value(input["decision"].clone()) {
                Ok(d) => d,
                Err(e) => return Outcome::err_parts(None, None, e.to_string()),
            };
            let example = FeedbackExample {
                question: "yesno".to_string(),
                decision,
                correct: false,
            };
            Outcome::from_gsc(engine.feedback(&[example]))
        }
        "validate_certificate" => match conformal::validate_certificate(&input["certificate"]) {
            Ok(()) => Outcome::ok(Value::Bool(true)),
            Err(e) => Outcome::err_parts(None, None, e.to_string()),
        },
        "pack_parse_source_invalid" => {
            let raw = input["value"].as_str().expect("value string");
            Outcome::from_gsc(pack::parse_source(raw).map(|ps| json!({"repo": ps.repo})))
        }
        "feedback_check_record_invalid" => {
            Outcome::from_gsc(check_record(&input["record"], "").map(Value::Object))
        }
        "question_spec_invalid" => Outcome::from_gsc(
            spec_from_dict(&input["value"]).map(|s| gsc_decision_core::question::spec_to_dict(&s)),
        ),
        "protocol_answer_invalid" => Outcome::from_gsc(
            answer_to_result(&input["value"])
                .map(|d| serde_json::to_value(d).unwrap_or(Value::Null)),
        ),
        other => panic!("unknown error op: {other}"),
    }
}

fn run_case(kind: &str, input: &Value) -> Outcome {
    match kind {
        "prompt_signature" => run_prompt_signature(input),
        "hash_encode" => run_hash_encode(input),
        "decide" => run_decide(input),
        "decide_many" => run_decide_many(input),
        "protocol" => run_protocol(input),
        "cascade" => run_cascade(input),
        "feedback" => run_feedback(input),
        "pack" => run_pack(input),
        "train_calibrate" => run_train_calibrate(input),
        "error" => run_error(input),
        other => panic!("unknown golden kind: {other}"),
    }
}

#[test]
fn parity_golden_replay_matches_python_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/parity/golden/cases.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read golden file {}: {e}", path.display()));
    let doc: Value = serde_json::from_str(&text).expect("golden cases.json must be valid JSON");
    assert_eq!(
        doc["schema_version"],
        json!(1),
        "golden schema_version must be 1"
    );
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(
        cases.len() >= 30,
        "golden coverage requires >= 30 cases, got {}",
        cases.len()
    );

    let mut passed = 0usize;
    for case in cases {
        let id = case["id"].as_str().expect("case id string");
        let kind = case["kind"].as_str().expect("case kind string");
        assert!(case["req_ref"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(case["test_ref"].as_str().is_some_and(|s| !s.is_empty()));
        let outcome = run_case(kind, &case["input"]);
        if let Some(err_spec) = case["expected"].get("err") {
            assert!(
                outcome.is_err,
                "case {id}: expected error {:?}, got ok {}",
                err_spec, outcome.value
            );
            if let Some(code) = err_spec["code"].as_str() {
                assert_eq!(
                    outcome.err_code.as_deref(),
                    Some(code),
                    "case {id}: error code mismatch; message={}",
                    outcome.err_message
                );
            }
            if let Some(extra) = err_spec["extra"].as_object() {
                let actual_extra = outcome.err_extra.as_ref().unwrap_or_else(|| {
                    panic!(
                        "case {id}: expected error extra {extra:?}, got none ({})",
                        outcome.err_message
                    )
                });
                for (key, expected_val) in extra {
                    let actual_val = actual_extra
                        .get(key)
                        .unwrap_or_else(|| panic!("case {id}: missing error extra key {key}"));
                    if expected_val.as_str() == Some("<CHECKPOINT_DIR>") {
                        let expected_dir = outcome
                            .checkpoint_dir
                            .as_deref()
                            .expect("checkpoint_dir available for placeholder");
                        assert_eq!(
                            actual_val.as_str(),
                            Some(expected_dir),
                            "case {id}: checkpoint_dir extra mismatch"
                        );
                    } else {
                        assert_json_eq(
                            actual_val,
                            expected_val,
                            FLOAT_TOLERANCE,
                            &format!("{id}.error.extra.{key}"),
                        );
                    }
                }
            }
        } else {
            let expected_ok = &case["expected"]["ok"];
            assert!(
                !outcome.is_err,
                "case {id} ({kind}) failed unexpectedly: code={:?}, message={}",
                outcome.err_code, outcome.err_message
            );
            assert_json_eq(&outcome.value, expected_ok, FLOAT_TOLERANCE, id);
        }
        passed += 1;
    }
    println!("parity_replay: {passed} golden cases asserted and passed (tol={FLOAT_TOLERANCE})");
}
