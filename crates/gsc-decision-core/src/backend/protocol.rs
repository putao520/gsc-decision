//! Jev/SystemOne 协议转换器（无 pydantic）：内部决策结果 <-> 协议字典，
//! 内部问题规格 -> 外部请求体。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/protocol.py`（v1.16.4）。
//! 契约锚：REQ-CASCADE-HTTP-3（协议部分）。

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::QuestionSpec;
use crate::schema::{
    confidence_max, confidence_noul, normalize_probabilities, validate_noul, ChoiceResult,
    DecisionResult, NoulResult, ScoreResult,
};

fn invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

fn python_repr(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(Value::String(text)) => format!("'{text}'"),
        Some(other) => other.to_string(),
    }
}

/// 内部决策结果 -> 协议答案（`noul` 使用键 `probability`）。
pub fn result_to_answer(result: &DecisionResult) -> Value {
    let mut answer = Map::new();
    match result {
        DecisionResult::Noul(noul) => {
            answer.insert("type".to_string(), Value::String("noul".to_string()));
            answer.insert("probability".to_string(), Value::from(noul.noul));
            answer.insert("confidence".to_string(), Value::from(noul.confidence));
        }
        DecisionResult::Choice(choice) => {
            answer.insert("type".to_string(), Value::String("choice".to_string()));
            answer.insert("choice".to_string(), Value::String(choice.choice.clone()));
            answer.insert("confidence".to_string(), Value::from(choice.confidence));
            let mut probabilities = Map::new();
            for (key, value) in &choice.probabilities {
                probabilities.insert(key.clone(), Value::from(*value));
            }
            answer.insert("probabilities".to_string(), Value::Object(probabilities));
        }
        DecisionResult::Score(score) => {
            answer.insert("type".to_string(), Value::String("score".to_string()));
            answer.insert("score".to_string(), Value::from(score.score));
            answer.insert("confidence".to_string(), Value::from(score.confidence));
            let mut probabilities = Map::new();
            for (key, value) in &score.probabilities {
                probabilities.insert(key.clone(), Value::from(*value));
            }
            answer.insert("probabilities".to_string(), Value::Object(probabilities));
            answer.insert(
                "legend".to_string(),
                Value::Array(score.legend.iter().cloned().map(Value::String).collect()),
            );
        }
    }
    Value::Object(answer)
}

/// 有限数解析：拒绝布尔、非有限值与不可解析字符串（对应 `_number`）。
fn number(value: &Value, field: &str) -> Result<f64, GscDecisionError> {
    let parsed = match value {
        Value::Bool(_) => return Err(invalid(format!("{field} must be a finite number"))),
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| invalid(format!("{field} must be a finite number")))?,
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .map_err(|_| invalid(format!("{field} must be a finite number")))?,
        _ => return Err(invalid(format!("{field} must be a finite number"))),
    };
    if !parsed.is_finite() {
        return Err(invalid(format!("{field} must be finite")));
    }
    Ok(parsed)
}

/// `[0, 1]` 范围内的有限数（对应 `_unit`）。
fn unit(value: &Value, field: &str) -> Result<f64, GscDecisionError> {
    let parsed = number(value, field)?;
    if !(0.0..=1.0).contains(&parsed) {
        return Err(invalid(format!("{field} must be in [0.0, 1.0]")));
    }
    Ok(parsed)
}

/// 概率对象解析并归一化（对应 `_probabilities`）。
fn probabilities(value: Option<&Value>) -> Result<IndexMap<String, f64>, GscDecisionError> {
    let object = match value {
        Some(Value::Object(object)) => object,
        _ => return Err(invalid("probabilities must be an object")),
    };
    let mut weights = IndexMap::with_capacity(object.len());
    for (key, raw) in object {
        let parsed = number(raw, &format!("probability for '{key}'"))?;
        weights.insert(key.clone(), parsed);
    }
    normalize_probabilities(&weights).map_err(|error| invalid(error.to_string()))
}

/// 协议答案 -> 内部类型化决策结果（对不可信响应做范围/类型校验）。
pub fn answer_to_result(answer: &Value) -> Result<DecisionResult, GscDecisionError> {
    let object = answer
        .as_object()
        .ok_or_else(|| invalid("answer must be an object"))?;
    let kind = object.get("type").and_then(Value::as_str);
    match kind {
        Some("noul") => {
            let raw = match object.get("probability") {
                Some(value) => value,
                None => match object.get("noul") {
                    Some(value) => value,
                    None => return Err(invalid("noul answer requires 'probability'")),
                },
            };
            if raw.is_null() {
                return Err(invalid("noul answer requires 'probability'"));
            }
            let parsed = number(raw, "probability")?;
            let noul = validate_noul(parsed).map_err(|error| invalid(error.to_string()))?;
            let confidence = match object.get("confidence") {
                None | Some(Value::Null) => confidence_noul(noul),
                Some(value) => unit(value, "confidence")?,
            };
            Ok(DecisionResult::Noul(NoulResult {
                r#type: "noul".to_string(),
                noul,
                confidence,
            }))
        }
        Some("choice") => {
            let choice = object
                .get("choice")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("choice must be a string"))?
                .to_string();
            let parsed_probabilities = probabilities(object.get("probabilities"))?;
            if !parsed_probabilities.contains_key(&choice) {
                return Err(invalid("choice must be one of probability keys"));
            }
            let confidence = match object.get("confidence") {
                None | Some(Value::Null) => confidence_max(&parsed_probabilities)
                    .map_err(|error| invalid(error.to_string()))?,
                Some(value) => unit(value, "confidence")?,
            };
            Ok(DecisionResult::Choice(ChoiceResult {
                r#type: "choice".to_string(),
                choice,
                probabilities: parsed_probabilities,
                confidence,
            }))
        }
        Some("score") => {
            let score = match object.get("score") {
                Some(value) => number(value, "score")?,
                None => return Err(invalid("score must be a finite number")),
            };
            let parsed_probabilities = probabilities(object.get("probabilities"))?;
            let legend = match object.get("legend") {
                Some(Value::Array(items)) => {
                    let mut legend = Vec::with_capacity(items.len());
                    for item in items {
                        match item {
                            Value::String(text) => legend.push(text.clone()),
                            _ => return Err(invalid("legend must be a list of strings")),
                        }
                    }
                    legend
                }
                _ => return Err(invalid("legend must be a list of strings")),
            };
            if legend.len() != parsed_probabilities.len() {
                return Err(invalid("legend length must match probabilities"));
            }
            let max_score = legend.len() as f64 - 1.0;
            if !(0.0..=max_score).contains(&score) {
                return Err(invalid("score must be within legend range"));
            }
            let confidence = match object.get("confidence") {
                None | Some(Value::Null) => confidence_max(&parsed_probabilities)
                    .map_err(|error| invalid(error.to_string()))?,
                Some(value) => unit(value, "confidence")?,
            };
            Ok(DecisionResult::Score(ScoreResult {
                r#type: "score".to_string(),
                score,
                probabilities: parsed_probabilities,
                confidence,
                legend,
            }))
        }
        _ => Err(invalid(format!(
            "unsupported answer type: {}",
            python_repr(object.get("type"))
        ))),
    }
}

/// 内部问题规格 -> SystemOne 外部请求体（空 criteria 省略）。
pub fn spec_to_request(spec: &QuestionSpec) -> Value {
    let mut request = Map::new();
    match spec {
        QuestionSpec::Noul {
            instructions,
            criteria,
        } => {
            request.insert("type".to_string(), Value::String("noul".to_string()));
            request.insert(
                "instructions".to_string(),
                Value::String(instructions.clone()),
            );
            if let Some([true_desc, false_desc]) = criteria {
                request.insert(
                    "criteria".to_string(),
                    Value::Array(vec![
                        Value::String(true_desc.clone()),
                        Value::String(false_desc.clone()),
                    ]),
                );
            }
        }
        QuestionSpec::Choice {
            instructions,
            options,
            criteria,
        } => {
            request.insert("type".to_string(), Value::String("choice".to_string()));
            request.insert(
                "instructions".to_string(),
                Value::String(instructions.clone()),
            );
            request.insert(
                "options".to_string(),
                Value::Array(options.iter().cloned().map(Value::String).collect()),
            );
            if let Some(criteria) = criteria.as_ref().filter(|map| !map.is_empty()) {
                let mut mapping = Map::new();
                for (option, description) in criteria {
                    mapping.insert(option.clone(), Value::String(description.clone()));
                }
                request.insert("criteria".to_string(), Value::Object(mapping));
            }
        }
        QuestionSpec::Score {
            instructions,
            levels,
            criteria,
        } => {
            request.insert("type".to_string(), Value::String("score".to_string()));
            request.insert(
                "instructions".to_string(),
                Value::String(instructions.clone()),
            );
            request.insert(
                "levels".to_string(),
                Value::Array(levels.iter().cloned().map(Value::String).collect()),
            );
            if let Some(criteria) = criteria.as_ref().filter(|items| !items.is_empty()) {
                request.insert(
                    "criteria".to_string(),
                    Value::Array(criteria.iter().cloned().map(Value::String).collect()),
                );
            }
        }
    }
    Value::Object(request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_results() -> Vec<DecisionResult> {
        let mut choices = IndexMap::new();
        choices.insert("a".to_string(), 0.7);
        choices.insert("b".to_string(), 0.3);
        let mut levels = IndexMap::new();
        levels.insert("low".to_string(), 0.5);
        levels.insert("high".to_string(), 0.5);
        vec![
            DecisionResult::Noul(NoulResult {
                r#type: "noul".to_string(),
                noul: 0.8,
                confidence: 0.6,
            }),
            DecisionResult::Choice(ChoiceResult {
                r#type: "choice".to_string(),
                choice: "a".to_string(),
                probabilities: choices,
                confidence: 0.7,
            }),
            DecisionResult::Score(ScoreResult {
                r#type: "score".to_string(),
                score: 1.0,
                probabilities: levels,
                confidence: 0.5,
                legend: vec!["low".to_string(), "high".to_string()],
            }),
        ]
    }

    #[test]
    fn result_to_answer_roundtrip_all_types() {
        for result in sample_results() {
            let answer = result_to_answer(&result);
            let parsed = answer_to_result(&answer).expect("roundtrip parses");
            assert_eq!(parsed, result);
        }
    }

    #[test]
    fn answer_to_result_derives_confidence_for_noul() {
        let parsed =
            answer_to_result(&json!({"type": "noul", "probability": 0.9})).expect("noul parses");
        match parsed {
            DecisionResult::Noul(noul) => {
                assert!((noul.confidence - 0.8).abs() < 1e-12);
                assert!((noul.noul - 0.9).abs() < 1e-12);
            }
            _ => panic!("expected noul"),
        }
    }

    #[test]
    fn spec_to_request_omits_empty_criteria() {
        let noul = QuestionSpec::Noul {
            instructions: "?".to_string(),
            criteria: None,
        };
        assert!(spec_to_request(&noul).get("criteria").is_none());
        let choice = QuestionSpec::Choice {
            instructions: "?".to_string(),
            options: vec!["a".to_string(), "b".to_string()],
            criteria: None,
        };
        let request = spec_to_request(&choice);
        assert_eq!(request["options"], json!(["a", "b"]));
        assert!(request.get("criteria").is_none());
    }

    #[test]
    fn answer_to_result_rejects_bad_probabilities_and_types() {
        assert!(answer_to_result(&json!({"type": "unknown"})).is_err());
        assert!(answer_to_result(&json!({"type": "noul", "probability": true})).is_err());
        let bad = json!({
            "type": "choice",
            "choice": "a",
            "probabilities": {"a": 0.2, "b": 0.3}
        });
        // normalize_probabilities accepts positive sums; verify normalization happened.
        let parsed = answer_to_result(&bad).expect("normalized");
        match parsed {
            DecisionResult::Choice(choice) => {
                assert!((choice.probabilities["a"] - 0.4).abs() < 1e-12);
                assert!((choice.probabilities["b"] - 0.6).abs() < 1e-12);
            }
            _ => panic!("expected choice"),
        }
    }

    #[test]
    fn answer_to_result_rejects_score_legend_and_range() {
        assert!(answer_to_result(&json!({
            "type": "score",
            "score": 0.5,
            "probabilities": {"low": 0.5, "high": 0.5},
            "legend": ["low"]
        }))
        .is_err());
        assert!(answer_to_result(&json!({
            "type": "score",
            "score": 3.0,
            "probabilities": {"low": 0.5, "high": 0.5},
            "legend": ["low", "high"]
        }))
        .is_err());
        assert!(answer_to_result(&json!({
            "type": "score",
            "score": 1.0,
            "probabilities": {"low": 0.5, "high": 0.5},
            "legend": ["low", "high"]
        }))
        .is_ok());
    }
}
