//! 问题路由器：把问题的指令文本匹配到已知问题（pack 目录）的规格。
//!
//! 模式：`off`（透传）、`exact`（归一化指令文本完全相等）、`embedding`
//! （指令嵌入余弦相似度不低于阈值）。回答仍按原始问题名返回（通过
//! `transfers` 重映射）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/question_router.py`（v1.16.4）。
//! 契约锚：REQ-ROUTER-MODES-1。

use indexmap::IndexMap;
use serde_json::Value;

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::{spec_to_dict, QuestionSpec};

/// 支持的路由模式。
pub const ROUTER_MODES: [&str; 3] = ["off", "exact", "embedding"];
/// embedding 相似度默认阈值。
pub const DEFAULT_THRESHOLD: f64 = 0.9;

/// 路由器配置（`DECISION_QUESTION_ROUTER` + 阈值）。
#[derive(Clone, Debug, PartialEq)]
pub struct RouterConfig {
    pub mode: String,
    pub threshold: f64,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            mode: "off".to_string(),
            threshold: DEFAULT_THRESHOLD,
        }
    }
}

impl RouterConfig {
    /// 构造并校验模式/阈值。
    pub fn new(mode: impl Into<String>, threshold: f64) -> Result<Self, GscDecisionError> {
        let mode = mode.into().trim().to_ascii_lowercase();
        if !ROUTER_MODES.contains(&mode.as_str()) {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("unknown question router mode: \"{mode}\""),
            ));
        }
        if !(0.0..=1.0).contains(&threshold) {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("router threshold must be in [0, 1], got {threshold}"),
            ));
        }
        Ok(Self { mode, threshold })
    }

    /// 关闭路由的默认配置。
    pub fn off() -> Self {
        Self::default()
    }
}

/// 归一化指令：小写，非 `[0-9a-zа-яё]` 字符转空格，压缩空白。
///
/// 逐字符判定（禁止正则）；等价于参考实现的
/// `" ".join(re.sub(r"[^0-9a-zа-яё]+", " ", text.lower()).split())`。
pub fn normalize_instructions(text: &str) -> String {
    let mapped: String = text
        .to_lowercase()
        .chars()
        .map(|ch| {
            if ch.is_ascii_digit()
                || ch.is_ascii_lowercase()
                || ('а'..='я').contains(&ch)
                || ch == 'ё'
            {
                ch
            } else {
                ' '
            }
        })
        .collect();
    mapped.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 问题规格键（类型 + options + levels + criteria 的有序表示）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CriteriaKey {
    None,
    List(Vec<String>),
    Map(Vec<(String, String)>),
}

/// [`spec_key`] 的返回类型；两个问题只有键相等时才允许路由。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpecKey {
    pub kind: String,
    pub options: Vec<String>,
    pub levels: Vec<String>,
    pub criteria: CriteriaKey,
}

/// 计算问题规格键，逐字对齐 `question_router.py::_spec_key`。
pub fn spec_key(spec: &QuestionSpec) -> SpecKey {
    // 通过 `spec_to_dict` 取统一形状（criteria 空集合映射为 None 语义）。
    let payload = spec_to_dict(spec);
    let kind = payload
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let options = payload
        .get("options")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let levels = payload
        .get("levels")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let criteria = match payload.get("criteria") {
        Some(Value::Object(map)) => {
            if map.is_empty() {
                CriteriaKey::None
            } else {
                let mut pairs: Vec<(String, String)> = map
                    .iter()
                    .map(|(key, value)| {
                        (
                            key.clone(),
                            value.as_str().map(str::to_string).unwrap_or_default(),
                        )
                    })
                    .collect();
                pairs.sort_by(|left, right| left.0.cmp(&right.0));
                CriteriaKey::Map(pairs)
            }
        }
        Some(Value::Array(items)) => {
            if items.is_empty() {
                CriteriaKey::None
            } else {
                CriteriaKey::List(
                    items
                        .iter()
                        .map(|item| item.as_str().map(str::to_string).unwrap_or_default())
                        .collect(),
                )
            }
        }
        _ => CriteriaKey::None,
    };
    SpecKey {
        kind,
        options,
        levels,
        criteria,
    }
}

fn spec_instructions(spec: &QuestionSpec) -> &str {
    match spec {
        QuestionSpec::Noul { instructions, .. }
        | QuestionSpec::Choice { instructions, .. }
        | QuestionSpec::Score { instructions, .. } => instructions,
    }
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut left_sq = 0.0_f64;
    let mut right_sq = 0.0_f64;
    for (a, b) in left.iter().zip(right.iter()) {
        let a = f64::from(*a);
        let b = f64::from(*b);
        dot += a * b;
        left_sq += a * a;
        right_sq += b * b;
    }
    let norm = left_sq.sqrt() * right_sq.sqrt();
    if norm == 0.0 {
        0.0
    } else {
        dot / norm
    }
}

/// 路由问题：返回 `(routed, transfers)`，`transfers` 为 `{原始名: 已知名}`。
///
/// 模式/阈值非法或编码回调失败返回类型化错误；`mode=off` 或目录为空时透传。
pub fn route_questions(
    questions: &IndexMap<String, QuestionSpec>,
    catalog: &IndexMap<String, QuestionSpec>,
    mode: &str,
    threshold: f64,
    encode: Option<&dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>>,
) -> Result<(IndexMap<String, QuestionSpec>, IndexMap<String, String>), GscDecisionError> {
    if !ROUTER_MODES.contains(&mode) {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!("unknown question router mode: \"{mode}\""),
        ));
    }
    if !(0.0..=1.0).contains(&threshold) {
        return Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!("router threshold must be in [0, 1], got {threshold}"),
        ));
    }
    if mode == "off" || catalog.is_empty() {
        let mut routed = IndexMap::with_capacity(questions.len());
        for (name, spec) in questions {
            routed.insert(name.clone(), spec.clone());
        }
        return Ok((routed, IndexMap::new()));
    }

    let mut normalized: IndexMap<String, String> = IndexMap::new();
    for (name, spec) in catalog {
        let text = normalize_instructions(spec_instructions(spec));
        if !text.is_empty() {
            normalized.insert(name.clone(), text);
        }
    }

    let mut vectors: Option<Vec<Vec<f32>>> = None;
    let mut catalog_vectors: Option<Vec<Vec<f32>>> = None;
    if mode == "embedding" {
        if let Some(encoder) = encode {
            let texts: Vec<String> = questions
                .values()
                .map(|spec| spec_instructions(spec).to_string())
                .collect();
            let catalog_texts: Vec<String> = normalized
                .keys()
                .map(|name| spec_instructions(&catalog[name]).to_string())
                .collect();
            vectors = Some(encoder(&texts)?);
            catalog_vectors = Some(encoder(&catalog_texts)?);
        }
    }

    let incoming: Vec<(&String, &QuestionSpec)> = questions.iter().collect();
    let mut routed: IndexMap<String, QuestionSpec> = IndexMap::new();
    let mut transfers: IndexMap<String, String> = IndexMap::new();

    for (index, (name, spec)) in incoming.iter().enumerate() {
        if catalog.contains_key(*name) {
            routed.insert((*name).clone(), (*spec).clone());
            continue;
        }
        let mut target: Option<String> = None;
        if mode == "exact" {
            let key = normalize_instructions(spec_instructions(spec));
            for (candidate, text) in &normalized {
                if text == &key && spec_key(&catalog[candidate]) == spec_key(spec) {
                    target = Some(candidate.clone());
                    break;
                }
            }
        } else if mode == "embedding" {
            if let (Some(current_vectors), Some(catalog_vecs)) =
                (vectors.as_ref(), catalog_vectors.as_ref())
            {
                if !current_vectors.is_empty() && !catalog_vecs.is_empty() {
                    let mut best_score = -1.0_f64;
                    for (catalog_index, (candidate, _text)) in normalized.iter().enumerate() {
                        if spec_key(&catalog[candidate]) != spec_key(spec) {
                            continue;
                        }
                        let left = current_vectors.get(index).ok_or_else(|| {
                            GscDecisionError::new(
                                ErrorCode::Internal,
                                "router encoder returned fewer vectors than questions",
                            )
                        })?;
                        let right = catalog_vecs.get(catalog_index).ok_or_else(|| {
                            GscDecisionError::new(
                                ErrorCode::Internal,
                                "router encoder returned fewer vectors than catalog",
                            )
                        })?;
                        let score = cosine(left, right);
                        if score > best_score {
                            best_score = score;
                            target = Some(candidate.clone());
                        }
                    }
                    if best_score < threshold {
                        target = None;
                    }
                }
            }
        }
        let Some(target_name) = target else {
            routed.insert((*name).clone(), (*spec).clone());
            continue;
        };
        if questions.contains_key(&target_name) {
            // 目标名被客户端显式请求：不覆盖其回答。
            routed.insert((*name).clone(), (*spec).clone());
            continue;
        }
        transfers.insert((*name).clone(), target_name.clone());
        routed.insert(target_name.clone(), catalog[&target_name].clone());
    }

    Ok((routed, transfers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorCode;

    fn noul(text: &str) -> QuestionSpec {
        QuestionSpec::Noul {
            instructions: text.to_string(),
            criteria: None,
        }
    }

    #[test]
    fn normalize_instructions_lowercases_strips_punctuation_and_cyrillic() {
        assert_eq!(normalize_instructions("  Is it URGENT?!  "), "is it urgent");
        assert_eq!(
            normalize_instructions("Срочно ли это? Ёлка!"),
            "срочно ли это ёлка"
        );
        assert_eq!(normalize_instructions("???"), "");
    }

    #[test]
    fn spec_key_distinguishes_shape_and_sorted_criteria() {
        let left = QuestionSpec::Choice {
            instructions: "?".to_string(),
            options: vec!["a".to_string(), "b".to_string()],
            criteria: Some(IndexMap::from([
                ("b".to_string(), "two".to_string()),
                ("a".to_string(), "one".to_string()),
            ])),
        };
        let right = QuestionSpec::Choice {
            instructions: "other".to_string(),
            options: vec!["a".to_string(), "b".to_string()],
            criteria: Some(IndexMap::from([
                ("a".to_string(), "one".to_string()),
                ("b".to_string(), "two".to_string()),
            ])),
        };
        assert_eq!(spec_key(&left), spec_key(&right));
        let different = QuestionSpec::Choice {
            instructions: "?".to_string(),
            options: vec!["b".to_string(), "a".to_string()],
            criteria: None,
        };
        assert_ne!(spec_key(&left), spec_key(&different));
    }

    #[test]
    fn route_off_and_empty_catalog_passthrough() {
        let questions = IndexMap::from([("q".to_string(), noul("Is it?"))]);
        let catalog = IndexMap::from([("known".to_string(), noul("Is it?"))]);
        let (routed, transfers) =
            route_questions(&questions, &catalog, "off", 0.9, None).expect("off");
        assert_eq!(routed, questions);
        assert!(transfers.is_empty());
        let empty: IndexMap<String, QuestionSpec> = IndexMap::new();
        let (routed, transfers) =
            route_questions(&questions, &empty, "exact", 0.9, None).expect("empty");
        assert_eq!(routed, questions);
        assert!(transfers.is_empty());
    }

    #[test]
    fn route_exact_transfers_and_protects_explicit_target() {
        let questions = IndexMap::from([
            ("para".to_string(), noul("  Is IT urgent?? ")),
            ("other".to_string(), noul("something else")),
        ]);
        let catalog = IndexMap::from([("known".to_string(), noul("is it urgent"))]);
        let (routed, transfers) =
            route_questions(&questions, &catalog, "exact", 0.9, None).expect("exact");
        assert_eq!(transfers.get("para").map(String::as_str), Some("known"));
        assert!(routed.contains_key("known"));
        assert!(routed.contains_key("other"));
        assert!(!routed.contains_key("para"));

        let explicit = IndexMap::from([
            ("known".to_string(), noul("is it urgent")),
            ("para".to_string(), noul("is it urgent")),
        ]);
        let (routed, transfers) =
            route_questions(&explicit, &catalog, "exact", 0.9, None).expect("explicit");
        assert!(transfers.is_empty());
        assert_eq!(routed.len(), 2);
    }

    #[test]
    fn route_embedding_threshold_and_invalid_arguments() {
        let questions = IndexMap::from([("para".to_string(), noul("is it urgent?"))]);
        let catalog = IndexMap::from([
            ("known".to_string(), noul("is it urgent")),
            ("far".to_string(), noul("completely separate")),
        ]);
        let encode = |texts: &[String]| -> Result<Vec<Vec<f32>>, GscDecisionError> {
            Ok(texts
                .iter()
                .map(|text| {
                    if text.to_lowercase().contains("urgent") {
                        vec![1.0_f32, 0.0]
                    } else if text.to_lowercase().contains("separate") {
                        vec![0.0_f32, 1.0]
                    } else {
                        vec![0.6_f32, 0.8]
                    }
                })
                .collect())
        };
        let encode_ref: &dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> = &encode;
        let (_, transfers) =
            route_questions(&questions, &catalog, "embedding", 0.9, Some(encode_ref))
                .expect("embedding");
        assert_eq!(transfers.get("para").map(String::as_str), Some("known"));

        let (_, _unused_transfers) =
            route_questions(&questions, &catalog, "embedding", 0.99, Some(encode_ref))
                .expect("embedding high threshold");
        // same vector still 1.0; orthogonal rejected but known wins; use catalog without known
        let far_catalog = IndexMap::from([("far".to_string(), noul("completely separate"))]);
        let (routed, transfers) =
            route_questions(&questions, &far_catalog, "embedding", 0.9, Some(encode_ref))
                .expect("embedding reject");
        assert!(transfers.is_empty());
        assert!(routed.contains_key("para"));

        let error =
            route_questions(&questions, &catalog, "bogus", 0.9, None).expect_err("invalid mode");
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(route_questions(&questions, &catalog, "exact", 1.5, None).is_err());
    }
}
