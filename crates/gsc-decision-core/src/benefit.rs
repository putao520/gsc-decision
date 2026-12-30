//! benefit 级联策略的纯函数与配置校验（REQ-BENEFIT-POLICY-1、
//! REQ-BENEFIT-FEEDBACK-2、REQ-BENEFIT-EXPLORE-3）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/backends/benefit.py`（v1.16.4）。
//! 本波次只落纯函数、常量与配置校验；`BenefitAwareCascadeBackend` 状态机
//! 含 ledger、反馈匹配、探索 RNG 与信息快照组装。

use std::fs;
use std::path::Path;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::schema::DecisionResult;

/// 默认升级成本 `C`（参考实现 `DEFAULT_ESCALATION_COST`）。
pub const DEFAULT_ESCALATION_COST: f64 = 0.05;
/// 默认错误成本 `D`（参考实现 `DEFAULT_ERROR_COST`）。
pub const DEFAULT_ERROR_COST: f64 = 1.0;
/// 默认先验 `q` 的伪观测权重 `W`（参考实现 `DEFAULT_FEEDBACK_SHRINKAGE`）。
pub const DEFAULT_FEEDBACK_SHRINKAGE: f64 = 50.0;
/// 每个问题 escalation ledger 的默认容量（参考实现 `DEFAULT_LEDGER_SIZE`）。
pub const DEFAULT_LEDGER_SIZE: usize = 4096;
/// IPS 探索权重上限（参考实现 `EXPLORE_WEIGHT_CAP`）。
pub const EXPLORE_WEIGHT_CAP: f64 = 20.0;

/// 外部模型精度 `q`：单值或按问题映射（`remote_accuracy` 配置）。
#[derive(Clone, Debug, PartialEq)]
pub enum RemoteAccuracy {
    /// 全局单一精度 `q`。
    Scalar(f64),
    /// 按问题名的精度映射；未列出的问题使用均值（参考实现
    /// `default_remote_accuracy = sum(values) / len(values)`）。
    PerQuestion(IndexMap<String, f64>),
}

impl RemoteAccuracy {
    /// 配置默认 `q`：标量本身，或按问题映射的算术均值。
    ///
    /// 空映射与参考实现构造校验一致报错（`remote_accuracy dict must not be empty`）。
    pub fn default_accuracy(&self) -> Result<f64, GscDecisionError> {
        match self {
            RemoteAccuracy::Scalar(value) => Ok(*value),
            RemoteAccuracy::PerQuestion(per_question) => {
                if per_question.is_empty() {
                    return Err(config_error("remote_accuracy dict must not be empty"));
                }
                let sum = per_question
                    .values()
                    .fold(0.0_f64, |accumulator, value| accumulator + value);
                Ok(sum / per_question.len() as f64)
            }
        }
    }

    /// 某问题的 `q`：映射命中取映射值，否则退回默认 `q`（参考实现
    /// `remote_accuracy_for` 的 `get(question, default_remote_accuracy)`）。
    pub fn accuracy_for(&self, question: &str) -> Result<f64, GscDecisionError> {
        match self {
            RemoteAccuracy::Scalar(value) => Ok(*value),
            RemoteAccuracy::PerQuestion(per_question) => match per_question.get(question) {
                Some(value) => Ok(*value),
                None => self.default_accuracy(),
            },
        }
    }
}

/// benefit 级联的数值参数（不含 `q` 与反馈存储路径）。
#[derive(Clone, Debug, PartialEq)]
pub struct BenefitParams {
    pub escalation_cost: f64,
    pub error_cost: f64,
    pub feedback_shrinkage: f64,
    pub ledger_size: usize,
    pub explore: f64,
}

impl Default for BenefitParams {
    fn default() -> Self {
        Self {
            escalation_cost: DEFAULT_ESCALATION_COST,
            error_cost: DEFAULT_ERROR_COST,
            feedback_shrinkage: DEFAULT_FEEDBACK_SHRINKAGE,
            ledger_size: DEFAULT_LEDGER_SIZE,
            explore: 0.0,
        }
    }
}

impl BenefitParams {
    /// 校验参数与 `remote_accuracy`（等价于 [`validate_benefit_params`]）。
    pub fn validate(&self, remote_accuracy: &RemoteAccuracy) -> Result<(), GscDecisionError> {
        validate_benefit_params(self, remote_accuracy)
    }
}

fn config_error(message: impl Into<String>) -> GscDecisionError {
    // benefit 参数属于级联策略配置，配置非法在启动阶段 fail-closed。
    GscDecisionError::new(ErrorCode::PolicyUnsupported, message)
}

/// 升级阈值：`p < q - C / (1 + D)` 时升级有利（REQ-BENEFIT-POLICY-1-AC04）。
///
/// `q` 为外部模型精度，`c` 为升级成本 `C`，`d` 为错误成本 `D`。
pub fn threshold_for(q: f64, c: f64, d: f64) -> f64 {
    q - c / (1.0 + d)
}

/// 升级的期望收益（以“正确回答 = 1”为单位）：`(q - confidence) - C / (1 + D)`。
///
/// 正值表示值得付外部调用的费用；参考实现 `expected_gain`。
pub fn expected_gain(q: f64, confidence: f64, c: f64, d: f64) -> f64 {
    (q - confidence) - c / (1.0 + d)
}

/// 升级判定：期望收益严格大于 0（参考实现 `_escalate` 的 `> 0.0`）。
pub fn should_escalate(gain: f64) -> bool {
    gain > 0.0
}

/// 先验 `q` 的贝叶斯收缩：`(prior * weight + weighted_correct) / (weight + sum_w)`。
///
/// `total = weight + weight_sum <= 0` 时返回 `prior`（参考实现
/// `shrink_accuracy`；同一公式用于普通计数与 IPS 权重）。
pub fn shrink_accuracy(prior: f64, weight: f64, weight_sum: f64, weighted_correct: f64) -> f64 {
    let total = weight + weight_sum;
    if total <= 0.0 {
        prior
    } else {
        (prior * weight + weighted_correct) / total
    }
}

/// IPS 观测权重：`min(1 / propensity, EXPLORE_WEIGHT_CAP)`。
///
/// 策略升级的 `propensity = 1.0` → 权重 1；探索升级权重 `1 / epsilon` 并封顶
/// `20.0`。`propensity` 必须在 `(0, 1]` 且有限，否则报错（参考实现
/// `explore_weight`；REQ-BENEFIT-FEEDBACK-2-AC01）。
pub fn explore_weight(propensity: f64) -> Result<f64, GscDecisionError> {
    if !propensity.is_finite() || propensity <= 0.0 || propensity > 1.0 {
        return Err(config_error(format!(
            "propensity must be in (0, 1], got {}",
            python_float_repr(propensity)
        )));
    }
    Ok((1.0 / propensity).min(EXPLORE_WEIGHT_CAP))
}

/// 决策指纹：`(type, choice | round(value, 6), round(confidence, 6))`。
///
/// 反馈只匹配外部升级 ledger 中的指纹：noul/score 的数值按参考实现
/// `round(x, 6)`（十进制 half-even，基于 binary64 精确值）取 6 位小数并按
/// Python `str(float)` 文本化；choice 原样取选项名。
pub fn decision_fingerprint(decision: &DecisionResult) -> (String, String, f64) {
    match decision {
        DecisionResult::Noul(result) => (
            "noul".to_string(),
            python_float_repr(round_six(result.noul)),
            round_six(result.confidence),
        ),
        DecisionResult::Choice(result) => (
            "choice".to_string(),
            result.choice.clone(),
            round_six(result.confidence),
        ),
        DecisionResult::Score(result) => (
            "score".to_string(),
            python_float_repr(round_six(result.score)),
            round_six(result.confidence),
        ),
    }
}

/// 加载 `remote_accuracy`（非保守：`per_question` / `accuracy`）。
///
/// 参考实现 `load_remote_accuracy(value, conservative=False)`。
pub fn load_remote_accuracy(value: &str) -> Result<RemoteAccuracy, GscDecisionError> {
    load_remote_accuracy_with(value, false)
}

/// 加载 `remote_accuracy`，`conservative = true` 时优先取 Wilson 下界
/// （`per_question_lower` / `accuracy_lower`），缺 lower 字段时退回点估计
/// （REQ-BENEFIT-POLICY-1-AC03）。
///
/// 解析顺序与参考实现一致：
/// 1. 先按 Python `float(text)` 解析文本（`"0.86"`、`"8.6e-1"`、`"nan"` 等）；
/// 2. 否则若 `text` 指向已存在路径，读取文件内容（UTF-8），否则把 `text` 当 JSON 文本；
/// 3. JSON 数字/bool（Python 中 bool 是 int 子类）直接作为标量 `q`；
///    JSON 对象按 `per_*` / `accuracy*` 键取映射或标量；其它 JSON 形态报错。
///
/// 所有精度值必须落在 `[0.0, 1.0]`。
pub fn load_remote_accuracy_with(
    value: &str,
    conservative: bool,
) -> Result<RemoteAccuracy, GscDecisionError> {
    let text = value.trim();
    if let Some(parsed) = parse_python_float_text(text) {
        check_accuracy(parsed, "remote_accuracy")?;
        return Ok(RemoteAccuracy::Scalar(parsed));
    }
    let raw = if Path::new(text).exists() {
        fs::read_to_string(text).map_err(|error| {
            config_error(format!(
                "cannot read remote accuracy from {}: {error}",
                python_str_repr(text)
            ))
        })?
    } else {
        text.to_string()
    };
    let parsed: Value = serde_json::from_str(&raw).map_err(|error| {
        config_error(format!(
            "cannot parse remote accuracy from {}: {error}",
            python_str_repr(text)
        ))
    })?;
    match parsed {
        Value::Number(number) => {
            let accuracy = number
                .as_f64()
                .ok_or_else(|| cannot_parse_remote_accuracy(text))?;
            check_accuracy(accuracy, "remote_accuracy")?;
            Ok(RemoteAccuracy::Scalar(accuracy))
        }
        // Python `isinstance(True, int)` 为真：参考实现把 JSON 布尔当 0/1。
        Value::Bool(flag) => {
            let accuracy = if flag { 1.0 } else { 0.0 };
            check_accuracy(accuracy, "remote_accuracy")?;
            Ok(RemoteAccuracy::Scalar(accuracy))
        }
        Value::Object(object) => load_remote_accuracy_object(&object, conservative),
        _ => Err(cannot_parse_remote_accuracy(text)),
    }
}

/// 校验 benefit 参数与 `remote_accuracy`（REQ-BENEFIT-POLICY-1-AC02）。
///
/// 顺序与参考实现构造校验一致：`escalation_cost >= 0`、`error_cost >= 0`、
/// `feedback_shrinkage > 0`、`ledger_size > 0`、`explore ∈ [0, 1]`、
/// `remote_accuracy` 非空且各值 ∈ `[0, 1]`、默认 `q`（标量或均值）> 0。
/// 非有限数（NaN/±Inf）一律拒绝（fail-closed）。
pub fn validate_benefit_params(
    params: &BenefitParams,
    remote_accuracy: &RemoteAccuracy,
) -> Result<(), GscDecisionError> {
    if !params.escalation_cost.is_finite() || params.escalation_cost < 0.0 {
        return Err(config_error(format!(
            "escalation_cost must be >= 0, got {}",
            python_float_repr(params.escalation_cost)
        )));
    }
    if !params.error_cost.is_finite() || params.error_cost < 0.0 {
        return Err(config_error(format!(
            "error_cost must be >= 0, got {}",
            python_float_repr(params.error_cost)
        )));
    }
    if !params.feedback_shrinkage.is_finite() || params.feedback_shrinkage <= 0.0 {
        return Err(config_error(format!(
            "feedback_shrinkage must be > 0, got {}",
            python_float_repr(params.feedback_shrinkage)
        )));
    }
    if params.ledger_size == 0 {
        return Err(config_error("ledger_size must be > 0, got 0"));
    }
    if !(0.0..=1.0).contains(&params.explore) {
        return Err(config_error(format!(
            "explore must be in [0.0, 1.0], got {}",
            python_float_repr(params.explore)
        )));
    }
    match remote_accuracy {
        RemoteAccuracy::Scalar(value) => {
            check_accuracy(*value, "remote_accuracy")?;
        }
        RemoteAccuracy::PerQuestion(per_question) => {
            if per_question.is_empty() {
                return Err(config_error("remote_accuracy dict must not be empty"));
            }
            for (name, value) in per_question {
                check_accuracy(*value, &format!("remote_accuracy[{name}]"))?;
            }
        }
    }
    let default = remote_accuracy.default_accuracy()?;
    if default <= 0.0 {
        return Err(config_error(
            "remote_accuracy must be > 0: платить за модель, которая не права никогда, бессмысленно",
        ));
    }
    Ok(())
}

fn check_accuracy(value: f64, name: &str) -> Result<(), GscDecisionError> {
    if !(0.0..=1.0).contains(&value) {
        return Err(config_error(format!(
            "{name} must be in [0.0, 1.0], got {}",
            python_float_repr(value)
        )));
    }
    Ok(())
}

fn cannot_parse_remote_accuracy(text: &str) -> GscDecisionError {
    config_error(format!(
        "cannot parse remote accuracy from {}",
        python_str_repr(text)
    ))
}

fn load_remote_accuracy_object(
    object: &Map<String, Value>,
    conservative: bool,
) -> Result<RemoteAccuracy, GscDecisionError> {
    let preferred_per_question = if conservative {
        "per_question_lower"
    } else {
        "per_question"
    };
    let preferred_accuracy = if conservative {
        "accuracy_lower"
    } else {
        "accuracy"
    };
    let per_question_key = if object.contains_key(preferred_per_question) {
        preferred_per_question
    } else {
        "per_question"
    };
    let accuracy_key = if object.contains_key(preferred_accuracy) {
        preferred_accuracy
    } else {
        "accuracy"
    };
    if let Some(raw) = object.get(per_question_key) {
        let entries = raw.as_object().ok_or_else(|| {
            config_error(format!(
                "remote_accuracy {per_question_key} must be an object of question -> accuracy"
            ))
        })?;
        let mut per_question = IndexMap::with_capacity(entries.len());
        for (name, entry) in entries {
            let accuracy = accuracy_from_json(entry, &format!("remote_accuracy[{name}]"))?;
            per_question.insert(name.clone(), accuracy);
        }
        return Ok(RemoteAccuracy::PerQuestion(per_question));
    }
    if let Some(raw) = object.get(accuracy_key) {
        let accuracy = accuracy_from_json(raw, "remote_accuracy")?;
        return Ok(RemoteAccuracy::Scalar(accuracy));
    }
    Err(config_error(
        "remote accuracy json needs 'accuracy' or 'per_question'",
    ))
}

fn accuracy_from_json(raw: &Value, name: &str) -> Result<f64, GscDecisionError> {
    let accuracy = match raw {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| config_error(format!("{name} must be a number")))?,
        // Python `float(True) == 1.0`：参考实现直接接受 JSON 布尔。
        Value::Bool(flag) => {
            if *flag {
                1.0
            } else {
                0.0
            }
        }
        Value::String(text) => parse_python_float_text(text).ok_or_else(|| {
            config_error(format!(
                "{name} must be a number, got {}",
                python_str_repr(text)
            ))
        })?,
        _ => return Err(config_error(format!("{name} must be a number"))),
    };
    check_accuracy(accuracy, name)?;
    Ok(accuracy)
}

/// Python `float(text)` 的文本解析（失败返回 `None`）：去除首尾 Unicode
/// 空白、允许数字间下划线（`0.8_6`），其余词法交给 Rust 标准解析（覆盖
/// `inf`/`infinity`/`nan`、符号、小数与指数）。
fn parse_python_float_text(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains('_') {
        let cleaned = strip_python_digit_underscores(trimmed)?;
        return cleaned.parse::<f64>().ok();
    }
    trimmed.parse::<f64>().ok()
}

/// 只允许数字之间的下划线（`1_0`、`1e1_0` 合法；`_1`、`1_`、`1._0` 非法）。
fn strip_python_digit_underscores(text: &str) -> Option<String> {
    let mut cleaned = String::with_capacity(text.len());
    let mut previous: Option<char> = None;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '_' {
            let previous_is_digit = previous.map(|c| c.is_ascii_digit()).unwrap_or(false);
            let next_is_digit = chars.peek().map(|c| c.is_ascii_digit()).unwrap_or(false);
            if !previous_is_digit || !next_is_digit {
                return None;
            }
            continue;
        }
        cleaned.push(ch);
        previous = Some(ch);
    }
    Some(cleaned)
}

/// Python `round(value, 6)` 的逐位复刻：对 binary64 的精确十进制值做 decimal
/// half-even 舍入（`format!("{:.6}")` 与 CPython `dtoa` 对 6 位小数的舍入一致，
/// 包含 `.5` 边界，如 `0.1234565 -> 0.123456`、`2.5e-6 -> 3e-6`）。
fn round_six(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{:.6}", value)
        .parse::<f64>()
        .expect("fixed-precision decimal literal of a finite f64 always parses")
}

/// Python `str(float)` / `repr(float)`：最短可往返十进制；指数 `< -4` 或
/// `>= 16` 用科学计数法（指数带符号、至少两位），否则定点并保留小数点。
fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value == f64::INFINITY {
        return "inf".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "-inf".to_string();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let negative = value.is_sign_negative();
    let abs = value.abs();
    let scientific = format!("{:e}", abs);
    let (mantissa, exponent_text) = scientific
        .split_once('e')
        .expect("exponential formatting of a finite non-zero f64 contains 'e'");
    let exponent: i32 = exponent_text
        .parse()
        .expect("f64 exponential exponent is a valid i32");
    let digits: String = mantissa.chars().filter(|ch| *ch != '.').collect();
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if !(-4..16).contains(&exponent) {
        out.push(
            digits
                .chars()
                .next()
                .expect("non-zero finite float has at least one significant digit"),
        );
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exponent >= 0 {
            out.push('+');
        } else {
            out.push('-');
        }
        let magnitude = exponent.unsigned_abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    } else if exponent >= 0 {
        let integer_digits = exponent as usize + 1;
        if digits.len() <= integer_digits {
            out.push_str(&digits);
            for _ in digits.len()..integer_digits {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            let (head, tail) = digits.split_at(integer_digits);
            out.push_str(head);
            out.push('.');
            out.push_str(tail);
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exponent - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    out
}

/// Python `repr(str)`（用于错误消息中的文本，与参考实现消息语义一致）。
fn python_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut rendered = String::with_capacity(text.len() + 2);
    rendered.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => rendered.push_str("\\\\"),
            '\n' => rendered.push_str("\\n"),
            '\r' => rendered.push_str("\\r"),
            '\t' => rendered.push_str("\\t"),
            ch if ch == quote => {
                rendered.push('\\');
                rendered.push(quote);
            }
            ch if (ch as u32) < 0x20 || ch as u32 == 0x7f => {
                rendered.push_str(&format!("\\x{:02x}", ch as u32));
            }
            ch => rendered.push(ch),
        }
    }
    rendered.push(quote);
    rendered
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;

    fn per_question(pairs: &[(&str, f64)]) -> RemoteAccuracy {
        let mut map = IndexMap::new();
        for (name, value) in pairs {
            map.insert((*name).to_string(), *value);
        }
        RemoteAccuracy::PerQuestion(map)
    }

    fn scalar(value: f64) -> RemoteAccuracy {
        RemoteAccuracy::Scalar(value)
    }

    fn noul_result(noul: f64, confidence: f64) -> DecisionResult {
        DecisionResult::Noul(crate::schema::NoulResult {
            r#type: "noul".to_string(),
            noul,
            confidence,
        })
    }

    fn choice_result(choice: &str, confidence: f64) -> DecisionResult {
        DecisionResult::Choice(crate::schema::ChoiceResult {
            r#type: "choice".to_string(),
            choice: choice.to_string(),
            probabilities: IndexMap::new(),
            confidence,
        })
    }

    fn score_result(score: f64, confidence: f64) -> DecisionResult {
        DecisionResult::Score(crate::schema::ScoreResult {
            r#type: "score".to_string(),
            score,
            probabilities: IndexMap::new(),
            confidence,
            legend: Vec::new(),
        })
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn constants_match_reference() {
        assert_eq!(DEFAULT_ESCALATION_COST, 0.05);
        assert_eq!(DEFAULT_ERROR_COST, 1.0);
        assert_eq!(DEFAULT_FEEDBACK_SHRINKAGE, 50.0);
        assert_eq!(DEFAULT_LEDGER_SIZE, 4096);
        assert_eq!(EXPLORE_WEIGHT_CAP, 20.0);
    }

    #[test]
    fn threshold_for_matches_q_minus_c_over_one_plus_d() {
        // q=0.9, C=0.2, D=1 -> 0.9 - 0.2/2 = 0.8
        assert_close(threshold_for(0.9, 0.2, 1.0), 0.8);
        // 默认 C=0.05、D=1 -> q - 0.025
        assert_close(
            threshold_for(0.86, DEFAULT_ESCALATION_COST, DEFAULT_ERROR_COST),
            0.835,
        );
        // D=0 -> q - C
        assert_close(threshold_for(0.9, 0.1, 0.0), 0.8);
        // C=0 -> 阈值等于 q
        assert_close(threshold_for(0.9, 0.0, 1.0), 0.9);
    }

    #[test]
    fn expected_gain_matches_reference_examples() {
        // 参考实现 test_benefit_expected_gain_sign_matches_decision
        assert_close(expected_gain(0.9, 0.5, 0.1, 0.0), 0.3);
        assert_close(expected_gain(0.9, 0.85, 0.1, 0.0), -0.05);
        // q=0.9, C=0.2, D=1, confidence=0.70 -> (0.9-0.7)-0.1 = 0.1
        assert_close(expected_gain(0.9, 0.7, 0.2, 1.0), 0.1);
        // gain 与 threshold 一致：confidence == threshold 时 gain == 0
        let (q, c, d) = (0.9, 0.2, 1.0);
        let threshold = threshold_for(q, c, d);
        assert!(expected_gain(q, threshold, c, d).abs() < 1e-12);
        assert!(expected_gain(q, threshold - 1e-6, c, d) > 0.0);
        assert!(expected_gain(q, threshold + 1e-6, c, d) < 0.0);
    }

    #[test]
    fn should_escalate_is_strictly_positive_gain() {
        assert!(should_escalate(1e-12));
        assert!(should_escalate(0.3));
        assert!(!should_escalate(0.0));
        assert!(!should_escalate(-1e-12));
        assert!(!should_escalate(f64::NAN));
        // 参考实现：q=0.9、C=0.2、D=1 时 0.70 升级、0.95 不升级
        assert!(should_escalate(expected_gain(0.9, 0.70, 0.2, 1.0)));
        assert!(!should_escalate(expected_gain(0.9, 0.95, 0.2, 1.0)));
    }

    #[test]
    fn shrink_accuracy_matches_plain_counts_and_caps() {
        // (0.9 * 50 + 7) / (50 + 10)
        assert_close(shrink_accuracy(0.9, 50.0, 10.0, 7.0), 0.8666666666666667);
        // 无观测 -> 先验
        assert_close(shrink_accuracy(0.9, 50.0, 0.0, 0.0), 0.9);
        // W + sum_w <= 0 -> 先验（参考实现 total <= 0 返回 prior）
        assert_close(shrink_accuracy(0.8, 0.0, 0.0, 5.0), 0.8);
        assert_close(shrink_accuracy(0.8, 2.0, -5.0, 1.0), 0.8);
        // IPS 权重：W=1、w=2、1 次正确 -> (0.9*1 + 2)/(1+2)
        assert_close(shrink_accuracy(0.9, 1.0, 2.0, 2.0), 0.9666666666666667);
    }

    #[test]
    fn explore_weight_is_inverse_propensity_with_cap() {
        assert_close(explore_weight(1.0).expect("propensity 1 is valid"), 1.0);
        assert_close(explore_weight(0.5).expect("propensity 0.5 is valid"), 2.0);
        assert_close(explore_weight(0.2).expect("propensity 0.2 is valid"), 5.0);
        // 1/0.05 == 20 == cap
        assert_close(
            explore_weight(0.05).expect("propensity 0.05 is valid"),
            EXPLORE_WEIGHT_CAP,
        );
        // 小 epsilon 被封顶
        assert_close(
            explore_weight(0.01).expect("propensity 0.01 is valid"),
            EXPLORE_WEIGHT_CAP,
        );
        assert_close(
            explore_weight(1e-9).expect("tiny positive propensity is valid"),
            EXPLORE_WEIGHT_CAP,
        );
    }

    #[test]
    fn explore_weight_rejects_out_of_domain() {
        for bad in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = explore_weight(bad).expect_err("invalid propensity must fail");
            assert_eq!(error.code, ErrorCode::PolicyUnsupported);
            assert!(
                error
                    .message
                    .starts_with("propensity must be in (0, 1], got "),
                "unexpected message: {}",
                error.message
            );
        }
        let zero_error = explore_weight(0.0).expect_err("zero propensity must fail");
        assert_eq!(zero_error.message, "propensity must be in (0, 1], got 0.0");
        let nan_error = explore_weight(f64::NAN).expect_err("nan propensity must fail");
        assert_eq!(nan_error.message, "propensity must be in (0, 1], got nan");
    }

    #[test]
    fn round_six_matches_python_round_at_boundaries() {
        // 参考实现 round(x, 6)（CPython 3.11+ 输出逐位对齐）
        assert_eq!(round_six(0.0), 0.0);
        assert!(round_six(-0.0).is_sign_negative());
        assert_eq!(round_six(0.9), 0.9);
        assert_eq!(round_six(0.95), 0.95);
        assert_eq!(round_six(0.1234565), 0.123456);
        assert_eq!(round_six(0.1234575), 0.123457);
        assert_eq!(round_six(0.12345649999), 0.123456);
        assert_eq!(round_six(0.12345650001), 0.123457);
        // 精确二进制 `.5` 边界（half-even）
        assert_eq!(round_six(0.0234375), 0.023438);
        assert_eq!(round_six(0.0078125), 0.007812);
        assert_eq!(round_six(0.0009765625), 0.000977);
        assert_eq!(round_six(0.001953125), 0.001953);
        // binary64 精确值略偏上/偏下
        assert_eq!(round_six(2.5e-6), 3e-6);
        assert_eq!(round_six(3.5e-6), 3e-6);
        assert_eq!(round_six(0.9999995), 1.0);
        assert_eq!(round_six(1.2345675), 1.234568);
        assert!(round_six(f64::NAN).is_nan());
        assert_eq!(round_six(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn decision_fingerprint_rounds_and_preserves_choice() {
        assert_eq!(
            decision_fingerprint(&noul_result(0.95, 0.9)),
            ("noul".to_string(), "0.95".to_string(), 0.9)
        );
        // confidence 0.9000000000000001 -> round6 -> 0.9
        assert_eq!(
            decision_fingerprint(&noul_result(0.95, 0.9000000000000001)),
            ("noul".to_string(), "0.95".to_string(), 0.9)
        );
        assert_eq!(
            decision_fingerprint(&choice_result("yes", 0.75)),
            ("choice".to_string(), "yes".to_string(), 0.75)
        );
        assert_eq!(
            decision_fingerprint(&score_result(0.1234575, 0.7530864)),
            ("score".to_string(), "0.123457".to_string(), 0.753086)
        );
        // .5 边界与 Python str(float) 一致
        assert_eq!(
            decision_fingerprint(&noul_result(0.1234565, 0.9999995)),
            ("noul".to_string(), "0.123456".to_string(), 1.0)
        );
        assert_eq!(
            decision_fingerprint(&noul_result(0.0234375, 0.5)),
            ("noul".to_string(), "0.023438".to_string(), 0.5)
        );
        assert_eq!(
            decision_fingerprint(&noul_result(2.5e-6, 0.5)),
            ("noul".to_string(), "3e-06".to_string(), 0.5)
        );
        assert_eq!(
            decision_fingerprint(&score_result(0.0, 0.0)),
            ("score".to_string(), "0.0".to_string(), 0.0)
        );
        assert_eq!(
            decision_fingerprint(&score_result(1.0, 1.0)),
            ("score".to_string(), "1.0".to_string(), 1.0)
        );
    }

    #[test]
    fn python_float_repr_matches_python_str() {
        assert_eq!(python_float_repr(0.0), "0.0");
        assert_eq!(python_float_repr(-0.0), "-0.0");
        assert_eq!(python_float_repr(1.0), "1.0");
        assert_eq!(python_float_repr(-1.0), "-1.0");
        assert_eq!(python_float_repr(0.95), "0.95");
        assert_eq!(python_float_repr(100.0), "100.0");
        assert_eq!(python_float_repr(1234.5), "1234.5");
        assert_eq!(python_float_repr(1e-4), "0.0001");
        assert_eq!(python_float_repr(1e-5), "1e-05");
        assert_eq!(python_float_repr(1e-6), "1e-06");
        assert_eq!(python_float_repr(1e15), "1000000000000000.0");
        assert_eq!(python_float_repr(1e16), "1e+16");
        assert_eq!(python_float_repr(f64::NAN), "nan");
        assert_eq!(python_float_repr(f64::INFINITY), "inf");
        assert_eq!(python_float_repr(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn load_remote_accuracy_accepts_float_text() {
        assert_eq!(load_remote_accuracy("0.86").expect("float"), scalar(0.86));
        assert_eq!(
            load_remote_accuracy(" 0.86 ").expect("padded float"),
            scalar(0.86)
        );
        assert_eq!(
            load_remote_accuracy("8.6e-1").expect("scientific"),
            scalar(0.86)
        );
        assert_eq!(
            load_remote_accuracy(".5").expect("leading dot"),
            scalar(0.5)
        );
        assert_eq!(
            load_remote_accuracy("1").expect("integer text"),
            scalar(1.0)
        );
        assert_eq!(load_remote_accuracy("0").expect("zero"), scalar(0.0));
        // Python float 允许数字间下划线
        assert_eq!(
            load_remote_accuracy("0.8_6").expect("underscored float"),
            scalar(0.86)
        );
    }

    #[test]
    fn load_remote_accuracy_rejects_invalid_float_text() {
        for bad in ["1.7", "-0.1", "nan", "inf", "-inf", "1e400"] {
            let error = load_remote_accuracy(bad).expect_err("invalid accuracy must fail");
            assert_eq!(error.code, ErrorCode::PolicyUnsupported);
        }
        let error = load_remote_accuracy("1.7").expect_err("out of range");
        assert_eq!(
            error.message,
            "remote_accuracy must be in [0.0, 1.0], got 1.7"
        );
        let nan_error = load_remote_accuracy("nan").expect_err("nan");
        assert_eq!(
            nan_error.message,
            "remote_accuracy must be in [0.0, 1.0], got nan"
        );
    }

    #[test]
    fn load_remote_accuracy_accepts_json_text_accuracy_and_per_question() {
        let from_object = load_remote_accuracy(r#"{"remote": "clef", "accuracy": 0.7}"#)
            .expect("json with accuracy");
        assert_eq!(from_object, scalar(0.7));

        // 字典内字符串数值按 Python float() 转换
        let from_string =
            load_remote_accuracy(r#"{"accuracy": "0.7"}"#).expect("json accuracy string");
        assert_eq!(from_string, scalar(0.7));

        let from_per_question = load_remote_accuracy(
            r#"{"accuracy": 0.6, "per_question": {"topic": 0.86, "business": 0.5}}"#,
        )
        .expect("json per_question");
        assert_eq!(
            from_per_question,
            per_question(&[("topic", 0.86), ("business", 0.5)])
        );
        match from_per_question {
            RemoteAccuracy::PerQuestion(map) => {
                let keys: Vec<&str> = map.keys().map(String::as_str).collect();
                assert_eq!(keys, vec!["topic", "business"]);
            }
            RemoteAccuracy::Scalar(_) => panic!("expected per-question accuracy"),
        }

        // per_question 中的字符串/整数按 float() 转换
        let mixed = load_remote_accuracy(r#"{"per_question": {"a": "0.5", "b": 1}}"#)
            .expect("mixed values");
        assert_eq!(mixed, per_question(&[("a", 0.5), ("b", 1.0)]));

        // per_question 优先于 accuracy
        let preferred = load_remote_accuracy(r#"{"accuracy": 0.9, "per_question": {"a": 0.4}}"#)
            .expect("per_question wins");
        assert_eq!(preferred, per_question(&[("a", 0.4)]));
    }

    #[test]
    fn load_remote_accuracy_prefers_lower_bounds_when_conservative() {
        let text = r#"{
            "accuracy": 0.6,
            "accuracy_lower": 0.5,
            "per_question": {"topic": 0.86, "business": 0.5},
            "per_question_lower": {"topic": 0.78, "business": 0.40}
        }"#;
        assert_eq!(
            load_remote_accuracy(text).expect("point estimates"),
            per_question(&[("topic", 0.86), ("business", 0.5)])
        );
        assert_eq!(
            load_remote_accuracy_with(text, true).expect("lower bounds"),
            per_question(&[("topic", 0.78), ("business", 0.40)])
        );
    }

    #[test]
    fn load_remote_accuracy_conservative_falls_back_to_point_estimates() {
        // 缺 per_question_lower -> 退回 per_question
        let text = r#"{"accuracy": 0.6, "accuracy_lower": 0.5, "per_question": {"topic": 0.86}}"#;
        assert_eq!(
            load_remote_accuracy_with(text, true).expect("fallback per_question"),
            per_question(&[("topic", 0.86)])
        );

        // 无 per_question* -> 使用 accuracy_lower（保守）/ accuracy（点估计）
        let scalar_text = r#"{"accuracy": 0.6, "accuracy_lower": 0.5}"#;
        assert_eq!(
            load_remote_accuracy(scalar_text).expect("point scalar"),
            scalar(0.6)
        );
        assert_eq!(
            load_remote_accuracy_with(scalar_text, true).expect("lower scalar"),
            scalar(0.5)
        );
    }

    #[test]
    fn load_remote_accuracy_rejects_missing_or_invalid_json_fields() {
        assert!(load_remote_accuracy("{}").is_err());
        // 非保守模式下 per_question_lower 不算数（参考实现按 point 键查找）
        assert!(load_remote_accuracy(r#"{"per_question_lower": {"a": 0.4}}"#).is_err());
        assert!(load_remote_accuracy(r#"{"accuracy": 1.7}"#).is_err());
        assert!(load_remote_accuracy(r#"{"per_question": {"a": 1.2}}"#).is_err());
        assert!(load_remote_accuracy(r#"{"per_question": {"a": -0.1}}"#).is_err());
        assert!(load_remote_accuracy(r#"{"per_question": null}"#).is_err());
        assert!(load_remote_accuracy(r#"{"per_question": [1, 2]}"#).is_err());
        assert!(load_remote_accuracy(r#"{"accuracy": null}"#).is_err());
        assert!(load_remote_accuracy(r#""0.7""#).is_err());
        assert!(load_remote_accuracy("[1]").is_err());
        assert!(load_remote_accuracy("null").is_err());
        // 参考实现允许空 per_question 字典解析成功，但构造校验会拒绝空映射
        assert_eq!(
            load_remote_accuracy(r#"{"per_question": {}}"#).expect("empty map parses"),
            per_question(&[])
        );
        let empty_error = validate_benefit_params(&BenefitParams::default(), &per_question(&[]))
            .expect_err("empty map is rejected by validation");
        assert_eq!(
            empty_error.message,
            "remote_accuracy dict must not be empty"
        );
    }

    #[test]
    fn load_remote_accuracy_matches_python_bool_as_int() {
        // 参考实现 `isinstance(True, int)` 为真：JSON 布尔按 0/1 处理。
        assert_eq!(load_remote_accuracy("true").expect("true"), scalar(1.0));
        assert_eq!(load_remote_accuracy("false").expect("false"), scalar(0.0));
        assert_eq!(
            load_remote_accuracy(r#"{"accuracy": true}"#).expect("accuracy true"),
            scalar(1.0)
        );
        assert_eq!(
            load_remote_accuracy(r#"{"per_question": {"a": true}}"#).expect("value true"),
            per_question(&[("a", 1.0)])
        );
    }

    #[test]
    fn load_remote_accuracy_reads_files_and_reports_errors() {
        let dir = tempfile::tempdir().expect("temp dir");
        let point_path = dir.path().join("q.json");
        fs::write(&point_path, r#"{"remote": "clef", "accuracy": 0.7}"#).expect("write point file");
        assert_eq!(
            load_remote_accuracy(point_path.to_str().expect("utf8 path")).expect("read point file"),
            scalar(0.7)
        );

        let per_question_path = dir.path().join("q2.json");
        fs::write(
            &per_question_path,
            r#"{"accuracy": 0.6, "per_question": {"topic": 0.86, "business": 0.5}}"#,
        )
        .expect("write per-question file");
        assert_eq!(
            load_remote_accuracy(per_question_path.to_str().expect("utf8 path"))
                .expect("read per-question file"),
            per_question(&[("topic", 0.86), ("business", 0.5)])
        );

        let lower_path = dir.path().join("q3.json");
        fs::write(
            &lower_path,
            r#"{"accuracy": 0.6, "accuracy_lower": 0.5, "per_question": {"topic": 0.86}, "per_question_lower": {"topic": 0.78}}"#,
        )
        .expect("write lower file");
        assert_eq!(
            load_remote_accuracy_with(lower_path.to_str().expect("utf8 path"), true)
                .expect("read lower file"),
            per_question(&[("topic", 0.78)])
        );

        let scalar_file = dir.path().join("scalar.json");
        fs::write(&scalar_file, "0.82").expect("write scalar json");
        assert_eq!(
            load_remote_accuracy(scalar_file.to_str().expect("utf8 path"))
                .expect("json number file"),
            scalar(0.82)
        );

        // 不存在的路径：按 JSON 文本解析失败 -> 类型化错误
        let missing_path = dir.path().join("missing.json");
        assert!(load_remote_accuracy(missing_path.to_str().expect("utf8 path")).is_err());

        // 存在但内容不是 JSON
        let invalid_json_path = dir.path().join("bad.json");
        fs::write(&invalid_json_path, "not json").expect("write invalid json");
        assert!(load_remote_accuracy(invalid_json_path.to_str().expect("utf8 path")).is_err());

        // 目录路径：参考实现 read_text 抛 OSError；Rust 侧类型化错误
        assert!(load_remote_accuracy(dir.path().to_str().expect("utf8 path")).is_err());
    }

    #[test]
    fn remote_accuracy_default_and_lookup() {
        assert_eq!(
            scalar(0.86).default_accuracy().expect("scalar default"),
            0.86
        );
        assert_eq!(
            scalar(0.86)
                .accuracy_for("anything")
                .expect("scalar lookup"),
            0.86
        );

        let mapped = per_question(&[("a", 0.9), ("b", 0.2)]);
        assert_close(mapped.default_accuracy().expect("mean default"), 0.55);
        assert_close(mapped.accuracy_for("a").expect("known question"), 0.9);
        assert_close(mapped.accuracy_for("c").expect("unknown fallback"), 0.55);

        // 参考实现：均值 (0.9 + 0.2) / 2 = 0.55
        assert_close(
            load_remote_accuracy(r#"{"per_question": {"a": 0.9, "b": 0.2}}"#)
                .expect("map")
                .default_accuracy()
                .expect("mean"),
            0.55,
        );

        let empty = per_question(&[]);
        assert!(empty.default_accuracy().is_err());
        assert!(empty.accuracy_for("a").is_err());
    }

    #[test]
    fn validate_benefit_params_accepts_defaults_and_boundaries() {
        let defaults = BenefitParams::default();
        assert_eq!(defaults.escalation_cost, DEFAULT_ESCALATION_COST);
        assert_eq!(defaults.error_cost, DEFAULT_ERROR_COST);
        assert_eq!(defaults.feedback_shrinkage, DEFAULT_FEEDBACK_SHRINKAGE);
        assert_eq!(defaults.ledger_size, DEFAULT_LEDGER_SIZE);
        assert_eq!(defaults.explore, 0.0);

        assert!(validate_benefit_params(&defaults, &scalar(0.86)).is_ok());
        assert!(defaults.validate(&scalar(0.86)).is_ok());
        assert!(
            validate_benefit_params(&defaults, &per_question(&[("a", 0.9), ("b", 0.2)])).is_ok()
        );
        assert!(validate_benefit_params(&defaults, &scalar(1.0)).is_ok());
        assert!(
            validate_benefit_params(&defaults, &per_question(&[("a", 1.0), ("b", 1.0)])).is_ok()
        );

        let zero_costs = BenefitParams {
            escalation_cost: 0.0,
            error_cost: 0.0,
            explore: 1.0,
            ..BenefitParams::default()
        };
        assert!(validate_benefit_params(&zero_costs, &scalar(0.5)).is_ok());

        let explore_zero = BenefitParams {
            explore: 0.0,
            ..BenefitParams::default()
        };
        assert!(validate_benefit_params(&explore_zero, &scalar(0.5)).is_ok());
    }

    #[test]
    fn validate_benefit_params_rejects_invalid_numeric_parameters() {
        let remote = scalar(0.86);

        let error = validate_benefit_params(
            &BenefitParams {
                escalation_cost: -0.1,
                ..BenefitParams::default()
            },
            &remote,
        )
        .expect_err("negative escalation_cost");
        assert_eq!(error.code, ErrorCode::PolicyUnsupported);
        assert_eq!(error.message, "escalation_cost must be >= 0, got -0.1");

        assert!(validate_benefit_params(
            &BenefitParams {
                escalation_cost: f64::NAN,
                ..BenefitParams::default()
            },
            &remote,
        )
        .is_err());

        let error = validate_benefit_params(
            &BenefitParams {
                error_cost: -1.0,
                ..BenefitParams::default()
            },
            &remote,
        )
        .expect_err("negative error_cost");
        assert_eq!(error.message, "error_cost must be >= 0, got -1.0");
        assert!(validate_benefit_params(
            &BenefitParams {
                error_cost: f64::INFINITY,
                ..BenefitParams::default()
            },
            &remote,
        )
        .is_err());

        let error = validate_benefit_params(
            &BenefitParams {
                feedback_shrinkage: 0.0,
                ..BenefitParams::default()
            },
            &remote,
        )
        .expect_err("zero shrinkage");
        assert_eq!(error.message, "feedback_shrinkage must be > 0, got 0.0");
        assert!(validate_benefit_params(
            &BenefitParams {
                feedback_shrinkage: -5.0,
                ..BenefitParams::default()
            },
            &remote,
        )
        .is_err());
        assert!(validate_benefit_params(
            &BenefitParams {
                feedback_shrinkage: f64::NAN,
                ..BenefitParams::default()
            },
            &remote,
        )
        .is_err());

        let error = validate_benefit_params(
            &BenefitParams {
                ledger_size: 0,
                ..BenefitParams::default()
            },
            &remote,
        )
        .expect_err("zero ledger");
        assert_eq!(error.message, "ledger_size must be > 0, got 0");

        for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let error = validate_benefit_params(
                &BenefitParams {
                    explore: bad,
                    ..BenefitParams::default()
                },
                &remote,
            )
            .expect_err("invalid explore");
            assert_eq!(error.code, ErrorCode::PolicyUnsupported);
            assert!(error
                .message
                .starts_with("explore must be in [0.0, 1.0], got "));
        }
        let explore_error = validate_benefit_params(
            &BenefitParams {
                explore: 1.1,
                ..BenefitParams::default()
            },
            &remote,
        )
        .expect_err("explore above 1");
        assert_eq!(
            explore_error.message,
            "explore must be in [0.0, 1.0], got 1.1"
        );
    }

    #[test]
    fn validate_benefit_params_rejects_invalid_remote_accuracy() {
        let defaults = BenefitParams::default();

        let empty_error =
            validate_benefit_params(&defaults, &per_question(&[])).expect_err("empty map");
        assert_eq!(
            empty_error.message,
            "remote_accuracy dict must not be empty"
        );

        let range_error = validate_benefit_params(&defaults, &per_question(&[("topic", 1.2)]))
            .expect_err("value above 1");
        assert_eq!(
            range_error.message,
            "remote_accuracy[topic] must be in [0.0, 1.0], got 1.2"
        );

        let negative_error = validate_benefit_params(&defaults, &per_question(&[("topic", -0.1)]))
            .expect_err("value below 0");
        assert_eq!(
            negative_error.message,
            "remote_accuracy[topic] must be in [0.0, 1.0], got -0.1"
        );

        let scalar_range_error =
            validate_benefit_params(&defaults, &scalar(1.5)).expect_err("scalar above 1");
        assert_eq!(
            scalar_range_error.message,
            "remote_accuracy must be in [0.0, 1.0], got 1.5"
        );
        assert!(validate_benefit_params(&defaults, &scalar(-0.5)).is_err());
        assert!(validate_benefit_params(&defaults, &scalar(f64::NAN)).is_err());

        let zero_scalar =
            validate_benefit_params(&defaults, &scalar(0.0)).expect_err("scalar zero default");
        assert!(
            zero_scalar
                .message
                .starts_with("remote_accuracy must be > 0"),
            "unexpected message: {}",
            zero_scalar.message
        );

        let zero_map = validate_benefit_params(&defaults, &per_question(&[("a", 0.0), ("b", 0.0)]))
            .expect_err("zero mean default");
        assert!(zero_map.message.starts_with("remote_accuracy must be > 0"));
        assert!(validate_benefit_params(&defaults, &scalar(f64::INFINITY)).is_err());
    }
}
