//! 问题规格与 prompt/签名：`QuestionSpec`、Python 兼容 JSON 序列化、
//! `spec_to_dict`/`spec_from_dict`、`build_prompt`/`build_option_prompt`、
//! `questions_signature`/`template_signature` 与规格限额校验。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/sampler/questions.py`（v1.16.4）。
//! 契约锚：REQ-ENC-TEXT-2、REQ-PACK-LAYOUT-1、REQ-ROUTER-MODES-1、
//! REQ-SEC-LIMITS-1；测试锚：TEST-UNIT-PROMPT-SIG-1。

use std::collections::HashSet;

use indexmap::IndexMap;
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

use crate::error::{ErrorCode, GscDecisionError};

/// 默认 instructions 限额（`DECISION_MAX_INSTRUCTIONS_CHARS`，REQ-SEC-LIMITS-1）。
pub const DEFAULT_MAX_INSTRUCTIONS_CHARS: usize = 4096;
/// 默认 options/levels 数量上限（`DECISION_MAX_OPTIONS`，REQ-SEC-LIMITS-1）。
pub const DEFAULT_MAX_OPTIONS: usize = 255;
/// 默认选项/等级/标准文本长度上限（`DECISION_MAX_OPTION_CHARS`，REQ-SEC-LIMITS-1）。
pub const DEFAULT_MAX_OPTION_CHARS: usize = 1024;

/// options/levels 的最少项数（PRD-REQ-TYPES-02-AC02 / ENT-QUESTION-SPEC）。
const MIN_OPTIONS_OR_LEVELS: usize = 2;

/// 类型化问题规格。
///
/// 与参考实现 `NoulSpec | ChoiceSpec | ScoreSpec` 的字段与顺序一一对应；
/// 选项/等级顺序进入 prompt 与 signature（INV-05）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuestionSpec {
    Noul {
        instructions: String,
        criteria: Option<[String; 2]>,
    },
    Choice {
        instructions: String,
        options: Vec<String>,
        criteria: Option<IndexMap<String, String>>,
    },
    Score {
        instructions: String,
        levels: Vec<String>,
        criteria: Option<Vec<String>>,
    },
}

/// 选择型问题规格的独立视图，供 [`build_option_prompt`] 按契约签名使用。
///
/// 字段与 [`QuestionSpec::Choice`] 一致；`From<ChoiceSpec>` 可转为 `QuestionSpec`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceSpec {
    pub instructions: String,
    pub options: Vec<String>,
    pub criteria: Option<IndexMap<String, String>>,
}

impl From<ChoiceSpec> for QuestionSpec {
    fn from(spec: ChoiceSpec) -> Self {
        QuestionSpec::Choice {
            instructions: spec.instructions,
            options: spec.options,
            criteria: spec.criteria,
        }
    }
}

impl TryFrom<&QuestionSpec> for ChoiceSpec {
    type Error = GscDecisionError;

    fn try_from(spec: &QuestionSpec) -> Result<Self, Self::Error> {
        match spec {
            QuestionSpec::Choice {
                instructions,
                options,
                criteria,
            } => Ok(Self {
                instructions: instructions.clone(),
                options: options.clone(),
                criteria: criteria.clone(),
            }),
            _ => Err(invalid_question(
                "build_option_prompt requires a choice question spec",
            )),
        }
    }
}

/// [`build_option_prompt`] 的输入抽象：`&ChoiceSpec` 与 `QuestionSpec`（Choice 变体）
/// 均可直接传入；非 choice 的 `QuestionSpec` 报 `INVALID_QUESTION`。
pub trait ChoicePromptSpec {
    fn choice_prompt_parts(&self) -> Option<(&str, &[String], Option<&IndexMap<String, String>>)>;
}

impl ChoicePromptSpec for ChoiceSpec {
    fn choice_prompt_parts(&self) -> Option<(&str, &[String], Option<&IndexMap<String, String>>)> {
        Some((
            self.instructions.as_str(),
            self.options.as_slice(),
            self.criteria.as_ref(),
        ))
    }
}

impl ChoicePromptSpec for QuestionSpec {
    fn choice_prompt_parts(&self) -> Option<(&str, &[String], Option<&IndexMap<String, String>>)> {
        match self {
            QuestionSpec::Choice {
                instructions,
                options,
                criteria,
            } => Some((instructions.as_str(), options.as_slice(), criteria.as_ref())),
            _ => None,
        }
    }
}

fn invalid_question(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::InvalidQuestion, message)
}

fn spec_instructions(spec: &QuestionSpec) -> &str {
    match spec {
        QuestionSpec::Noul { instructions, .. }
        | QuestionSpec::Choice { instructions, .. }
        | QuestionSpec::Score { instructions, .. } => instructions,
    }
}

/// `spec_to_dict`：与参考实现逐字一致的可序列化表示（供 checkpoint/pack metadata 与签名）。
///
/// 字段顺序：noul `{type, instructions, criteria}`；choice `{type, instructions, options, criteria}`；
/// score `{type, instructions, levels, criteria}`。criteria 为空（`None` 或空集合）时显式 `null`。
pub fn spec_to_dict(spec: &QuestionSpec) -> Value {
    let mut object = Map::new();
    match spec {
        QuestionSpec::Noul {
            instructions,
            criteria,
        } => {
            object.insert("type".to_string(), Value::String("noul".to_string()));
            object.insert(
                "instructions".to_string(),
                Value::String(instructions.clone()),
            );
            let criteria_value = match criteria {
                Some([true_desc, false_desc]) => Value::Array(vec![
                    Value::String(true_desc.clone()),
                    Value::String(false_desc.clone()),
                ]),
                None => Value::Null,
            };
            object.insert("criteria".to_string(), criteria_value);
        }
        QuestionSpec::Choice {
            instructions,
            options,
            criteria,
        } => {
            object.insert("type".to_string(), Value::String("choice".to_string()));
            object.insert(
                "instructions".to_string(),
                Value::String(instructions.clone()),
            );
            object.insert(
                "options".to_string(),
                Value::Array(options.iter().cloned().map(Value::String).collect()),
            );
            let criteria_value = match criteria {
                Some(criteria) if !criteria.is_empty() => {
                    let mut mapping = Map::new();
                    for (option, description) in criteria {
                        mapping.insert(option.clone(), Value::String(description.clone()));
                    }
                    Value::Object(mapping)
                }
                _ => Value::Null,
            };
            object.insert("criteria".to_string(), criteria_value);
        }
        QuestionSpec::Score {
            instructions,
            levels,
            criteria,
        } => {
            object.insert("type".to_string(), Value::String("score".to_string()));
            object.insert(
                "instructions".to_string(),
                Value::String(instructions.clone()),
            );
            object.insert(
                "levels".to_string(),
                Value::Array(levels.iter().cloned().map(Value::String).collect()),
            );
            let criteria_value = match criteria {
                Some(criteria) if !criteria.is_empty() => {
                    Value::Array(criteria.iter().cloned().map(Value::String).collect())
                }
                _ => Value::Null,
            };
            object.insert("criteria".to_string(), criteria_value);
        }
    }
    Value::Object(object)
}

/// `spec_from_dict`：pack/checkpoint 加载（对应参考实现 `spec_from_dict`）。
///
/// 保持 options/levels 与 choice criteria 的输入顺序；空 criteria（Python 假值：
/// `null`、`[]`、`{}`、`""` 等）映射为 `None`。字段类型/未知 `type` 报
/// `INVALID_QUESTION`。
pub fn spec_from_dict(data: &Value) -> Result<QuestionSpec, GscDecisionError> {
    let object = data
        .as_object()
        .ok_or_else(|| invalid_question("question spec must be a JSON object"))?;
    let kind_value = object
        .get("type")
        .ok_or_else(|| invalid_question("question spec is missing 'type'"))?;
    let kind = match kind_value {
        Value::String(text) => text.as_str(),
        other => {
            let rendered = python_value_repr(other);
            return Err(invalid_question(format!(
                "unsupported question type: {rendered}"
            )));
        }
    };
    match kind {
        "noul" => {
            let instructions = required_instructions(object)?;
            let criteria = match optional_criteria_value(object) {
                None => None,
                Some(value) => {
                    let values = string_list(value, "criteria")?;
                    match values.as_slice() {
                        [first, second] => Some([first.clone(), second.clone()]),
                        _ => {
                            let count = values.len();
                            return Err(invalid_question(format!(
                                "noul criteria must have 2 items, got {count}"
                            )));
                        }
                    }
                }
            };
            Ok(QuestionSpec::Noul {
                instructions,
                criteria,
            })
        }
        "choice" => {
            let instructions = required_instructions(object)?;
            let options = required_string_list(object, "options")?;
            let criteria = match optional_criteria_value(object) {
                None => None,
                Some(value) => {
                    let mapping = value.as_object().ok_or_else(|| {
                        invalid_question(
                            "choice criteria must be an object mapping options to descriptions",
                        )
                    })?;
                    let mut parsed = IndexMap::with_capacity(mapping.len());
                    for (option, description) in mapping {
                        match description {
                            Value::String(text) => {
                                parsed.insert(option.clone(), text.clone());
                            }
                            _ => {
                                let rendered = python_str_repr(option);
                                return Err(invalid_question(format!(
                                    "choice criteria values must be strings; option {rendered}"
                                )));
                            }
                        }
                    }
                    Some(parsed)
                }
            };
            Ok(QuestionSpec::Choice {
                instructions,
                options,
                criteria,
            })
        }
        "score" => {
            let instructions = required_instructions(object)?;
            let levels = required_string_list(object, "levels")?;
            let criteria = match optional_criteria_value(object) {
                None => None,
                Some(value) => Some(string_list(value, "criteria")?),
            };
            Ok(QuestionSpec::Score {
                instructions,
                levels,
                criteria,
            })
        }
        _ => {
            let rendered = python_str_repr(kind);
            Err(invalid_question(format!(
                "unsupported question type: {rendered}"
            )))
        }
    }
}

fn required_instructions(object: &Map<String, Value>) -> Result<String, GscDecisionError> {
    match object.get("instructions") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(invalid_question(
            "question spec 'instructions' must be a string",
        )),
        None => Err(invalid_question("question spec is missing 'instructions'")),
    }
}

fn required_string_list(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Vec<String>, GscDecisionError> {
    match object.get(field) {
        Some(value) => string_list(value, field),
        None => Err(invalid_question(format!(
            "question spec is missing '{field}'"
        ))),
    }
}

fn string_list(value: &Value, field: &str) -> Result<Vec<String>, GscDecisionError> {
    let items = value.as_array().ok_or_else(|| {
        invalid_question(format!("question spec '{field}' must be a list of strings"))
    })?;
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::String(text) => parsed.push(text.clone()),
            _ => {
                return Err(invalid_question(format!(
                    "question spec '{field}' must be a list of strings"
                )))
            }
        }
    }
    Ok(parsed)
}

/// 参考实现 `if criteria` 的真值语义：仅在 truthy 时解析，否则视为未提供。
fn optional_criteria_value(object: &Map<String, Value>) -> Option<&Value> {
    object
        .get("criteria")
        .filter(|value| is_python_truthy(value))
}

fn is_python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                value != 0
            } else if let Some(value) = number.as_u64() {
                value != 0
            } else if let Some(value) = number.as_f64() {
                value != 0.0
            } else {
                true
            }
        }
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// `build_prompt`：`State: {state}\nQuestion: {instructions}` + 类型行，逐字复刻参考实现。
///
/// state 原样进入 prompt，不解析、不裁剪空白（INV-04）。Choice criteria 的
/// `rstrip(": ")` 语义按 Python `str.rstrip` 实现：从装饰后的整段末尾反复删去
/// `:` 或空格。
pub fn build_prompt(state: &str, spec: &QuestionSpec) -> String {
    let instructions = spec_instructions(spec);
    let mut parts = vec![
        format!("State: {state}"),
        format!("Question: {instructions}"),
    ];
    match spec {
        QuestionSpec::Noul { criteria, .. } => {
            if let Some([true_desc, false_desc]) = criteria {
                parts.push(format!(
                    "True means: {true_desc}. False means: {false_desc}."
                ));
            }
        }
        QuestionSpec::Choice {
            options, criteria, ..
        } => {
            let rendered = match criteria {
                Some(criteria) if !criteria.is_empty() => options
                    .iter()
                    .map(|option| {
                        let description = criteria.get(option).map(String::as_str).unwrap_or("");
                        let decorated = format!("{option}: {description}");
                        decorated.trim_end_matches([':', ' ']).to_string()
                    })
                    .collect::<Vec<_>>()
                    .join("; "),
                _ => options.join(", "),
            };
            parts.push(format!("Options: {rendered}"));
        }
        QuestionSpec::Score {
            levels, criteria, ..
        } => {
            let rendered = match criteria {
                Some(criteria) if !criteria.is_empty() => levels
                    .iter()
                    .zip(criteria.iter())
                    .map(|(level, description)| format!("{level}: {description}"))
                    .collect::<Vec<_>>()
                    .join("; "),
                _ => levels.join(", "),
            };
            parts.push(format!("Scale: {rendered}"));
        }
    }
    parts.join("\n")
}

/// `build_option_prompt`：选项文本（**不含 state**），用于 option-scoring 头。
///
/// `option` 不在 `spec.options` 中时报 `INVALID_QUESTION`；仅当 criteria 存在且
/// 该选项描述非空时追加 `Means: {desc}` 行。
pub fn build_option_prompt<S: ChoicePromptSpec + ?Sized>(
    spec: &S,
    option: &str,
) -> Result<String, GscDecisionError> {
    let (instructions, options, criteria) = spec
        .choice_prompt_parts()
        .ok_or_else(|| invalid_question("build_option_prompt requires a choice question spec"))?;
    if !options.iter().any(|candidate| candidate == option) {
        let rendered_option = python_str_repr(option);
        let rendered_options = python_list_repr(options);
        return Err(invalid_question(format!(
            "option {rendered_option} not in {rendered_options}"
        )));
    }
    let mut parts = vec![
        format!("Question: {instructions}"),
        format!("Option: {option}"),
    ];
    if let Some(description) = criteria
        .and_then(|criteria| criteria.get(option))
        .filter(|description| !description.is_empty())
    {
        parts.push(format!("Means: {description}"));
    }
    Ok(parts.join("\n"))
}

/// `questions_signature`：`sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False))[:16]`。
///
/// 键顺序无关、options/levels 顺序敏感；使用 [`python_json_dumps`] 的 Python 默认
/// 分隔符（`", "` / `": "`）。
pub fn questions_signature(questions: &IndexMap<String, QuestionSpec>) -> String {
    signature_hex(&signature_payload(questions, false))
}

/// `template_signature`：choice 去掉 options/criteria，其余同；score 保留 levels。
pub fn template_signature(questions: &IndexMap<String, QuestionSpec>) -> String {
    signature_hex(&signature_payload(questions, true))
}

fn signature_payload(questions: &IndexMap<String, QuestionSpec>, template: bool) -> Value {
    let mut payload = Map::new();
    for (name, spec) in questions {
        let data = if template {
            match spec {
                QuestionSpec::Choice { instructions, .. } => {
                    let mut choice = Map::new();
                    choice.insert("type".to_string(), Value::String("choice".to_string()));
                    choice.insert(
                        "instructions".to_string(),
                        Value::String(instructions.clone()),
                    );
                    Value::Object(choice)
                }
                _ => spec_to_dict(spec),
            }
        } else {
            spec_to_dict(spec)
        };
        payload.insert(name.clone(), data);
    }
    Value::Object(payload)
}

fn signature_hex(payload: &Value) -> String {
    let blob = python_json_dumps(payload);
    let digest = Sha256::digest(blob.as_bytes());
    hex::encode(&digest.as_slice()[..8])
}

/// 按 Python `json.dumps(value, sort_keys=True, ensure_ascii=False)` 的**默认分隔符**
/// 序列化：对象键按 Unicode 码点递归排序（UTF-8 字节序与码点序一致），数组保持
/// 顺序，条目分隔符 `", "`，键值分隔符 `": "`；字符串仅转义 `"`、`\` 与
/// U+0000..U+001F（`\b`/`\f`/`\n`/`\r`/`\t`，其余 `\u00xx`）；
/// `null`/`true`/`false`；整数按十进制、浮点按 Python `repr` 规则输出。
///
/// 该格式是 `questions_signature`/`template_signature` 的字节级契约，
/// 不要替换为紧凑分隔符。
pub fn python_json_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_python_json(value, &mut out);
    out
}

fn write_python_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&py_number_to_string(number)),
        Value::String(text) => write_python_json_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            // Python str 排序按 Unicode 码点；对合法 UTF-8，字节序与码点序一致。
            entries.sort_by(|left, right| left.0.cmp(right.0));
            out.push('{');
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_json_string(key, out);
                out.push_str(": ");
                write_python_json(item, out);
            }
            out.push('}');
        }
    }
}

fn write_python_json_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {
                let code = ch as u32;
                out.push_str(&format!("\\u{code:04x}"));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
}

fn py_number_to_string(number: &Number) -> String {
    if let Some(value) = number.as_i64() {
        return value.to_string();
    }
    if let Some(value) = number.as_u64() {
        return value.to_string();
    }
    match number.as_f64() {
        Some(value) => python_float_repr(value),
        None => number.to_string(),
    }
}

/// Python `repr(float)` 的十进制格式：最短可往返有效数字；指数 `< -4` 或 `>= 16`
/// 用科学计数法（指数带符号、至少两位），其余用定点并保证带小数点（如 `100.0`）。
fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        }
        .to_string();
    }
    let negative = value.is_sign_negative();
    let abs = value.abs();
    if abs == 0.0 {
        return if negative { "-0.0" } else { "0.0" }.to_string();
    }

    let mut shortest: Option<(String, i32)> = None;
    for precision in 0..=16 {
        let rendered = format!("{abs:.precision$e}");
        let roundtrips = rendered
            .parse::<f64>()
            .map(|parsed| parsed == abs)
            .unwrap_or(false);
        if !roundtrips {
            continue;
        }
        if let Some((mantissa, exp_text)) = rendered.split_once('e') {
            if let Ok(parsed_exponent) = exp_text.parse::<i32>() {
                let candidate = mantissa.replace('.', "");
                if !candidate.is_empty() {
                    shortest = Some((candidate, parsed_exponent));
                    break;
                }
            }
        }
    }
    // 有限 binary64 的最短可往返十进制表示不超过 17 位有效数字。
    let Some((digits, exponent)) = shortest else {
        panic!("binary64 shortest decimal representation must round-trip within 17 digits");
    };

    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if !(-4..16).contains(&exponent) {
        let mut chars = digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
            let rest = chars.as_str();
            if !rest.is_empty() {
                out.push('.');
                out.push_str(rest);
            }
        }
        out.push('e');
        if exponent < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        let magnitude = exponent.unsigned_abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    } else if exponent >= 0 {
        let integer_len = (exponent + 1) as usize;
        if digits.len() <= integer_len {
            out.push_str(&digits);
            for _ in digits.len()..integer_len {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            let (head, tail) = digits.split_at(integer_len);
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

/// Python `repr(str)`（用于错误消息中的选项/类型名，与参考实现消息对齐）。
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
            ch if ch.is_ascii_control() => {
                let code = ch as u32;
                rendered.push_str(&format!("\\x{code:02x}"));
            }
            ch => rendered.push(ch),
        }
    }
    rendered.push(quote);
    rendered
}

fn python_list_repr(values: &[String]) -> String {
    let rendered: Vec<String> = values
        .iter()
        .map(String::as_str)
        .map(python_str_repr)
        .collect();
    let joined = rendered.join(", ");
    format!("[{joined}]")
}

fn python_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => python_str_repr(text),
        Value::Number(number) => py_number_to_string(number),
        Value::Array(items) => {
            let rendered: Vec<String> = items.iter().map(python_value_repr).collect();
            let joined = rendered.join(", ");
            format!("[{joined}]")
        }
        Value::Object(map) => {
            let rendered: Vec<String> = map
                .iter()
                .map(|(key, item)| {
                    let rendered_key = python_str_repr(key);
                    let rendered_value = python_value_repr(item);
                    format!("{rendered_key}: {rendered_value}")
                })
                .collect();
            let joined = rendered.join(", ");
            format!("{{{joined}}}")
        }
    }
}

/// 问题规格限额校验（REQ-SEC-LIMITS-1 / ENT-QUESTION-SPEC）。
///
/// 规则：instructions ≤4096 字符；choice options / score levels 为 2..=255 且唯一；
/// 选项/等级/标准文本 ≤1024 字符（按 Unicode 码点计数，与 Python `len` 一致）；
/// noul criteria 恰 2 项（由类型 `[String; 2]` 保证）且文本 ≤1024；
/// choice criteria 键 ⊆ options；score criteria 长度 = levels 长度。
///
/// 与参考实现一致，instructions 允许空字符串（参考 Pydantic 仅设 max_length）；
/// 字段是否必填由请求/加载层表达（`spec_from_dict` 对缺失必填字段报错）。
pub fn validate_question_spec(spec: &QuestionSpec) -> Result<(), GscDecisionError> {
    validate_text_length(
        "instructions",
        spec_instructions(spec),
        DEFAULT_MAX_INSTRUCTIONS_CHARS,
    )?;
    match spec {
        QuestionSpec::Noul { criteria, .. } => {
            if let Some([true_desc, false_desc]) = criteria {
                validate_text_length("noul criteria", true_desc, DEFAULT_MAX_OPTION_CHARS)?;
                validate_text_length("noul criteria", false_desc, DEFAULT_MAX_OPTION_CHARS)?;
            }
        }
        QuestionSpec::Choice {
            options, criteria, ..
        } => {
            validate_choice_values("options", options, DEFAULT_MAX_OPTIONS)?;
            if let Some(criteria) = criteria {
                if criteria.len() > DEFAULT_MAX_OPTIONS {
                    let count = criteria.len();
                    return Err(invalid_question(format!(
                        "choice criteria must have at most {DEFAULT_MAX_OPTIONS} entries, got {count}"
                    )));
                }
                for (option, description) in criteria {
                    if !options.iter().any(|candidate| candidate == option) {
                        let rendered = python_str_repr(option);
                        return Err(invalid_question(format!(
                            "choice criteria keys must be a subset of options; unknown option {rendered}"
                        )));
                    }
                    validate_text_length("choice criteria", description, DEFAULT_MAX_OPTION_CHARS)?;
                }
            }
        }
        QuestionSpec::Score {
            levels, criteria, ..
        } => {
            validate_choice_values("levels", levels, DEFAULT_MAX_OPTIONS)?;
            if let Some(criteria) = criteria {
                if criteria.len() != levels.len() {
                    let got = criteria.len();
                    let expected = levels.len();
                    return Err(invalid_question(format!(
                        "score criteria length must match levels length: got {got}, expected {expected}"
                    )));
                }
                for description in criteria {
                    validate_text_length("score criteria", description, DEFAULT_MAX_OPTION_CHARS)?;
                }
            }
        }
    }
    Ok(())
}

fn validate_text_length(field: &str, text: &str, max_chars: usize) -> Result<(), GscDecisionError> {
    let length = text.chars().count();
    if length > max_chars {
        return Err(invalid_question(format!(
            "{field} must be at most {max_chars} characters, got {length}"
        )));
    }
    Ok(())
}

fn validate_choice_values(
    field: &str,
    values: &[String],
    max_items: usize,
) -> Result<(), GscDecisionError> {
    if values.len() < MIN_OPTIONS_OR_LEVELS {
        let count = values.len();
        return Err(invalid_question(format!(
            "{field} must have at least {MIN_OPTIONS_OR_LEVELS} items, got {count}"
        )));
    }
    if values.len() > max_items {
        let count = values.len();
        return Err(invalid_question(format!(
            "{field} must have at most {max_items} items, got {count}"
        )));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(values.len());
    for value in values {
        if !seen.insert(value.as_str()) {
            let rendered = python_list_repr(values);
            return Err(invalid_question(format!(
                "{field} must be unique; got {rendered}"
            )));
        }
        validate_text_length(field, value, DEFAULT_MAX_OPTION_CHARS)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn noul(instructions: &str, criteria: Option<(&str, &str)>) -> QuestionSpec {
        QuestionSpec::Noul {
            instructions: instructions.to_string(),
            criteria: criteria
                .map(|(true_desc, false_desc)| [true_desc.to_string(), false_desc.to_string()]),
        }
    }

    fn choice(
        instructions: &str,
        options: &[&str],
        criteria: Option<&[(&str, &str)]>,
    ) -> QuestionSpec {
        QuestionSpec::Choice {
            instructions: instructions.to_string(),
            options: options.iter().map(|option| (*option).to_string()).collect(),
            criteria: criteria.map(|entries| {
                entries
                    .iter()
                    .map(|(option, description)| {
                        ((*option).to_string(), (*description).to_string())
                    })
                    .collect::<IndexMap<String, String>>()
            }),
        }
    }

    fn score(instructions: &str, levels: &[&str], criteria: Option<&[&str]>) -> QuestionSpec {
        QuestionSpec::Score {
            instructions: instructions.to_string(),
            levels: levels.iter().map(|level| (*level).to_string()).collect(),
            criteria: criteria
                .map(|entries| entries.iter().map(|item| (*item).to_string()).collect()),
        }
    }

    fn questions(entries: &[(&str, QuestionSpec)]) -> IndexMap<String, QuestionSpec> {
        entries
            .iter()
            .map(|(name, spec)| ((*name).to_string(), spec.clone()))
            .collect()
    }

    #[test]
    fn spec_to_dict_matches_reference_json() {
        let cases = [
            (
                noul("Is it good?", Some(("good thing", "bad thing"))),
                r#"{"criteria": ["good thing", "bad thing"], "instructions": "Is it good?", "type": "noul"}"#,
            ),
            (
                noul("Is it good?", None),
                r#"{"criteria": null, "instructions": "Is it good?", "type": "noul"}"#,
            ),
            (
                choice(
                    "Pick one",
                    &["a", "b", "c"],
                    Some(&[("a", "first"), ("b", "second")]),
                ),
                r#"{"criteria": {"a": "first", "b": "second"}, "instructions": "Pick one", "options": ["a", "b", "c"], "type": "choice"}"#,
            ),
            (
                choice("Pick one", &["a", "b", "c"], None),
                r#"{"criteria": null, "instructions": "Pick one", "options": ["a", "b", "c"], "type": "choice"}"#,
            ),
            (
                score("Grade it", &["low", "mid", "high"], Some(&["l", "m", "h"])),
                r#"{"criteria": ["l", "m", "h"], "instructions": "Grade it", "levels": ["low", "mid", "high"], "type": "score"}"#,
            ),
            (
                score("Grade it", &["low", "mid", "high"], None),
                r#"{"criteria": null, "instructions": "Grade it", "levels": ["low", "mid", "high"], "type": "score"}"#,
            ),
        ];
        for (spec, expected) in cases {
            assert_eq!(python_json_dumps(&spec_to_dict(&spec)), expected);
        }
    }

    #[test]
    fn spec_to_dict_treats_empty_criteria_as_null() {
        let mut empty_choice = choice("q", &["a", "b"], None);
        if let QuestionSpec::Choice { criteria, .. } = &mut empty_choice {
            *criteria = Some(IndexMap::new());
        }
        assert_eq!(
            python_json_dumps(&spec_to_dict(&empty_choice)),
            r#"{"criteria": null, "instructions": "q", "options": ["a", "b"], "type": "choice"}"#
        );

        let mut empty_score = score("q", &["l1", "l2"], None);
        if let QuestionSpec::Score { criteria, .. } = &mut empty_score {
            *criteria = Some(Vec::new());
        }
        assert_eq!(
            python_json_dumps(&spec_to_dict(&empty_score)),
            r#"{"criteria": null, "instructions": "q", "levels": ["l1", "l2"], "type": "score"}"#
        );
    }

    #[test]
    fn spec_to_dict_preserves_field_and_criteria_insertion_order() {
        let spec = choice("Pick one", &["a", "b"], Some(&[("b", "B"), ("a", "A")]));
        let Value::Object(object) = spec_to_dict(&spec) else {
            panic!("spec_to_dict must return an object");
        };
        let keys: Vec<&str> = object.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["type", "instructions", "options", "criteria"]);
        let Some(Value::Object(criteria)) = object.get("criteria") else {
            panic!("choice criteria must be an object");
        };
        let criteria_keys: Vec<&str> = criteria.keys().map(String::as_str).collect();
        assert_eq!(criteria_keys, vec!["b", "a"]);
    }

    #[test]
    fn spec_from_dict_roundtrip_all_types_with_criteria() {
        let specs = [
            noul("q", Some(("yes", "no"))),
            choice("q", &["a", "b"], Some(&[("a", "A"), ("b", "B")])),
            score("q", &["low", "high"], Some(&["L", "H"])),
        ];
        for spec in specs {
            let value = spec_to_dict(&spec);
            let parsed = spec_from_dict(&value).expect("spec_from_dict roundtrip");
            assert_eq!(parsed, spec);
        }
    }

    #[test]
    fn spec_from_dict_roundtrip_all_types_without_criteria() {
        let specs = [
            noul("q", None),
            choice("q", &["a", "b"], None),
            score("q", &["l", "h"], None),
        ];
        for spec in specs {
            let value = spec_to_dict(&spec);
            let parsed = spec_from_dict(&value).expect("spec_from_dict roundtrip");
            assert_eq!(parsed, spec);
        }
    }

    #[test]
    fn spec_from_dict_treats_falsy_criteria_as_none() {
        let cases = [
            (
                json!({"type": "noul", "instructions": "q"}),
                noul("q", None),
            ),
            (
                json!({"type": "noul", "instructions": "q", "criteria": null}),
                noul("q", None),
            ),
            (
                json!({"type": "noul", "instructions": "q", "criteria": []}),
                noul("q", None),
            ),
            (
                json!({"type": "noul", "instructions": "q", "criteria": ""}),
                noul("q", None),
            ),
            (
                json!({"type": "choice", "instructions": "q", "options": ["a", "b"]}),
                choice("q", &["a", "b"], None),
            ),
            (
                json!({"type": "choice", "instructions": "q", "options": ["a", "b"], "criteria": null}),
                choice("q", &["a", "b"], None),
            ),
            (
                json!({"type": "choice", "instructions": "q", "options": ["a", "b"], "criteria": {}}),
                choice("q", &["a", "b"], None),
            ),
            (
                json!({"type": "choice", "instructions": "q", "options": ["a", "b"], "criteria": []}),
                choice("q", &["a", "b"], None),
            ),
            (
                json!({"type": "score", "instructions": "q", "levels": ["a", "b"]}),
                score("q", &["a", "b"], None),
            ),
            (
                json!({"type": "score", "instructions": "q", "levels": ["a", "b"], "criteria": null}),
                score("q", &["a", "b"], None),
            ),
            (
                json!({"type": "score", "instructions": "q", "levels": ["a", "b"], "criteria": []}),
                score("q", &["a", "b"], None),
            ),
        ];
        for (data, expected) in cases {
            let parsed = spec_from_dict(&data).expect("spec_from_dict");
            assert_eq!(parsed, expected);
        }
    }

    #[test]
    fn spec_from_dict_preserves_option_and_criteria_order() {
        let data = json!({
            "type": "choice",
            "instructions": "q",
            "options": ["b", "a"],
            "criteria": {"b": "B", "a": "A"}
        });
        match spec_from_dict(&data).expect("choice spec") {
            QuestionSpec::Choice {
                options, criteria, ..
            } => {
                assert_eq!(options, vec!["b".to_string(), "a".to_string()]);
                let criteria = criteria.expect("criteria present");
                let keys: Vec<&str> = criteria.keys().map(String::as_str).collect();
                assert_eq!(keys, vec!["b", "a"]);
            }
            other => panic!("expected choice spec, got {other:?}"),
        }
    }

    #[test]
    fn spec_from_dict_rejects_unknown_type_and_missing_fields() {
        let err = spec_from_dict(&json!({"type": "bogus"})).expect_err("unknown type");
        assert_eq!(err.code, ErrorCode::InvalidQuestion);
        assert_eq!(err.message, "unsupported question type: 'bogus'");

        for data in [
            json!({}),
            json!({"type": "noul"}),
            json!({"type": "choice", "instructions": "q"}),
            json!({"type": "score", "instructions": "q"}),
            json!(["noul"]),
        ] {
            let err = spec_from_dict(&data).expect_err("missing/invalid field");
            assert_eq!(err.code, ErrorCode::InvalidQuestion);
        }
    }

    #[test]
    fn spec_from_dict_rejects_bad_criteria_shape() {
        let bad = [
            json!({"type": "noul", "instructions": "q", "criteria": ["only-one"]}),
            json!({"type": "noul", "instructions": "q", "criteria": ["a", "b", "c"]}),
            json!({"type": "noul", "instructions": "q", "criteria": "ab"}),
            json!({"type": "choice", "instructions": "q", "options": ["a", "b"], "criteria": "bad"}),
            json!({"type": "choice", "instructions": "q", "options": [1, 2]}),
            json!({"type": "score", "instructions": "q", "levels": ["a", "b"], "criteria": {"a": "A"}}),
        ];
        for data in bad {
            let err = spec_from_dict(&data).expect_err("invalid criteria shape");
            assert_eq!(err.code, ErrorCode::InvalidQuestion);
        }
    }

    #[test]
    fn python_json_dumps_matches_python_reference() {
        let nested = json!({"z": "end", "a": {"y": [1, "x", null], "b": true}});
        assert_eq!(
            python_json_dumps(&nested),
            r#"{"a": {"b": true, "y": [1, "x", null]}, "z": "end"}"#
        );

        let unicode_keys = json!({"中": 4, "é": 1, "z": 2, "a": 5, "Ω": 3});
        assert_eq!(
            python_json_dumps(&unicode_keys),
            r#"{"a": 5, "z": 2, "é": 1, "Ω": 3, "中": 4}"#
        );
    }

    #[test]
    fn python_json_dumps_escapes_strings_like_python() {
        let controls =
            Value::String("\"\\\u{0}\u{1}\u{8}\u{9}\u{a}\u{b}\u{c}\u{d}\u{1f}".to_string());
        assert_eq!(
            python_json_dumps(&controls),
            r#""\"\\\u0000\u0001\b\t\n\u000b\f\r\u001f""#
        );

        let unicode = Value::String("/\u{7f}\u{2028}\u{2029}é中😀".to_string());
        assert_eq!(
            python_json_dumps(&unicode),
            "\"/\u{7f}\u{2028}\u{2029}é中😀\""
        );
    }

    #[test]
    fn python_json_dumps_formats_numbers_like_python_repr() {
        let object = json!({
            "a": 1.0,
            "b": 1.5,
            "c": 1e20,
            "d": 1e-7,
            "e": true,
            "f": false,
            "g": null
        });
        assert_eq!(
            python_json_dumps(&object),
            r#"{"a": 1.0, "b": 1.5, "c": 1e+20, "d": 1e-07, "e": true, "f": false, "g": null}"#
        );

        let floats = json!([
            1e15,
            1e16,
            1e-4,
            1e-5,
            1.25e-7,
            0.1,
            -0.0,
            1234567890123456.0,
            9.999999999999998e15
        ]);
        assert_eq!(
            python_json_dumps(&floats),
            "[1000000000000000.0, 1e+16, 0.0001, 1e-05, 1.25e-07, 0.1, -0.0, 1234567890123456.0, 9999999999999998.0]"
        );

        let integers = json!({
            "big": 12345678901234567890u64,
            "neg": -42,
            "zero": 0
        });
        assert_eq!(
            python_json_dumps(&integers),
            r#"{"big": 12345678901234567890, "neg": -42, "zero": 0}"#
        );
    }

    #[test]
    fn questions_signature_matches_python_fixtures() {
        let main = questions(&[
            (
                "is_good",
                noul("Is it good?", Some(("good thing", "bad thing"))),
            ),
            (
                "pick",
                choice(
                    "Pick one",
                    &["a", "b", "c"],
                    Some(&[("a", "first"), ("b", "second")]),
                ),
            ),
            (
                "grade",
                score("Grade it", &["low", "mid", "high"], Some(&["l", "m", "h"])),
            ),
        ]);
        assert_eq!(questions_signature(&main), "e4f6bbdf61f688a1");
        assert_eq!(template_signature(&main), "3b3b16f46cf7ff2a");

        let noul_no = questions(&[("is_good", noul("Is it good?", None))]);
        assert_eq!(questions_signature(&noul_no), "799292329cfce2b2");
        assert_eq!(template_signature(&noul_no), "799292329cfce2b2");

        let choice_no = questions(&[("pick", choice("Pick one", &["a", "b", "c"], None))]);
        assert_eq!(questions_signature(&choice_no), "e4c4638d7a68f511");
        assert_eq!(template_signature(&choice_no), "9ad8730ad7059b9a");

        let score_no = questions(&[("grade", score("Grade it", &["low", "mid", "high"], None))]);
        assert_eq!(questions_signature(&score_no), "f0b188ae801c2c6f");
        assert_eq!(template_signature(&score_no), "f0b188ae801c2c6f");

        let escaped = questions(&[
            ("z", noul("é \"же\" \\ ?", Some(("да", "нет")))),
            (
                "a",
                choice("Pick\none", &["x", "y"], Some(&[("x", "1"), ("y", "2")])),
            ),
            ("m", score("s", &["l1", "l2"], Some(&["d1", "d2"]))),
        ]);
        assert_eq!(questions_signature(&escaped), "25e1a406ade49bdc");
        assert_eq!(template_signature(&escaped), "f0a5b96140d188b3");

        let pick_with_criteria = questions(&[(
            "pick",
            choice(
                "Pick one",
                &["a", "b", "c"],
                Some(&[("a", "first"), ("b", "second")]),
            ),
        )]);
        assert_eq!(questions_signature(&pick_with_criteria), "4da6974adbf69d0a");
        assert_eq!(template_signature(&pick_with_criteria), "9ad8730ad7059b9a");

        let team_billing_first = questions(&[(
            "team",
            choice(
                "Who?",
                &["billing", "technical"],
                Some(&[("billing", "money"), ("technical", "errors")]),
            ),
        )]);
        let team_technical_first = questions(&[(
            "team",
            choice(
                "Who?",
                &["billing", "technical"],
                Some(&[("technical", "errors"), ("billing", "money")]),
            ),
        )]);
        assert_eq!(questions_signature(&team_billing_first), "b764af74668e98b7");
        assert_eq!(
            questions_signature(&team_technical_first),
            "b764af74668e98b7"
        );
        assert_eq!(template_signature(&team_billing_first), "f8d6ac34b18e6dcf");

        let unscoped_team = questions(&[(
            "t",
            choice(
                "Who?",
                &["billing", "technical"],
                Some(&[("technical", "errors"), ("billing", "money")]),
            ),
        )]);
        assert_eq!(questions_signature(&unscoped_team), "c4ebe754c73faeea");
        assert_eq!(template_signature(&unscoped_team), "70cf81a28caf6983");

        let chinese = questions(&[
            ("问题", noul("是?", Some(("对", "错")))),
            ("b", choice("选", &["甲", "乙"], None)),
        ]);
        assert_eq!(questions_signature(&chinese), "730a319053add9b2");
        assert_eq!(template_signature(&chinese), "d7fe6868122d095d");

        let control = questions(&[("x", noul("line1\nline2\t\"q\"", Some(("a", "b"))))]);
        assert_eq!(questions_signature(&control), "f26df4562218d0d9");
        assert_eq!(template_signature(&control), "f26df4562218d0d9");

        let noul_criteria =
            questions(&[("n", noul("Is it good?", Some(("good thing", "bad thing"))))]);
        assert_eq!(questions_signature(&noul_criteria), "12d3837a25637eeb");
        assert_eq!(template_signature(&noul_criteria), "12d3837a25637eeb");

        let score_criteria = questions(&[("g", score("Grade it", &["a", "b"], Some(&["x", "y"])))]);
        assert_eq!(questions_signature(&score_criteria), "8a08ce8ff31df090");
        assert_eq!(template_signature(&score_criteria), "8a08ce8ff31df090");

        let score_two_levels = questions(&[("g", score("Grade it", &["a", "b"], None))]);
        assert_eq!(questions_signature(&score_two_levels), "dadedf5d3ad4c5bf");
        assert_eq!(template_signature(&score_two_levels), "dadedf5d3ad4c5bf");

        let empty = IndexMap::new();
        assert_eq!(questions_signature(&empty), "44136fa355b3678a");
        assert_eq!(template_signature(&empty), "44136fa355b3678a");
    }

    #[test]
    fn questions_signature_is_order_independent_but_option_order_sensitive() {
        let forward = questions(&[
            ("u", noul("a", None)),
            ("c", choice("b", &["x", "y"], None)),
        ]);
        let reversed = questions(&[
            ("c", choice("b", &["x", "y"], None)),
            ("u", noul("a", None)),
        ]);
        assert_eq!(questions_signature(&forward), "eda359bd6a3a694e");
        assert_eq!(
            questions_signature(&forward),
            questions_signature(&reversed)
        );
        assert_eq!(template_signature(&forward), template_signature(&reversed));

        let swapped_options = questions(&[("c", choice("b", &["y", "x"], None))]);
        assert_ne!(
            questions_signature(&forward),
            questions_signature(&swapped_options)
        );
        assert_eq!(
            questions_signature(&questions(&[("c", choice("b", &["x", "y"], None))])),
            "b69a0a8a76443e50"
        );
        assert_eq!(
            questions_signature(&questions(&[("c", choice("b", &["y", "x"], None))])),
            "58dfd9f9765babe9"
        );

        let instructions_a = questions(&[("u", noul("a", None))]);
        let instructions_b = questions(&[("u", noul("b", None))]);
        assert_ne!(
            questions_signature(&instructions_a),
            questions_signature(&instructions_b)
        );
    }

    #[test]
    fn template_signature_removes_choice_options_and_criteria_but_keeps_others() {
        let choice_base = questions(&[("c", choice("Pick one", &["a", "b", "c"], None))]);
        let choice_with_criteria = questions(&[(
            "c",
            choice("Pick one", &["a", "b", "c"], Some(&[("a", "x")])),
        )]);
        let choice_other_options = questions(&[("c", choice("Pick one", &["x", "y"], None))]);
        assert_eq!(template_signature(&choice_base), "2dd5bdde68a0605c");
        assert_eq!(
            template_signature(&choice_with_criteria),
            "2dd5bdde68a0605c"
        );
        assert_eq!(
            template_signature(&choice_other_options),
            "2dd5bdde68a0605c"
        );
        assert_ne!(
            questions_signature(&choice_base),
            questions_signature(&choice_other_options)
        );

        let noul_no = questions(&[("n", noul("Is it good?", None))]);
        let noul_with = questions(&[("n", noul("Is it good?", Some(("good thing", "bad thing"))))]);
        assert_eq!(template_signature(&noul_no), "103199cb8ead8753");
        assert_eq!(template_signature(&noul_with), "12d3837a25637eeb");

        let score_a = questions(&[("g", score("Grade it", &["a", "b"], None))]);
        let score_abc = questions(&[("g", score("Grade it", &["a", "b", "c"], None))]);
        assert_eq!(template_signature(&score_a), "dadedf5d3ad4c5bf");
        assert_ne!(template_signature(&score_a), template_signature(&score_abc));
    }

    #[test]
    fn signature_payload_uses_python_default_separators() {
        let q = questions(&[
            (
                "is_good",
                noul("Is it good?", Some(("good thing", "bad thing"))),
            ),
            (
                "pick",
                choice(
                    "Pick one",
                    &["a", "b", "c"],
                    Some(&[("a", "first"), ("b", "second")]),
                ),
            ),
            (
                "grade",
                score("Grade it", &["low", "mid", "high"], Some(&["l", "m", "h"])),
            ),
        ]);
        assert_eq!(
            python_json_dumps(&signature_payload(&q, false)),
            r#"{"grade": {"criteria": ["l", "m", "h"], "instructions": "Grade it", "levels": ["low", "mid", "high"], "type": "score"}, "is_good": {"criteria": ["good thing", "bad thing"], "instructions": "Is it good?", "type": "noul"}, "pick": {"criteria": {"a": "first", "b": "second"}, "instructions": "Pick one", "options": ["a", "b", "c"], "type": "choice"}}"#
        );
    }

    #[test]
    fn build_prompt_matches_reference_for_core_fixture() {
        let is_good = noul("Is it good?", Some(("good thing", "bad thing")));
        assert_eq!(
            build_prompt("hello world", &is_good),
            "State: hello world\nQuestion: Is it good?\nTrue means: good thing. False means: bad thing."
        );

        let is_good_plain = noul("Is it good?", None);
        assert_eq!(
            build_prompt("hello world", &is_good_plain),
            "State: hello world\nQuestion: Is it good?"
        );

        let pick = choice(
            "Pick one",
            &["a", "b", "c"],
            Some(&[("a", "first"), ("b", "second")]),
        );
        assert_eq!(
            build_prompt("hello world", &pick),
            "State: hello world\nQuestion: Pick one\nOptions: a: first; b: second; c"
        );

        let pick_plain = choice("Pick one", &["a", "b", "c"], None);
        assert_eq!(
            build_prompt("hello world", &pick_plain),
            "State: hello world\nQuestion: Pick one\nOptions: a, b, c"
        );

        let grade = score("Grade it", &["low", "mid", "high"], Some(&["l", "m", "h"]));
        assert_eq!(
            build_prompt("hello world", &grade),
            "State: hello world\nQuestion: Grade it\nScale: low: l; mid: m; high: h"
        );

        let grade_plain = score("Grade it", &["low", "mid", "high"], None);
        assert_eq!(
            build_prompt("hello world", &grade_plain),
            "State: hello world\nQuestion: Grade it\nScale: low, mid, high"
        );
    }

    #[test]
    fn build_prompt_matches_reference_edge_cases() {
        let mut empty_choice_criteria = choice("q", &["a", "b"], None);
        if let QuestionSpec::Choice { criteria, .. } = &mut empty_choice_criteria {
            *criteria = Some(IndexMap::new());
        }
        assert_eq!(
            build_prompt("s", &empty_choice_criteria),
            "State: s\nQuestion: q\nOptions: a, b"
        );

        let empty_values = choice("q", &["a", "b"], Some(&[("a", ""), ("b", "")]));
        assert_eq!(
            build_prompt("s", &empty_values),
            "State: s\nQuestion: q\nOptions: a; b"
        );

        let colon_values = choice("q", &["a", "b"], Some(&[("a", "x: "), ("b", "y:")]));
        assert_eq!(
            build_prompt("s", &colon_values),
            "State: s\nQuestion: q\nOptions: a: x; b: y"
        );

        let partial = choice("q", &["a", "b"], Some(&[("b", "B")]));
        assert_eq!(
            build_prompt("s", &partial),
            "State: s\nQuestion: q\nOptions: a; b: B"
        );

        let option_colon = choice("q", &["a: ", "b"], Some(&[("a: ", "X")]));
        assert_eq!(
            build_prompt("s", &option_colon),
            "State: s\nQuestion: q\nOptions: a: : X; b"
        );

        let stripped_values = choice("q", &["a", "b"], Some(&[("a", ":::"), ("b", " ")]));
        assert_eq!(
            build_prompt("s", &stripped_values),
            "State: s\nQuestion: q\nOptions: a; b"
        );

        let score_zip_short = score("q", &["l1", "l2", "l3"], Some(&["d1"]));
        assert_eq!(
            build_prompt("s", &score_zip_short),
            "State: s\nQuestion: q\nScale: l1: d1"
        );

        let score_zip_long = score("q", &["l1"], Some(&["d1", "d2"]));
        assert_eq!(
            build_prompt("s", &score_zip_long),
            "State: s\nQuestion: q\nScale: l1: d1"
        );

        let mut score_empty_criteria = score("q", &["l1", "l2"], None);
        if let QuestionSpec::Score { criteria, .. } = &mut score_empty_criteria {
            *criteria = Some(Vec::new());
        }
        assert_eq!(
            build_prompt("s", &score_empty_criteria),
            "State: s\nQuestion: q\nScale: l1, l2"
        );

        let score_unicode = score("q", &["低", "高"], Some(&["坏", "好"]));
        assert_eq!(
            build_prompt("s", &score_unicode),
            "State: s\nQuestion: q\nScale: 低: 坏; 高: 好"
        );

        let noul_empty = noul("q", Some(("", "")));
        assert_eq!(
            build_prompt("s", &noul_empty),
            "State: s\nQuestion: q\nTrue means: . False means: ."
        );

        let choice_unicode = choice("谁?", &["甲", "乙"], Some(&[("甲", "第一个")]));
        assert_eq!(
            build_prompt("状态", &choice_unicode),
            "State: 状态\nQuestion: 谁?\nOptions: 甲: 第一个; 乙"
        );
    }

    #[test]
    fn build_prompt_preserves_state_verbatim() {
        let spec = noul("Q", None);
        assert_eq!(build_prompt("", &spec), "State: \nQuestion: Q");
        assert_eq!(
            build_prompt("a\nb  c ", &spec),
            "State: a\nb  c \nQuestion: Q"
        );
    }

    #[test]
    fn build_option_prompt_matches_reference() {
        let spec = choice(
            "Pick one",
            &["a", "b", "c"],
            Some(&[("a", "first"), ("b", "second")]),
        );
        assert_eq!(
            build_option_prompt(&spec, "a").expect("option prompt"),
            "Question: Pick one\nOption: a\nMeans: first"
        );
        assert_eq!(
            build_option_prompt(&spec, "c").expect("option prompt"),
            "Question: Pick one\nOption: c"
        );

        let plain = choice("Pick one", &["a", "b", "c"], None);
        assert_eq!(
            build_option_prompt(&plain, "b").expect("option prompt"),
            "Question: Pick one\nOption: b"
        );

        let empty_values = choice("q", &["a", "b"], Some(&[("a", ""), ("b", "")]));
        assert_eq!(
            build_option_prompt(&empty_values, "a").expect("option prompt"),
            "Question: q\nOption: a"
        );

        let rendered = build_option_prompt(&spec, "a").expect("option prompt");
        assert!(!rendered.contains("State:"));
    }

    #[test]
    fn build_option_prompt_rejects_unknown_option() {
        let spec = choice(
            "Pick one",
            &["a", "b", "c"],
            Some(&[("a", "first"), ("b", "second")]),
        );
        let err = build_option_prompt(&spec, "z").expect_err("unknown option");
        assert_eq!(err.code, ErrorCode::InvalidQuestion);
        assert_eq!(err.message, "option 'z' not in ['a', 'b', 'c']");
    }

    #[test]
    fn build_option_prompt_accepts_choice_spec_and_rejects_non_choice() {
        let choice_spec = ChoiceSpec {
            instructions: "Pick one".to_string(),
            options: vec!["a".to_string(), "b".to_string()],
            criteria: Some(
                [("a".to_string(), "first".to_string())]
                    .into_iter()
                    .collect(),
            ),
        };
        assert_eq!(
            build_option_prompt(&choice_spec, "a").expect("option prompt"),
            "Question: Pick one\nOption: a\nMeans: first"
        );

        let as_question: QuestionSpec = choice_spec.into();
        assert_eq!(
            build_option_prompt(&as_question, "b").expect("option prompt"),
            "Question: Pick one\nOption: b"
        );

        let converted = ChoiceSpec::try_from(&as_question).expect("choice conversion");
        assert_eq!(converted.instructions, "Pick one");
        assert_eq!(converted.options, vec!["a".to_string(), "b".to_string()]);

        let non_choice = noul("q", None);
        let conversion_err = ChoiceSpec::try_from(&non_choice).expect_err("non-choice");
        assert_eq!(conversion_err.code, ErrorCode::InvalidQuestion);

        let err = build_option_prompt(&non_choice, "a").expect_err("non-choice prompt");
        assert_eq!(err.code, ErrorCode::InvalidQuestion);
    }

    #[test]
    fn validate_question_spec_accepts_valid_specs() {
        let valid = [
            noul("Is it good?", None),
            noul("Is it good?", Some(("yes", "no"))),
            choice("Pick", &["a", "b"], None),
            choice("Pick", &["a", "b"], Some(&[("a", "A")])),
            score("Grade", &["low", "high"], None),
            score("Grade", &["low", "high"], Some(&["L", "H"])),
        ];
        for spec in valid {
            assert!(
                validate_question_spec(&spec).is_ok(),
                "expected valid spec: {spec:?}"
            );
        }

        let mut empty_choice_criteria = choice("Pick", &["a", "b"], None);
        if let QuestionSpec::Choice { criteria, .. } = &mut empty_choice_criteria {
            *criteria = Some(IndexMap::new());
        }
        assert!(validate_question_spec(&empty_choice_criteria).is_ok());
    }

    #[test]
    fn validate_question_spec_enforces_instructions_limit_by_chars() {
        let max_instructions = "x".repeat(DEFAULT_MAX_INSTRUCTIONS_CHARS);
        assert!(validate_question_spec(&noul(max_instructions.as_str(), None)).is_ok());

        let over_instructions = "x".repeat(DEFAULT_MAX_INSTRUCTIONS_CHARS + 1);
        let err = validate_question_spec(&noul(over_instructions.as_str(), None))
            .expect_err("instructions over limit");
        assert_eq!(err.code, ErrorCode::InvalidQuestion);

        let unicode_limit = "中".repeat(DEFAULT_MAX_INSTRUCTIONS_CHARS);
        assert!(validate_question_spec(&noul(unicode_limit.as_str(), None)).is_ok());
        let unicode_over = "中".repeat(DEFAULT_MAX_INSTRUCTIONS_CHARS + 1);
        assert!(validate_question_spec(&noul(unicode_over.as_str(), None)).is_err());
    }

    #[test]
    fn validate_question_spec_enforces_options_and_levels_limits() {
        assert!(validate_question_spec(&choice("q", &["only"], None)).is_err());
        assert!(validate_question_spec(&score("q", &["only"], None)).is_err());

        let max_options: Vec<String> = (0..DEFAULT_MAX_OPTIONS)
            .map(|index| format!("o{index}"))
            .collect();
        let refs: Vec<&str> = max_options.iter().map(String::as_str).collect();
        assert!(validate_question_spec(&choice("q", &refs, None)).is_ok());

        let over_options: Vec<String> = (0..=DEFAULT_MAX_OPTIONS)
            .map(|index| format!("o{index}"))
            .collect();
        let refs: Vec<&str> = over_options.iter().map(String::as_str).collect();
        assert!(validate_question_spec(&choice("q", &refs, None)).is_err());

        let max_levels: Vec<String> = (0..DEFAULT_MAX_OPTIONS)
            .map(|index| format!("l{index}"))
            .collect();
        let refs: Vec<&str> = max_levels.iter().map(String::as_str).collect();
        assert!(validate_question_spec(&score("q", &refs, None)).is_ok());

        let over_levels: Vec<String> = (0..=DEFAULT_MAX_OPTIONS)
            .map(|index| format!("l{index}"))
            .collect();
        let refs: Vec<&str> = over_levels.iter().map(String::as_str).collect();
        assert!(validate_question_spec(&score("q", &refs, None)).is_err());
    }

    #[test]
    fn validate_question_spec_requires_unique_options_and_levels() {
        let err =
            validate_question_spec(&choice("q", &["a", "a"], None)).expect_err("duplicate options");
        assert_eq!(err.code, ErrorCode::InvalidQuestion);

        assert!(validate_question_spec(&score("q", &["a", "a", "b"], None)).is_err());
        assert!(validate_question_spec(&choice("q", &["a", "b", "b"], None)).is_err());
    }

    #[test]
    fn validate_question_spec_enforces_text_limits() {
        let max_text = "x".repeat(DEFAULT_MAX_OPTION_CHARS);
        let over_text = "x".repeat(DEFAULT_MAX_OPTION_CHARS + 1);

        assert!(validate_question_spec(&choice("q", &[max_text.as_str(), "b"], None)).is_ok());
        assert!(validate_question_spec(&choice("q", &[over_text.as_str(), "b"], None)).is_err());
        assert!(validate_question_spec(&score("q", &[max_text.as_str(), "b"], None)).is_ok());
        assert!(validate_question_spec(&score("q", &[over_text.as_str(), "b"], None)).is_err());

        assert!(validate_question_spec(&choice(
            "q",
            &["a", "b"],
            Some(&[("a", max_text.as_str())])
        ))
        .is_ok());
        assert!(validate_question_spec(&choice(
            "q",
            &["a", "b"],
            Some(&[("a", over_text.as_str())])
        ))
        .is_err());

        assert!(
            validate_question_spec(&score("q", &["a", "b"], Some(&[max_text.as_str(), "y"])))
                .is_ok()
        );
        assert!(
            validate_question_spec(&score("q", &["a", "b"], Some(&[over_text.as_str(), "y"])))
                .is_err()
        );

        assert!(validate_question_spec(&noul("q", Some((max_text.as_str(), "no")))).is_ok());
        assert!(validate_question_spec(&noul("q", Some((over_text.as_str(), "no")))).is_err());

        let unicode_limit = "中".repeat(DEFAULT_MAX_OPTION_CHARS);
        let unicode_over = "中".repeat(DEFAULT_MAX_OPTION_CHARS + 1);
        assert!(validate_question_spec(&choice("q", &[unicode_limit.as_str(), "b"], None)).is_ok());
        assert!(validate_question_spec(&choice("q", &[unicode_over.as_str(), "b"], None)).is_err());
    }

    #[test]
    fn validate_question_spec_enforces_choice_criteria_subset() {
        assert!(
            validate_question_spec(&choice("q", &["a", "b"], Some(&[("a", "A"), ("b", "B")])))
                .is_ok()
        );
        let err =
            validate_question_spec(&choice("q", &["a", "b"], Some(&[("a", "A"), ("z", "Z")])))
                .expect_err("criteria key outside options");
        assert_eq!(err.code, ErrorCode::InvalidQuestion);
        assert!(err.message.contains("subset of options"));
    }

    #[test]
    fn validate_question_spec_enforces_score_criteria_length() {
        assert!(validate_question_spec(&score("q", &["a", "b"], Some(&["x", "y"]))).is_ok());
        assert!(validate_question_spec(&score("q", &["a", "b", "c"], Some(&["x", "y"]))).is_err());
        assert!(validate_question_spec(&score("q", &["a", "b"], Some(&["x"]))).is_err());

        let mut empty_criteria = score("q", &["a", "b"], None);
        if let QuestionSpec::Score { criteria, .. } = &mut empty_criteria {
            *criteria = Some(Vec::new());
        }
        assert!(validate_question_spec(&empty_criteria).is_err());
    }
}
