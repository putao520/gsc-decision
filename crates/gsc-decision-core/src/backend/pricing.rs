//! 外部模型价格表：抽象调用单位 -> 美元/次（REQ-CASCADE-USAGE-4-AC04）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/pricing.py`（v1.16.4）。
//! SystemOne 协议不返回 token 数，因此价格按**调用次数**配置：
//! `{models: {name: number | {per_call_usd}}, default_per_call_usd?}`，
//! 也接受扁平 `{name: number}`。价格必须有限且 >= 0；空表报错；未知模型
//! 没有默认价时 `price()` 返回 `None`（服务缺省 `cost_usd` 而不是伪造 0）。
//!
//! 配置非法属于启动错误：使用 [`ErrorCode::RequestInvalid`]，不静默归零。

use std::fs;
use std::path::Path;

use indexmap::IndexMap;
use serde_json::{Map, Number, Value};

use crate::error::{ErrorCode, GscDecisionError};

/// 价格表环境变量名（参考实现 `pricing.DEFAULT_ENV`）。
pub const DEFAULT_ENV: &str = "DECISION_PRICE_TABLE";

fn config_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn python_repr(text: &str) -> String {
    format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
}

fn python_list(items: &[String]) -> String {
    let body = items
        .iter()
        .map(|item| python_repr(item))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{body}]")
}

fn number_value(price: f64) -> Value {
    Number::from_f64(price)
        .map(Value::Number)
        .expect("validated finite price")
}

/// 单个价格条目：数字或 `{per_call_usd: number}`。
fn parse_price(raw: &Value, where_: &str) -> Result<f64, GscDecisionError> {
    let value = match raw {
        Value::Object(map) => {
            let mut unknown: Vec<String> = map
                .keys()
                .filter(|key| key.as_str() != "per_call_usd")
                .cloned()
                .collect();
            if !unknown.is_empty() {
                unknown.sort();
                return Err(config_error(format!(
                    "{where_} has unknown keys: {}",
                    python_list(&unknown)
                )));
            }
            match map.get("per_call_usd") {
                Some(inner) => inner,
                None => {
                    return Err(config_error(format!("{where_} requires 'per_call_usd'")));
                }
            }
        }
        other => other,
    };
    // JSON 布尔在 serde_json 中不是 Number；Python 侧同样把 bool 排除在数字外。
    let price = match value {
        Value::Number(number) => number.as_f64(),
        _ => None,
    };
    let Some(price) = price else {
        return Err(config_error(format!(
            "{where_} must be a number or an object with per_call_usd"
        )));
    };
    if !price.is_finite() || price < 0.0 {
        return Err(config_error(format!(
            "{where_} must be a finite number >= 0"
        )));
    }
    Ok(price)
}

/// Python `Path(text).expanduser()` 的最小等价：展开前导 `~`。
fn expand_user(text: &str) -> String {
    if text == "~" {
        return std::env::var_os("HOME")
            .map(|home| home.to_string_lossy().into_owned())
            .unwrap_or_else(|| text.to_string());
    }
    if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            let home = home.to_string_lossy();
            let trimmed = home.trim_end_matches('/');
            return format!("{trimmed}/{rest}");
        }
    }
    text.to_string()
}

/// 外部模型价格表。
///
/// `models` 保存逐模型单价；`default_per_call_usd` 为未列出模型的兜底价。
/// 两者均可能只存在其一，但不能同时为空。
#[derive(Clone, Debug, PartialEq)]
pub struct PriceTable {
    /// 模型名 -> 每次调用价格（美元）。
    pub models: IndexMap<String, f64>,
    /// 未列出模型的默认单价；`None` 表示未配置。
    pub default_per_call_usd: Option<f64>,
}

impl PriceTable {
    /// 解析 JSON 文本：既可以是已有文件的路径，也可以是 inline JSON 对象。
    ///
    /// 对应参考实现 `PriceTable.from_value` 的字符串分支：
    /// 去空白后为空报错；指向已存在文件则读文件；否则按 JSON 解析。
    pub fn from_text(text: &str) -> Result<Self, GscDecisionError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(config_error("price table is empty"));
        }
        let expanded = expand_user(trimmed);
        let path = Path::new(&expanded);
        let raw = if path.is_file() {
            fs::read_to_string(path).map_err(|error| {
                config_error(format!("cannot read price table {trimmed:?}: {error}"))
            })?
        } else {
            trimmed.to_string()
        };
        let data: Value = serde_json::from_str(&raw)
            .map_err(|_| config_error("price table must be a JSON file or inline JSON object"))?;
        Self::from_parsed(data)
    }

    /// 从文件路径读取并解析价格表。
    pub fn from_path(path: &Path) -> Result<Self, GscDecisionError> {
        let raw = fs::read_to_string(path).map_err(|error| {
            config_error(format!(
                "cannot read price table {}: {error}",
                path.display()
            ))
        })?;
        let data: Value = serde_json::from_str(&raw)
            .map_err(|_| config_error("price table must be a JSON file or inline JSON object"))?;
        Self::from_parsed(data)
    }

    /// 解析已反序列化的 JSON 值：对象按表解析，字符串按路径/inline 文本解析。
    ///
    /// 对应参考实现 `PriceTable.from_value`（Mapping 或路径/文本）。
    pub fn from_value(value: &Value) -> Result<Self, GscDecisionError> {
        match value {
            Value::Object(_) => Self::from_parsed(value.clone()),
            Value::String(text) => Self::from_text(text),
            _ => Err(config_error("price table must be a JSON object")),
        }
    }

    fn from_parsed(data: Value) -> Result<Self, GscDecisionError> {
        let Value::Object(object) = data else {
            return Err(config_error("price table must be a JSON object"));
        };
        let default_raw = object.get("default_per_call_usd").cloned();
        let models_value = if let Some(models) = object.get("models").cloned() {
            let mut extra: Vec<String> = object
                .keys()
                .filter(|key| key.as_str() != "models" && key.as_str() != "default_per_call_usd")
                .cloned()
                .collect();
            if !extra.is_empty() {
                extra.sort();
                return Err(config_error(format!(
                    "price table has unknown top-level keys: {}",
                    python_list(&extra)
                )));
            }
            models
        } else {
            let mut flat = Map::new();
            for (key, value) in &object {
                if key != "default_per_call_usd" {
                    flat.insert(key.clone(), value.clone());
                }
            }
            Value::Object(flat)
        };
        let models_map = match models_value {
            Value::Object(map) => map,
            _ => return Err(config_error("price table 'models' must be an object")),
        };
        let mut models = IndexMap::new();
        for (model, raw_price) in models_map {
            if model.trim().is_empty() {
                return Err(config_error(
                    "model names in a price table must be non-empty strings",
                ));
            }
            let where_ = format!("price for {}", python_repr(&model));
            let price = parse_price(&raw_price, &where_)?;
            models.insert(model, price);
        }
        let default = match default_raw {
            None | Some(Value::Null) => None,
            Some(raw) => Some(parse_price(&raw, "default_per_call_usd")?),
        };
        if models.is_empty() && default.is_none() {
            return Err(config_error(
                "price table is empty: add a model or default_per_call_usd",
            ));
        }
        Ok(Self {
            models,
            default_per_call_usd: default,
        })
    }

    /// 模型每次调用的价格；未列出时返回默认价，仍无则 `None`。
    pub fn price(&self, model: &str) -> Option<f64> {
        self.models
            .get(model)
            .copied()
            .or(self.default_per_call_usd)
    }

    /// `info()["price_table"]` 的回显形状：`{models, default_per_call_usd}`。
    pub fn as_dict(&self) -> Value {
        let mut models = Map::new();
        for (name, price) in &self.models {
            models.insert(name.clone(), number_value(*price));
        }
        let mut out = Map::new();
        out.insert("models".to_string(), Value::Object(models));
        out.insert(
            "default_per_call_usd".to_string(),
            match self.default_per_call_usd {
                Some(price) => number_value(price),
                None => Value::Null,
            },
        );
        Value::Object(out)
    }
}

/// 从 `DECISION_PRICE_TABLE` 值加载价格表；`None` 或空白串表示禁用。
pub fn load_price_table(value: Option<&str>) -> Result<Option<PriceTable>, GscDecisionError> {
    match value {
        None => Ok(None),
        Some(text) if text.trim().is_empty() => Ok(None),
        Some(text) => PriceTable::from_text(text).map(Some),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(tag: &str, contents: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let id = COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "gsc-pricing-test-{}-{}-{}.json",
                std::process::id(),
                id,
                tag
            ));
            fs::write(&path, contents).expect("write temp price table");
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn parses_models_object_and_default() {
        let table = PriceTable::from_text(
            r#"{"models":{"clef-flash":0.00015,"laya":{"per_call_usd":0.0005}},"default_per_call_usd":0.1}"#,
        )
        .expect("valid table");
        assert_eq!(table.price("clef-flash"), Some(0.00015));
        assert_eq!(table.price("laya"), Some(0.0005));
        assert_eq!(table.price("unknown"), Some(0.1));
        assert_eq!(
            table.as_dict(),
            json!({
                "models": {"clef-flash": 0.00015, "laya": 0.0005},
                "default_per_call_usd": 0.1
            })
        );
    }

    #[test]
    fn accepts_flat_mapping_and_default_only() {
        let flat = PriceTable::from_value(&json!({"m": 0.5})).expect("flat table");
        assert_eq!(flat.price("m"), Some(0.5));
        assert_eq!(flat.price("other"), None);
        assert_eq!(
            flat.as_dict(),
            json!({"models": {"m": 0.5}, "default_per_call_usd": null})
        );

        let default_only =
            PriceTable::from_value(&json!({"default_per_call_usd": 0.25})).expect("default only");
        assert_eq!(default_only.price("any"), Some(0.25));
        assert!(default_only.models.is_empty());

        let zero = PriceTable::from_value(&json!({"m": 0})).expect("zero price allowed");
        assert_eq!(zero.price("m"), Some(0.0));
    }

    #[test]
    fn reads_file_and_inline_json() {
        let file = TempFile::new("inline-table", r#"{"models":{"clef-flash":0.0002}}"#);
        let from_text = PriceTable::from_text(&file.path.to_string_lossy()).expect("file via text");
        assert_eq!(from_text.price("clef-flash"), Some(0.0002));
        let from_path = PriceTable::from_path(&file.path).expect("file via path");
        assert_eq!(from_path, from_text);
        let inline = PriceTable::from_text(r#"{"m": 1.5}"#).expect("inline json");
        assert_eq!(inline.price("m"), Some(1.5));
    }

    #[test]
    fn load_price_table_disables_empty_value() {
        assert_eq!(load_price_table(None).expect("none"), None);
        assert_eq!(load_price_table(Some("")).expect("empty"), None);
        assert_eq!(load_price_table(Some("   ")).expect("blank"), None);
        let loaded = load_price_table(Some(r#"{"m":0.1}"#))
            .expect("valid")
            .expect("some table");
        assert_eq!(loaded.price("m"), Some(0.1));
    }

    #[test]
    fn rejects_invalid_tables() {
        let cases = [
            r#"{"m":-0.1}"#,
            r#"{"m":true}"#,
            r#"{"m":"0.1"}"#,
            r#"{"m":null}"#,
            r#"{"m":{"per_call":0.1}}"#,
            r#"{"m":{}}"#,
            r#"{"models":{"a":0.1},"extra":1}"#,
            r#"{"models":[0.1]}"#,
            r#"{"":0.1}"#,
            r#"{"models":{}}"#,
            r#"{}"#,
            r#"[1]"#,
            "not json and not a file",
        ];
        for raw in cases {
            let error = PriceTable::from_text(raw).expect_err(&format!("must reject {raw}"));
            assert_eq!(error.code, ErrorCode::RequestInvalid, "case {raw}");
        }
        let non_object = PriceTable::from_value(&json!([1, 2])).expect_err("array rejected");
        assert!(non_object
            .message
            .contains("price table must be a JSON object"));
        let bad_default = PriceTable::from_value(&json!({"m": 0.1, "default_per_call_usd": -1}))
            .expect_err("default");
        assert!(bad_default.message.contains("default_per_call_usd"));
    }
}
