//! 类型化错误模型与错误码（库内统一错误面）。
//!
//! 错误码、附加字段与消息模板逐项对齐参考实现
//! `~/code/tools/decision-cascade` v1.16.4（`api/server/main.py`、
//! `api/server/limits.py`、`api/server/policy.py`、
//! `docs/en/troubleshooting.md`）的语义面；本库是可内嵌库，不暴露 HTTP 状态码或 HTTP 头。
//!
//! 契约锚：REQ-LIB-ERR-1、REQ-COMPAT-ERRORS-2、REQ-LIB-EMBED-1。
//!
//! JSON 表示说明：参考实现 422 校验错误把 `detail` 数组放在顶层（与 `error`
//! 平级），并非嵌在 `error` 内；本模块以参考实现为准（对拍用）。

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 库错误码集合。
///
/// 序列化为 UPPER_SNAKE 字符串（与 `code_str()` 及参考实现 `error.code` 一致）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    UntrainedHeads,
    ModalityNotSupported,
    PolicyUnsupported,
    PolicyLimitExceeded,
    DecisionLogDisabled,
    DecisionNotFound,
    DecisionExpired,
    IdempotencyConflict,
    QuestionRequired,
    DecisionLogInvalid,
    MediaInvalid,
    RequestInvalid,
    FeedbackLimitExceeded,
    FeedbackUnsupported,
    FeedbackStoreBusy,
    BackendUnavailable,
    InvalidQuestion,
    EngineNotReady,
    EngineShutdown,
    Internal,
}

impl ErrorCode {
    /// 全部错误码（用于遍历、自检与文档/对拍生成）。
    pub const ALL: [ErrorCode; 20] = [
        ErrorCode::UntrainedHeads,
        ErrorCode::ModalityNotSupported,
        ErrorCode::PolicyUnsupported,
        ErrorCode::PolicyLimitExceeded,
        ErrorCode::DecisionLogDisabled,
        ErrorCode::DecisionNotFound,
        ErrorCode::DecisionExpired,
        ErrorCode::IdempotencyConflict,
        ErrorCode::QuestionRequired,
        ErrorCode::DecisionLogInvalid,
        ErrorCode::MediaInvalid,
        ErrorCode::RequestInvalid,
        ErrorCode::FeedbackLimitExceeded,
        ErrorCode::FeedbackUnsupported,
        ErrorCode::FeedbackStoreBusy,
        ErrorCode::BackendUnavailable,
        ErrorCode::InvalidQuestion,
        ErrorCode::EngineNotReady,
        ErrorCode::EngineShutdown,
        ErrorCode::Internal,
    ];

    /// 线缆上的 `error.code` 字符串（UPPER_SNAKE）。
    pub const fn code_str(&self) -> &'static str {
        match self {
            ErrorCode::UntrainedHeads => "UNTRAINED_HEADS",
            ErrorCode::ModalityNotSupported => "MODALITY_NOT_SUPPORTED",
            ErrorCode::PolicyUnsupported => "POLICY_UNSUPPORTED",
            ErrorCode::PolicyLimitExceeded => "POLICY_LIMIT_EXCEEDED",
            ErrorCode::DecisionLogDisabled => "DECISION_LOG_DISABLED",
            ErrorCode::DecisionNotFound => "DECISION_NOT_FOUND",
            ErrorCode::DecisionExpired => "DECISION_EXPIRED",
            ErrorCode::IdempotencyConflict => "IDEMPOTENCY_CONFLICT",
            ErrorCode::QuestionRequired => "QUESTION_REQUIRED",
            ErrorCode::DecisionLogInvalid => "DECISION_LOG_INVALID",
            ErrorCode::MediaInvalid => "MEDIA_INVALID",
            ErrorCode::RequestInvalid => "REQUEST_INVALID",
            ErrorCode::FeedbackLimitExceeded => "FEEDBACK_LIMIT_EXCEEDED",
            ErrorCode::FeedbackUnsupported => "FEEDBACK_UNSUPPORTED",
            ErrorCode::FeedbackStoreBusy => "FEEDBACK_STORE_BUSY",
            ErrorCode::BackendUnavailable => "BACKEND_UNAVAILABLE",
            ErrorCode::InvalidQuestion => "INVALID_QUESTION",
            ErrorCode::EngineNotReady => "ENGINE_NOT_READY",
            ErrorCode::EngineShutdown => "ENGINE_SHUTDOWN",
            ErrorCode::Internal => "INTERNAL",
        }
    }

    /// 从线缆字符串反查错误码（未知值返回 `None`）。
    pub fn from_code_str(value: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|code| code.code_str() == value)
            .cloned()
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code_str())
    }
}

/// 服务/库统一错误类型（REQ-LIB-EMBED-1：`GscDecisionError` 覆盖全部错误码）。
///
/// `message` 不得包含 `state`、图像内容或反馈体；内部错误只暴露异常类名。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("{message}")]
pub struct GscDecisionError {
    pub code: ErrorCode,
    pub message: String,
    pub extra: Option<Map<String, Value>>,
    pub detail: Option<Vec<Value>>,
}

impl GscDecisionError {
    /// 以错误码与消息构造。
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            extra: None,
            detail: None,
        }
    }

    /// 追加 `error` 对象内的附加字段。
    pub fn with_extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra
            .get_or_insert_with(Map::new)
            .insert(key.into(), value);
        self
    }

    /// 追加顶层 `detail` 数组（请求校验错误）。
    pub fn with_detail(mut self, detail: Vec<Value>) -> Self {
        self.detail = Some(detail);
        self
    }

    /// `409 UNTRAINED_HEADS`：附 `signature` 与 `checkpoint_dir`（可为 null）。
    pub fn untrained_heads(signature: impl Into<String>, checkpoint_dir: Option<String>) -> Self {
        let signature: String = signature.into();
        let hint = match checkpoint_dir.as_deref() {
            Some(dir) if !dir.is_empty() => {
                format!("put a trained {signature}.pt into {dir}")
            }
            _ => "set DECISION_CHECKPOINT_DIR with trained heads".to_string(),
        };
        let message = format!(
            "no trained checkpoint for questions signature {}; \
             refusing to serve untrained heads ({hint})",
            py_repr(&signature)
        );
        let mut extra = Map::new();
        extra.insert("signature".to_string(), Value::String(signature));
        extra.insert(
            "checkpoint_dir".to_string(),
            checkpoint_dir.map(Value::String).unwrap_or(Value::Null),
        );
        Self {
            code: ErrorCode::UntrainedHeads,
            message,
            extra: Some(extra),
            detail: None,
        }
    }

    /// `422 MODALITY_NOT_SUPPORTED`：`supported` 与 `requested` 均为排序去重列表。
    pub fn modality_not_supported(
        backend: &str,
        supported: &[String],
        requested: &[String],
    ) -> Self {
        let supported_set: std::collections::BTreeSet<String> = supported.iter().cloned().collect();
        let requested_set: std::collections::BTreeSet<String> = requested.iter().cloned().collect();
        let supported_sorted: Vec<String> = supported_set.iter().cloned().collect();
        let requested_sorted: Vec<String> = requested_set.iter().cloned().collect();
        let missing: Vec<String> = requested_set.difference(&supported_set).cloned().collect();
        let message = format!(
            "backend {} does not support {}",
            py_repr(backend),
            py_list_repr(&missing)
        );
        let mut extra = Map::new();
        extra.insert(
            "supported".to_string(),
            Value::Array(supported_sorted.into_iter().map(Value::String).collect()),
        );
        extra.insert(
            "requested".to_string(),
            Value::Array(requested_sorted.into_iter().map(Value::String).collect()),
        );
        Self {
            code: ErrorCode::ModalityNotSupported,
            message,
            extra: Some(extra),
            detail: None,
        }
    }

    /// `502 BACKEND_UNAVAILABLE`：附 `backend` 与 `status_code`（可为 null）。
    pub fn backend_unavailable(backend: impl Into<String>, status_code: Option<u16>) -> Self {
        let backend: String = backend.into();
        let message = format!("backend {} is unavailable", py_repr(&backend));
        let mut extra = Map::new();
        extra.insert("backend".to_string(), Value::String(backend));
        extra.insert(
            "status_code".to_string(),
            status_code
                .map(|code| Value::Number(serde_json::Number::from(u64::from(code))))
                .unwrap_or(Value::Null),
        );
        Self {
            code: ErrorCode::BackendUnavailable,
            message,
            extra: Some(extra),
            detail: None,
        }
    }

    /// `422 REQUEST_INVALID`：请求体校验失败，附顶层 `detail` 数组。
    pub fn validation_failed(detail: Vec<Value>) -> Self {
        Self {
            code: ErrorCode::RequestInvalid,
            message: "request validation failed".to_string(),
            extra: None,
            detail: Some(detail),
        }
    }

    /// `INTERNAL`：消息只允许携带异常类名（REQ-LIB-ERR-1-AC02）。
    pub fn internal(class_name: impl Into<String>) -> Self {
        Self::new(ErrorCode::Internal, class_name)
    }

    /// 序列化为对拍/持久化用的错误 JSON 表示。
    ///
    /// - 普通错误：`{"error":{"code","message", ...extra}}`
    /// - 校验错误：`{"detail":[...], "error":{"code":"REQUEST_INVALID","message":...}}`
    ///   （`detail` 与 `error` 平级，与参考实现 `validation_error_handler` 一致）
    pub fn to_envelope(&self) -> Value {
        let mut error = Map::new();
        error.insert(
            "code".to_string(),
            Value::String(self.code.code_str().to_string()),
        );
        error.insert("message".to_string(), Value::String(self.message.clone()));
        if let Some(extra) = &self.extra {
            for (key, value) in extra.iter() {
                error.insert(key.clone(), value.clone());
            }
        }
        let mut envelope = Map::new();
        if let Some(detail) = &self.detail {
            envelope.insert("detail".to_string(), Value::Array(detail.clone()));
        }
        envelope.insert("error".to_string(), Value::Object(error));
        Value::Object(envelope)
    }
}

fn py_repr(value: &str) -> String {
    let escaped = value.replace('\\', "\\\\").replace('\'', "\\'");
    format!("'{escaped}'")
}

fn py_list_repr(items: &[String]) -> String {
    let rendered: Vec<String> = items.iter().map(|item| py_repr(item)).collect();
    format!("[{}]", rendered.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn error_codes_map_to_expected_code_str() {
        let expected = [
            (ErrorCode::UntrainedHeads, "UNTRAINED_HEADS"),
            (ErrorCode::ModalityNotSupported, "MODALITY_NOT_SUPPORTED"),
            (ErrorCode::PolicyUnsupported, "POLICY_UNSUPPORTED"),
            (ErrorCode::PolicyLimitExceeded, "POLICY_LIMIT_EXCEEDED"),
            (ErrorCode::DecisionLogDisabled, "DECISION_LOG_DISABLED"),
            (ErrorCode::DecisionNotFound, "DECISION_NOT_FOUND"),
            (ErrorCode::DecisionExpired, "DECISION_EXPIRED"),
            (ErrorCode::IdempotencyConflict, "IDEMPOTENCY_CONFLICT"),
            (ErrorCode::QuestionRequired, "QUESTION_REQUIRED"),
            (ErrorCode::DecisionLogInvalid, "DECISION_LOG_INVALID"),
            (ErrorCode::MediaInvalid, "MEDIA_INVALID"),
            (ErrorCode::RequestInvalid, "REQUEST_INVALID"),
            (ErrorCode::FeedbackLimitExceeded, "FEEDBACK_LIMIT_EXCEEDED"),
            (ErrorCode::FeedbackUnsupported, "FEEDBACK_UNSUPPORTED"),
            (ErrorCode::FeedbackStoreBusy, "FEEDBACK_STORE_BUSY"),
            (ErrorCode::BackendUnavailable, "BACKEND_UNAVAILABLE"),
            (ErrorCode::InvalidQuestion, "INVALID_QUESTION"),
            (ErrorCode::EngineNotReady, "ENGINE_NOT_READY"),
            (ErrorCode::EngineShutdown, "ENGINE_SHUTDOWN"),
            (ErrorCode::Internal, "INTERNAL"),
        ];
        assert_eq!(ErrorCode::ALL.len(), expected.len());
        for (code, expected_str) in expected {
            assert_eq!(code.code_str(), expected_str);
            assert_eq!(code.to_string(), expected_str);
        }
    }

    #[test]
    fn all_codes_have_unique_strings_and_roundtrip() {
        let mut strings: Vec<&str> = ErrorCode::ALL.iter().map(|code| code.code_str()).collect();
        let total = strings.len();
        strings.sort_unstable();
        strings.dedup();
        assert_eq!(strings.len(), total);
        for code in ErrorCode::ALL.iter() {
            assert_eq!(
                ErrorCode::from_code_str(code.code_str()),
                Some(code.clone())
            );
        }
        assert_eq!(ErrorCode::from_code_str("NOT_A_CODE"), None);
    }

    #[test]
    fn serde_serializes_error_code_as_upper_snake() {
        for code in ErrorCode::ALL.iter() {
            let serialized = serde_json::to_string(code).expect("serialize error code");
            assert_eq!(serialized, format!("\"{}\"", code.code_str()));
            let parsed: ErrorCode =
                serde_json::from_str(&serialized).expect("deserialize error code");
            assert_eq!(&parsed, code);
        }
    }

    #[test]
    fn generic_envelope_contains_only_error_object() {
        let error = GscDecisionError::new(ErrorCode::RequestInvalid, "request validation failed");
        let envelope = error.to_envelope();
        assert_eq!(
            envelope,
            json!({
                "error": {
                    "code": "REQUEST_INVALID",
                    "message": "request validation failed"
                }
            })
        );
        assert!(envelope.get("detail").is_none());
    }

    #[test]
    fn validation_failed_envelope_keeps_top_level_detail() {
        let detail = vec![json!({
            "loc": ["body", "state"],
            "msg": "string too long",
            "type": "value_error"
        })];
        let error = GscDecisionError::validation_failed(detail.clone());
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        let envelope = error.to_envelope();
        assert_eq!(envelope.get("detail"), Some(&Value::Array(detail)));
        let error_object = envelope.get("error").expect("error object");
        assert_eq!(error_object.get("code"), Some(&json!("REQUEST_INVALID")));
        assert_eq!(
            error_object.get("message"),
            Some(&json!("request validation failed"))
        );
        assert!(error_object.get("detail").is_none());
    }

    #[test]
    fn modality_not_supported_envelope_matches_reference_shape() {
        let error = GscDecisionError::modality_not_supported(
            "local",
            &["text".to_string()],
            &["text".to_string(), "image".to_string()],
        );
        assert_eq!(error.code, ErrorCode::ModalityNotSupported);
        assert_eq!(error.message, "backend 'local' does not support ['image']");
        assert_eq!(
            error.to_envelope(),
            json!({
                "error": {
                    "code": "MODALITY_NOT_SUPPORTED",
                    "message": "backend 'local' does not support ['image']",
                    "supported": ["text"],
                    "requested": ["image", "text"]
                }
            })
        );
    }

    #[test]
    fn modality_not_supported_sorts_and_dedups_lists() {
        let error = GscDecisionError::modality_not_supported(
            "remote",
            &["video".to_string(), "text".to_string(), "text".to_string()],
            &[
                "video".to_string(),
                "image".to_string(),
                "image".to_string(),
                "text".to_string(),
            ],
        );
        assert_eq!(error.message, "backend 'remote' does not support ['image']");
        let extra = error.extra.expect("extra fields");
        assert_eq!(extra.get("supported"), Some(&json!(["text", "video"])));
        assert_eq!(
            extra.get("requested"),
            Some(&json!(["image", "text", "video"]))
        );
    }

    #[test]
    fn untrained_heads_envelope_contains_signature_and_hint() {
        let error =
            GscDecisionError::untrained_heads("d4dcbc937478268a", Some("checkpoints".to_string()));
        assert_eq!(error.code, ErrorCode::UntrainedHeads);
        assert_eq!(
            error.message,
            "no trained checkpoint for questions signature 'd4dcbc937478268a'; \
             refusing to serve untrained heads (put a trained d4dcbc937478268a.pt into checkpoints)"
        );
        assert_eq!(
            error.to_envelope(),
            json!({
                "error": {
                    "code": "UNTRAINED_HEADS",
                    "message": "no trained checkpoint for questions signature 'd4dcbc937478268a'; refusing to serve untrained heads (put a trained d4dcbc937478268a.pt into checkpoints)",
                    "signature": "d4dcbc937478268a",
                    "checkpoint_dir": "checkpoints"
                }
            })
        );
    }

    #[test]
    fn untrained_heads_without_checkpoint_dir_uses_generic_hint() {
        let error = GscDecisionError::untrained_heads("abcd", None);
        assert_eq!(
            error.message,
            "no trained checkpoint for questions signature 'abcd'; \
             refusing to serve untrained heads (set DECISION_CHECKPOINT_DIR with trained heads)"
        );
        let extra = error.extra.expect("extra fields");
        assert_eq!(extra.get("checkpoint_dir"), Some(&Value::Null));
        assert_eq!(extra.get("signature"), Some(&json!("abcd")));
    }

    #[test]
    fn backend_unavailable_envelope_contains_backend_and_status() {
        let error = GscDecisionError::backend_unavailable("remote", Some(503));
        assert_eq!(error.code, ErrorCode::BackendUnavailable);
        assert_eq!(error.message, "backend 'remote' is unavailable");
        assert_eq!(
            error.to_envelope(),
            json!({
                "error": {
                    "code": "BACKEND_UNAVAILABLE",
                    "message": "backend 'remote' is unavailable",
                    "backend": "remote",
                    "status_code": 503
                }
            })
        );
        let network_error = GscDecisionError::backend_unavailable("systemone", None);
        assert_eq!(
            network_error.to_envelope(),
            json!({
                "error": {
                    "code": "BACKEND_UNAVAILABLE",
                    "message": "backend 'systemone' is unavailable",
                    "backend": "systemone",
                    "status_code": null
                }
            })
        );
    }

    #[test]
    fn internal_error_exposes_class_name_only() {
        let error = GscDecisionError::internal("Unexpected");
        assert_eq!(error.code, ErrorCode::Internal);
        assert_eq!(error.message, "Unexpected");
        assert_eq!(
            error.to_envelope(),
            json!({
                "error": {
                    "code": "INTERNAL",
                    "message": "Unexpected"
                }
            })
        );
    }

    #[test]
    fn with_extra_and_with_detail_builders_compose() {
        let error = GscDecisionError::new(ErrorCode::RequestInvalid, "custom message")
            .with_extra("field", json!("state"))
            .with_detail(vec![json!({"msg": "bad"})]);
        let envelope = error.to_envelope();
        assert_eq!(envelope.get("detail"), Some(&json!([{"msg": "bad"}])));
        assert_eq!(
            envelope.pointer("/error/code"),
            Some(&json!("REQUEST_INVALID"))
        );
        assert_eq!(
            envelope.pointer("/error/message"),
            Some(&json!("custom message"))
        );
        assert_eq!(envelope.pointer("/error/field"), Some(&json!("state")));
    }

    #[test]
    fn display_uses_message() {
        let error = GscDecisionError::new(ErrorCode::MediaInvalid, "media is invalid");
        assert_eq!(error.to_string(), "media is invalid");
    }
}
