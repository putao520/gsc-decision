//! 共享错误与形状校验辅助（MLX 后端内部使用）。

use std::any::Any;

use gsc_decision_core::error::{ErrorCode, GscDecisionError};

/// 构造 `BACKEND_UNAVAILABLE` 错误（REQ-ENC-BACKENDS-4-AC04 / REQ-GPU-DEVICE-1-AC02）。
pub(crate) fn backend_unavailable(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

/// 构造 `REQUEST_INVALID` 错误（形状/参数契约错误，fail-closed）。
pub(crate) fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

/// 校验二维扁平切片长度等于 `rows * cols`，返回该乘积。
pub(crate) fn check_2d(
    name: &str,
    rows: usize,
    cols: usize,
    actual_len: usize,
) -> Result<usize, GscDecisionError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| request_invalid(format!("{name}: dimension overflow ({rows} x {cols})")))?;
    if actual_len != expected {
        return Err(request_invalid(format!(
            "{name}: expected {expected} elements ({rows} x {cols}), got {actual_len}"
        )));
    }
    Ok(expected)
}

/// 校验一维向量长度。
pub(crate) fn check_vector(
    name: &str,
    expected: usize,
    actual: usize,
) -> Result<(), GscDecisionError> {
    if expected != actual {
        return Err(request_invalid(format!(
            "{name}: expected {expected} elements, got {actual}"
        )));
    }
    Ok(())
}

/// 校验 eps 为正有限值（与 CPU 内核一致）。
pub(crate) fn check_eps(name: &str, eps: f32) -> Result<(), GscDecisionError> {
    if !(eps.is_finite() && eps > 0.0) {
        return Err(request_invalid(format!(
            "{name}: eps must be positive finite, got {eps}"
        )));
    }
    Ok(())
}

/// 把 usize 维度转成 MLX 形状使用的 i32；越界显式报错。
pub(crate) fn dim_i32(name: &str, value: usize) -> Result<i32, GscDecisionError> {
    i32::try_from(value)
        .map_err(|_| request_invalid(format!("{name}: dimension {value} exceeds MLX i32 range")))
}

/// 提取 panic payload 的可读消息（worker 隔离用）。
pub(crate) fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}
