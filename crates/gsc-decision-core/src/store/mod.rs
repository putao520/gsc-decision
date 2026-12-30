//! 反馈日志存储层（M10）。
//!
//! 契约锚：REQ-STORE-FEEDBACK-1。当前波次落盘 JSONL 后端；SQLite 后端为后续
//! 波次能力，未启用 `sqlite` feature 时 `create_feedback_store` 显式拒绝。
//! 行为真源：`src/feedback_store.py`（record 转换与 JSONL 类逐字复刻）。

pub mod audit;
pub mod feedback;
#[cfg(feature = "sqlite")]
pub mod sqlite;
pub mod stats;

pub use feedback::*;
