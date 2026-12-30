// GscDecisionError 携带完整错误信封（REQ-LIB-ERR-1 公共契约字段不装箱），KernelBackend 算子签名由 SPEC 固定。
#![allow(
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision
)]
//! `gsc-decision-core` 公共库入口。
//!
//! 模块：
//! - 类型/错误：`schema`、`error`；
//! - 问题与编码：`question`、`encoder`、`kernels`；
//! - 决策头与 pack：`heads`、`pack`；
//! - 级联与策略：`risk`、`conformal`、`benefit`、`backend`；
//! - 存储与媒体：`store`（`sqlite` 由 `sqlite` feature 门控）、`media`；
//! - 配置与运行：`config`、`service`。
//!
//! 契约锚：REQ-LIB-EMBED-1、REQ-SCHEMA-TYPES-1、REQ-SCHEMA-VERSION-2、
//! REQ-LIB-ERR-1、REQ-HEAD-CKPT-3、REQ-PACK-LAYOUT-1、REQ-CASCADE-BACKENDS-1、
//! REQ-STORE-FEEDBACK-1、REQ-MEDIA-VALIDATION-1、REQ-GPU-DEVICE-1。
//!
//! # 内嵌调用示例（无需进程/端口/异步运行时）
//!
//! ```
//! use gsc_decision_core::config::{DecisionConfig, EncoderBackendChoice};
//! use gsc_decision_core::backend::MediaInput;
//! use gsc_decision_core::question::QuestionSpec;
//! use gsc_decision_core::service::DecisionEngine;
//! use indexmap::IndexMap;
//!
//! let dir = tempfile::tempdir().expect("tempdir");
//! let mut config = DecisionConfig::default();
//! config.checkpoint_dir = dir.path().to_string_lossy().into_owned();
//! config.encoder_backend = EncoderBackendChoice::Hash;
//! config.feature_dim = 64;
//! config.warmup = false;
//! config.device_cache = None;
//!
//! let engine = DecisionEngine::new(config).expect("engine");
//! assert_eq!(engine.readiness()["ready"], serde_json::json!(true));
//!
//! let mut questions = IndexMap::new();
//! questions.insert(
//!     "urgent".to_string(),
//!     QuestionSpec::Noul {
//!         instructions: "Is it urgent?".to_string(),
//!         criteria: None,
//!     },
//! );
//! let response = engine
//!     .decide("server is down", &questions, &MediaInput::default(), None)
//!     .expect("decide");
//! assert_eq!(response.decisions.len(), 1);
//! engine.shutdown();
//! ```

pub mod backend;
pub mod benefit;
pub mod config;
pub mod conformal;
pub mod encoder;
pub mod error;
pub mod heads;
pub mod kernels;
pub mod media;
pub mod pack;
pub mod question;
pub mod risk;
pub mod schema;
pub mod service;
#[cfg(feature = "store")]
pub mod store;
pub mod train;

pub use error::{ErrorCode, GscDecisionError};
pub use schema::{
    confidence_max, confidence_noul, is_compatible, is_compatible_with_schema, migrate_checkpoint,
    normalize_probabilities, parse_version, validate_distribution, validate_noul, version_major,
    ChoiceResult, DecisionResult, NoulResult, SchemaError, ScoreResult, CHECKPOINT_VERSION,
    PROBABILITY_SUM_TOLERANCE, SCHEMA_VERSION,
};
