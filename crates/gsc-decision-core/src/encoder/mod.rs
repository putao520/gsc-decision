//! 状态编码器：`StateEncoder` trait、离线 `HashStateEncoder`、Transformer 文本编码器、
//! 视觉编码器、特征缓存与后端注册表（REQ-ENC-HASH-1、REQ-ENC-TEXT-2、REQ-ENC-CACHE-3、
//! REQ-MEDIA-FUSION-3、REQ-ENC-BACKENDS-4）。
//!
//! 行为真源：`~/code/tools/decision-cascade/api/server/service.py::HashStateEncoder`、
//! `src/encoder/{transformer,vision,factory}.py`（v1.16.4）。
//!
//! 本模块提供 `StateEncoder` trait、离线 `HashStateEncoder`、Transformer 文本编码器
//! （`text`）、视觉编码器（`vision`，feature `vision`）、16 分片 LRU 特征缓存（`cache`）、
//! 跨请求批合并编码器（`coalesce`）与后端注册表（`registry`）。

use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};

use crate::error::{ErrorCode, GscDecisionError};

pub mod cache;
pub mod coalesce;
pub mod registry;
pub mod text;
#[cfg(feature = "vision")]
pub mod vision;

pub use cache::ShardedFeatureCache;
pub use coalesce::CoalescingEncoder;
pub use registry::{
    build_state_encoder, register_global_backend, registered_backend_names, EncoderBackendFactory,
    EncoderBackendRegistry, EncoderBuildConfig, EncoderCapabilities, GlobalBackendRegistry,
};
pub use text::{resolve_model_dir, SafetensorsWeights, TransformerStateEncoder};

/// 编码器种类（`DECISION_ENCODER_KIND`，REQ-ENC-TEXT-2-AC01）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EncoderKind {
    /// 因果语言模型（GPT-2/Llama/Gemma），取最后一层隐藏状态。
    #[default]
    Causal,
    /// 双向编码器（BERT-like），取 `last_hidden_state`。
    Encoder,
}

impl EncoderKind {
    /// 全部合法种类。
    pub const ALL: [EncoderKind; 2] = [EncoderKind::Causal, EncoderKind::Encoder];

    /// 小写名称（`causal` / `encoder`）。
    pub const fn as_str(&self) -> &'static str {
        match self {
            EncoderKind::Causal => "causal",
            EncoderKind::Encoder => "encoder",
        }
    }

    /// 解析 `DECISION_ENCODER_KIND`；未知值报错（不静默回退）。
    pub fn parse(raw: &str) -> Result<Self, GscDecisionError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "causal" => Ok(EncoderKind::Causal),
            "encoder" => Ok(EncoderKind::Encoder),
            other => Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                format!("unknown encoder kind {other:?}; expected one of ('causal', 'encoder')"),
            )),
        }
    }
}

impl std::fmt::Display for EncoderKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// blake2b with `digest_size=8`（64-bit digest，16 个小写 hex 字符）。
type Blake2bDigest8 = Blake2b<U8>;

/// 文本编码器协议：state 字符串批次 → CPU f32 特征行，形状 `[batch, feature_dim]`。
pub trait StateEncoder: Send + Sync {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>;
    fn feature_dim(&self) -> usize;
    fn name(&self) -> &str;
}

/// 确定性离线编码器：token 哈希 bag-of-tokens（参考实现 `HashStateEncoder`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashStateEncoder {
    dim: usize,
}

impl HashStateEncoder {
    /// 参考实现 `FEATURE_DIM = 64`；默认值由调用方显式传入。
    pub const DEFAULT_DIM: usize = 64;

    /// `dim` 必须 > 0（特征维度非法为配置错误，直接 panic 暴露）。
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0, "HashStateEncoder dim must be > 0, got {dim}");
        Self { dim }
    }

    /// 单条文本编码：Unicode 小写 → 按 Python `str.split()` 语义切词 →
    /// 每 token `blake2b(digest_size=8)` 取大端 u64 `% dim` 累加 1.0 → L2 归一化。
    pub fn encode_one(&self, text: &str) -> Vec<f32> {
        let mut features = vec![0.0f32; self.dim];
        let lowered = text.to_lowercase();
        for token in split_whitespace_py(&lowered) {
            features[token_bucket(token, self.dim)] += 1.0;
        }
        let norm = features.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for value in &mut features {
                *value /= norm;
            }
        }
        features
    }
}

impl StateEncoder for HashStateEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        Ok(states.iter().map(|text| self.encode_one(text)).collect())
    }

    fn feature_dim(&self) -> usize {
        self.dim
    }

    fn name(&self) -> &str {
        "HashStateEncoder"
    }
}

/// Python `str.split()`（无参数）空白切分：连续空白视为单一分隔符并丢弃空串。
fn split_whitespace_py(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_python_whitespace)
        .filter(|token| !token.is_empty())
}

/// Python `str.isspace()` 额外把 U+001C..U+001F 视为空白；Rust `char::is_whitespace`
///（Unicode White_Space）不含这 4 个字符，补齐以逐字节对齐参考实现。
fn is_python_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// token 的 UTF-8 字节 blake2b(digest_size=8) → `int(hexdigest, 16) % dim`。
/// 16 位 hexdigest 的大端数值即 8 字节大端 u64。
fn token_bucket(token: &str, dim: usize) -> usize {
    let mut hasher = Blake2bDigest8::new();
    hasher.update(token.as_bytes());
    let digest = hasher.finalize();
    let mut value = 0u64;
    for &byte in digest.as_slice() {
        value = (value << 8) | u64::from(byte);
    }
    (value % dim as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 断言稀疏向量与 Python 参考实现生成的 fixture 逐项一致（容差 1e-5，零项必须精确为 0）。
    fn assert_sparse(actual: &[f32], expected: &[(usize, f32)]) {
        assert!(!actual.is_empty(), "row dim must be > 0");
        let mut listed = vec![false; actual.len()];
        for &(idx, want) in expected {
            assert!(idx < actual.len(), "fixture index {idx} out of range");
            listed[idx] = true;
            let got = actual[idx];
            assert!(
                (got - want).abs() <= 1e-5,
                "index {idx}: got {got}, want {want}"
            );
        }
        for (idx, got) in actual.iter().enumerate() {
            if !listed[idx] {
                assert_eq!(*got, 0.0, "index {idx}: expected zero, got {got}");
            }
        }
    }

    #[test]
    fn new_rejects_zero_dim() {
        assert_eq!(HashStateEncoder::DEFAULT_DIM, 64);
        let result = std::panic::catch_unwind(|| HashStateEncoder::new(0));
        assert!(result.is_err(), "dim=0 must panic");
    }

    #[test]
    fn trait_metadata_matches_reference() {
        let encoder = HashStateEncoder::new(64);
        assert_eq!(encoder.feature_dim(), 64);
        assert_eq!(encoder.name(), "HashStateEncoder");
        let dynamic: &dyn StateEncoder = &encoder;
        assert_eq!(dynamic.feature_dim(), 64);
        assert_eq!(dynamic.name(), "HashStateEncoder");
    }

    #[test]
    fn encoder_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<HashStateEncoder>();
    }

    #[test]
    fn encode_empty_input_returns_zero_rows() {
        let encoder = HashStateEncoder::new(64);
        let rows = encoder.encode(&[]).expect("empty batch encodes");
        assert!(rows.is_empty());
    }

    #[test]
    fn empty_and_whitespace_texts_yield_zero_vector() {
        let encoder = HashStateEncoder::new(64);
        for text in [
            "",
            " ",
            "   \t\n\r ",
            "\u{a0}\u{3000}\u{2028}\u{85}",
            "\u{1c}\u{1d}\u{1e}\u{1f}",
        ] {
            let row = encoder.encode_one(text);
            assert_eq!(row.len(), 64);
            assert_sparse(&row, &[]);
            assert!(row.iter().all(|v| v == &0.0));
            assert!(row.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn single_token_buckets_match_python_reference() {
        let encoder = HashStateEncoder::new(64);
        // fixture：python3 hashlib.blake2b(token, digest_size=8).hexdigest() -> int % 64
        for (text, bucket) in [
            ("hello", 61usize),
            ("world", 15),
            ("äöü", 53),
            ("café", 35),
            ("straße", 9),
        ] {
            let row = encoder.encode_one(text);
            assert_sparse(&row, &[(bucket, 1.0)]);
        }
    }

    #[test]
    fn hello_world_dim_64_matches_python_fixture() {
        let encoder = HashStateEncoder::new(64);
        let row = encoder.encode_one("hello world");
        assert_eq!(row.len(), 64);
        assert_sparse(&row, &[(15, 0.7071067811865475), (61, 0.7071067811865475)]);
    }

    #[test]
    fn lowercase_and_whitespace_collapse_to_same_vector() {
        let encoder = HashStateEncoder::new(64);
        let expected = [(15usize, 0.7071067811865475f32), (61, 0.7071067811865475)];
        for text in [
            "hello world",
            "Hello world",
            "HELLO   WORLD",
            "hello  world\t\n",
            "  Hello\n\tWorld  ",
        ] {
            assert_sparse(&encoder.encode_one(text), &expected);
        }
    }

    #[test]
    fn python_separator_whitespace_and_nbsp_split_like_python() {
        let encoder = HashStateEncoder::new(64);
        let expected = [(47usize, 0.7071067811865475f32), (53, 0.7071067811865475)];
        // Python str.split() 把 \x1c 与 U+00A0 当空白；参考输出 "a b" == [(47, .7071), (53, .7071)]
        for text in ["a b", "a\u{1c}b", "a\u{a0}b", "a\u{3000}b"] {
            assert_sparse(&encoder.encode_one(text), &expected);
        }
    }

    #[test]
    fn unicode_lowercase_matches_python_fixture() {
        let encoder = HashStateEncoder::new(64);
        assert_sparse(
            &encoder.encode_one("ÄÖÜ Café"),
            &[(35, 0.7071067811865475), (53, 0.7071067811865475)],
        );
        assert_sparse(
            &encoder.encode_one("Straße İSTANBUL"),
            &[(9, 0.7071067811865475), (35, 0.7071067811865475)],
        );
        // Python: "İSTANBUL".lower() == "i\u{307}stanbul" → blake2b bucket 35
        assert_sparse(&encoder.encode_one("İSTANBUL"), &[(35, 1.0)]);
        // 大小写不同的 Unicode 文本等同（Python: "STRAßE İSTANBUL".lower() == "straße istanbul"）
        assert_eq!(
            encoder.encode_one("ÄÖÜ Café"),
            encoder.encode_one("äöü café")
        );
        assert_eq!(
            encoder.encode_one("Straße İSTANBUL"),
            encoder.encode_one("STRAßE İSTANBUL")
        );
    }

    #[test]
    fn greek_final_sigma_matches_python() {
        let encoder = HashStateEncoder::new(64);
        // Python: "ΟΣ".lower() == "ος"（词尾 sigma → ς）→ bucket 35
        assert_sparse(&encoder.encode_one("ΟΣ"), &[(35, 1.0)]);
        // Python: "ΟΣΑ".lower() == "οσα"（非词尾 → σ）→ bucket 9
        assert_sparse(&encoder.encode_one("ΟΣΑ"), &[(9, 1.0)]);
    }

    #[test]
    fn repeated_tokens_accumulate() {
        let encoder = HashStateEncoder::new(64);
        // "one" 出现两次 → index 9 计数 2 / sqrt(5)；"two" → index 3 计数 1 / sqrt(5)
        assert_sparse(
            &encoder.encode_one("one one two"),
            &[(3, 0.4472135954999579), (9, 0.8944271909999159)],
        );
    }

    #[test]
    fn long_sentence_dim_64_matches_python_fixture() {
        let encoder = HashStateEncoder::new(64);
        let row = encoder.encode_one("the quick brown fox jumps over the lazy dog");
        assert_sparse(
            &row,
            &[
                (3, 0.2773500981126146),
                (18, 0.2773500981126146),
                (30, 0.2773500981126146),
                (31, 0.2773500981126146),
                (46, 0.5547001962252291),
                (53, 0.5547001962252291),
                (55, 0.2773500981126146),
            ],
        );
    }

    #[test]
    fn custom_dims_match_python_fixture() {
        let dim16 = HashStateEncoder::new(16);
        assert_sparse(
            &dim16.encode_one("alpha beta gamma alpha delta alpha"),
            &[
                (5, 0.2886751345948129),
                (6, 0.2886751345948129),
                (10, 0.8660254037844387),
                (14, 0.2886751345948129),
            ],
        );

        let dim8 = HashStateEncoder::new(8);
        assert_sparse(
            &dim8.encode_one("hello world"),
            &[(5, 0.7071067811865475), (7, 0.7071067811865475)],
        );

        let dim4 = HashStateEncoder::new(4);
        assert_sparse(&dim4.encode_one("hello"), &[(1, 1.0)]);

        let dim1 = HashStateEncoder::new(1);
        // 所有 token 都落到 bucket 0：计数 2 / sqrt(4) = 1.0
        assert_sparse(&dim1.encode_one("a b"), &[(0, 1.0)]);
    }

    #[test]
    fn non_empty_rows_are_l2_normalized() {
        let encoder = HashStateEncoder::new(64);
        for text in [
            "hello",
            "hello world",
            "one one two",
            "the quick brown fox jumps over the lazy dog",
            "ÄÖÜ Café",
        ] {
            let row = encoder.encode_one(text);
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() <= 1e-5, "{text:?}: norm {norm}");
        }
    }

    #[test]
    fn batch_encode_preserves_order_and_matches_encode_one() {
        let encoder = HashStateEncoder::new(64);
        let states = vec![
            String::new(),
            "hello world".to_string(),
            "   ".to_string(),
            "one one two".to_string(),
        ];
        let rows = encoder.encode(&states).expect("batch encodes");
        assert_eq!(rows.len(), states.len());
        for (row, state) in rows.iter().zip(states.iter()) {
            assert_eq!(row.len(), encoder.feature_dim());
            assert_eq!(row, &encoder.encode_one(state));
        }
        assert_sparse(&rows[0], &[]);
        assert_sparse(&rows[2], &[]);
        assert_sparse(
            &rows[1],
            &[(15, 0.7071067811865475), (61, 0.7071067811865475)],
        );
    }
}
