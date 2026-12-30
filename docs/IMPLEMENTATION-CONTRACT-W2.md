# Wave 2 实现契约（核心模块：heads / pack / backend / store / media / config / service / kernels）

本文件与 `docs/IMPLEMENTATION-CONTRACT.md`（Wave 1）配套。Wave 1 已落盘文件：`schema.rs`、`question.rs`、`error.rs`、`encoder/mod.rs`（Hash）、`conformal.rs`、`benefit.rs`、`risk.rs`、`store/feedback.rs`。

## 0. 全局约束（硬门）

1. 写域互斥：每个执行体只写任务书指定的文件。禁止改别人文件（Cargo.toml / lib.rs 由 W-wire 独占；`encoder/mod.rs` 由 W-enc 独占）。
2. **禁止 cargo build / cargo test / cargo check / cargo clippy**，禁止在 /tmp 自建 rustc 编译环境、禁止 pip 安装、禁止长时间 Python 仿真。自检只允许：`rustfmt --edition 2021 <file>`、`python3 -c` 的一次性小片段（<2s）核对 Python 参考行为。
3. **直接落盘优先**：前 12 次工具调用内读完参考源码（只读指定文件/行段），随后立刻 write 完整文件；落盘后最多 3 次小修。禁止半成品（`todo!()` / `unimplemented!()` / 空占位函数 / 静默吞错 / 假成功）。
4. 参考实现是行为真源：`~/code/tools/decision-cascade/`（v1.16.4）。冲突时以 SPEC（`SPEC/02-SYSTEM.html` 的 REQ）+ 参考源码为准；发现矛盾在回报中列出。
5. 禁止新增 crate（依赖由 W-wire 按本文件 §2 写入 Cargo.toml；只能用已列依赖）。禁止关键字表/正则判定逻辑。
6. 错误类型统一 `GscDecisionError`（`crate::error::{GscDecisionError, ErrorCode}`）。IO/配置文件错误用 `ErrorCode::RequestInvalid` 或 `ErrorCode::Internal`，按语义选最贴近的既有码（不要新造码）。
7. 测试写在文件内 `#[cfg(test)] mod tests`，临时目录用 `std::env::temp_dir()` + 进程号 + 计数自建并清理（不引入 tempfile 依赖）。
8. 所有公开 API 需 rustdoc 注释（含 REQ 锚）；结构体/枚举按需 derive `Clone, Debug, PartialEq, Serialize, Deserialize`（serde 字段名与参考 Python 字典键完全一致）。

## 1. Wave 1 已落盘 API（直接调用，不要重读这些文件）

```rust
// crate::error
pub enum ErrorCode { UntrainedHeads, ModalityNotSupported, PolicyUnsupported, PolicyLimitExceeded, Unauthorized,
  DecisionLogDisabled, DecisionNotFound, DecisionExpired, IdempotencyConflict, QuestionRequired, DecisionLogInvalid,
  MediaInvalid, RequestInvalid, RequestTooLarge, FeedbackLimitExceeded, FeedbackUnsupported, FeedbackStoreBusy,
  JobNotFound, JobQueueFull, BackendUnavailable, InvalidQuestion, HostNotAllowed, OriginNotAllowed,
  InvalidContentLength, EngineNotReady, EngineShutdown, Internal }
pub struct GscDecisionError { pub code: ErrorCode, pub status: u16, pub message: String, pub extra: Option<Map<String,Value>>, pub detail: Option<Vec<Value>> }
impl GscDecisionError {
  pub fn new(code: ErrorCode, message: impl Into<String>) -> Self;
  pub fn with_extra(self, key: impl Into<String>, value: Value) -> Self;
  pub fn with_detail(self, detail: Vec<Value>) -> Self;
  pub fn untrained_heads(signature: impl Into<String>, checkpoint_dir: Option<String>) -> Self;
  pub fn modality_not_supported(...); pub fn backend_unavailable(backend, status_code); pub fn validation_failed(detail); pub fn unauthorized(msg); pub fn job_queue_full(msg); pub fn internal(class_name);
  pub fn to_envelope(&self) -> Value;
}

// crate::schema
pub const SCHEMA_VERSION: &str = "1"; pub const CHECKPOINT_VERSION: &str = "1"; pub const PROBABILITY_SUM_TOLERANCE: f64 = 1e-6;
pub enum SchemaError {...}
pub fn validate_noul(p: f64) -> Result<f64, SchemaError>;
pub fn confidence_noul(p: f64) -> f64; pub fn confidence_max(p: &IndexMap<String,f64>) -> Result<f64, SchemaError>;
pub fn normalize_probabilities(p: &IndexMap<String,f64>) -> Result<IndexMap<String,f64>, SchemaError>;
pub fn validate_distribution(p: &IndexMap<String,f64>, keys: &[String]) -> Result<(), SchemaError>;
pub struct NoulResult { pub r#type: String, pub noul: f64, pub confidence: f64 }   impl NoulResult { pub fn new(noul: f64) -> Result<Self, SchemaError>; }
pub struct ChoiceResult { pub r#type: String, pub choice: String, pub probabilities: IndexMap<String,f64>, pub confidence: f64 }
  impl ChoiceResult { pub fn new(choice: impl Into<String>, probabilities: IndexMap<String,f64>, options: &[String]) -> Result<Self, SchemaError>; }
pub struct ScoreResult { pub r#type: String, pub score: f64, pub probabilities: IndexMap<String,f64>, pub confidence: f64, pub legend: Vec<String> }
  impl ScoreResult { pub fn new(levels: &[String], probabilities: IndexMap<String,f64>) -> Result<Self, SchemaError>; }
pub enum DecisionResult { Noul(NoulResult), Choice(ChoiceResult), Score(ScoreResult) }  // impl kind(), confidence(), Serialize/Deserialize
pub fn is_compatible(expected: &str, actual: Option<&str>) -> bool;

// crate::question
pub enum QuestionSpec { Noul { instructions: String, criteria: Option<[String; 2]> },
  Choice { instructions: String, options: Vec<String>, criteria: Option<IndexMap<String,String>> },
  Score { instructions: String, levels: Vec<String>, criteria: Option<Vec<String>> } }
pub fn spec_to_dict(spec: &QuestionSpec) -> Value;
pub fn spec_from_dict(data: &Value) -> Result<QuestionSpec, GscDecisionError>;
pub fn build_prompt(state: &str, spec: &QuestionSpec) -> String;
pub fn build_option_prompt<S: ChoicePromptSpec + ?Sized>(spec: &S, option: &str) -> Result<String, GscDecisionError>;
pub fn questions_signature(questions: &IndexMap<String, QuestionSpec>) -> String;
pub fn template_signature(questions: &IndexMap<String, QuestionSpec>) -> String;
pub fn python_json_dumps(value: &Value) -> String;  // Python json.dumps(sort_keys=True, ensure_ascii=False) 默认分隔符
pub fn validate_question_spec(spec: &QuestionSpec) -> Result<(), GscDecisionError>;

// crate::encoder
pub trait StateEncoder: Send + Sync {
  fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>;
  fn feature_dim(&self) -> usize;
  fn name(&self) -> &str;
}
pub struct HashStateEncoder { /* new(dim), DEFAULT_DIM=64, encode_one(&str) */ }

// crate::benefit（E6 已完成；先 grep 看真实签名，下面是主要符号）
pub const DEFAULT_ESCALATION_COST: f64; pub const DEFAULT_ERROR_COST: f64; pub const DEFAULT_FEEDBACK_SHRINKAGE: f64;
pub const DEFAULT_LEDGER_SIZE: usize; pub const EXPLORE_WEIGHT_CAP: f64;
pub fn threshold_for(q: f64, c: f64, d: f64) -> f64;
pub fn expected_gain(q: f64, confidence: f64, c: f64, d: f64) -> f64;
pub fn shrink_accuracy(prior: f64, w: f64, sum_w: f64, sum_wy: f64) -> f64;
pub fn explore_weight(propensity: f64) -> Result<f64, GscDecisionError>;
pub fn decision_fingerprint(d: &DecisionResult) -> (String, String, f64);
pub struct RemoteAccuracy; pub struct BenefitParams;
pub fn load_remote_accuracy(...); pub fn validate_benefit_params(...);

// crate::conformal
pub const DEFAULT_ALPHA: f64; pub const DEFAULT_DELTA: f64; pub const DEFAULT_MIN_COVERAGE: f64;
pub const METHOD: &str; pub const LEGACY_METHOD: &str;
pub fn validate_certificate(cert: &Value) -> Result<(), ConformalError>;

// crate::risk（Wave 1 并行落盘，签名已锁定）
pub const FEATURE_NAMES: [&str; 6]; pub const LEGACY_FEATURE_NAMES: [&str; 3];
pub fn decision_distribution(d: &DecisionResult) -> Vec<f64>;
pub fn decision_features(d: &DecisionResult) -> [f64; 6];
pub fn fit_logistic(features: &[[f64; 6]], labels: &[f64], c: f64, max_iter: usize, tol: f64) -> (Vec<f64>, f64);
pub fn gate_verdict(gate: Option<&Value>, delta: f64) -> (bool, Vec<String>);
pub struct ErrorRiskModel { pub weights: Vec<f64>, pub bias: f64, pub feature_names: Vec<String>, pub gate: Option<Value> }
  impl ErrorRiskModel { pub fn from_dict(&Value) -> Result<Self, GscDecisionError>; pub fn predict_error(&self, d: &DecisionResult) -> f64; pub fn should_escalate(&self, d: &DecisionResult, budget: f64) -> bool; }

// crate::store::feedback（Wave 1 并行落盘，签名已锁定）
pub const RECORDS_LIMIT: usize = 10000;
pub fn check_record(record: &Value, expected_kind: &str) -> Result<Map<String,Value>, GscDecisionError>;
pub fn decision_to_record(d: &DecisionResult) -> Value;
pub fn record_to_decision(v: &Value) -> Result<DecisionResult, GscDecisionError>;
pub fn predicted_probability(d: &DecisionResult) -> f64;
pub fn group_records(records: &[Value], kind: &str) -> Vec<Value>;
pub trait FeedbackStore: Send + Sync {
  fn load(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError>;
  fn append(&self, records: &[Value]) -> Result<(), GscDecisionError>;
  fn stats(&self) -> Result<Value, GscDecisionError>;
}
pub struct JsonlFeedbackStore { ... }  // new(path, limit), with_default_limit(path), records_written(), load/append/stats
pub fn create_feedback_store(backend: &str, path: &Path) -> Result<Box<dyn FeedbackStore>, GscDecisionError>;
```

## 2. Cargo / feature 契约（W-wire 独占写 `Cargo.toml`、`crates/*/Cargo.toml`、`crates/gsc-decision-core/src/lib.rs`）

workspace `[workspace.dependencies]` 追加（版本锁定）：
```toml
pytorch-reader = "=0.23.0-pre.4"
safetensors = "0.6"
zip = { version = "2", default-features = false, features = ["deflate"] }
ed25519-dalek = { version = "2", features = ["pem", "pkcs8", "rand_core", "zeroize"] }
hf-hub = { version = "0.4", default-features = false, features = ["ureq"] }   # 仅 pack hub 需要；若编译特征不确定，用 reqwest 自建下载，见 pack 契约
image = { version = "0.25", default-features = false, features = ["png", "jpeg", "webp"] }
tokenizers = { version = "0.23", default-features = false, features = ["onig"] }
```
（`rand` 保持 workspace 的 `0.8`，`rand_chacha = "0.3"`。）

`gsc-decision-core` Cargo features：
```toml
[features]
default = ["hash", "cpu-simd", "store"]
hash = []
cpu-simd = []
store = []
sqlite = ["dep:rusqlite"]
vision = ["dep:image"]
```
- `core` 非可选依赖追加：`pytorch-reader`, `safetensors`, `ed25519-dalek`, `rand`, `rand_chacha`, `parking_lot`, `lru`, `uuid`, `chrono`, `reqwest`（`blocking`+`json`+`rustls-tls`），`tokio`（`rt`,`rt-multi-thread`,`sync`,`time`,`macros` 仅当 `async` feature？——不引入；`AsyncDecisionEngine` 以 `async fn` 实现，不需要 tokio 依赖），`fs2`, `libc`, `aes-gcm`, `sha2`, `blake2`, `base64`, `hex`, `subtle`, `half`, `flate2`, `byteorder`, `statrs`, `rand`, `rand_chacha`, `lru`, `uuid`, `chrono`。
  （Wave 1 的 `core/Cargo.toml` 已含大部分；W-wire 只需补 `pytorch-reader`、`safetensors`、`ed25519-dalek`、`hf-hub`(可选)、`image`(optional)、`tokenizers`(optional)、`zip`、`lru`、`parking_lot`、`uuid`、`chrono`、`reqwest`、`blake2` 等已有/缺失项，并检查 `rusqlite` optional + `sqlite` feature 关系。）
- `core/src/lib.rs` 模块列表（全部去掉 `future` cfg 门）：
  `pub mod backend; pub mod benefit; pub mod config; pub mod conformal; pub mod encoder; pub mod error; pub mod heads; pub mod kernels; pub mod media; pub mod pack; pub mod question; pub mod risk; pub mod schema; pub mod service; #[cfg(feature="store")] pub mod store;`
  其中 `kernels` 始终编译（CPU 实现纯 Rust，SIMD 内联在 `kernels/cpu.rs`；不需要外部依赖）。
  `store` 内 `sqlite` 子模块 `#[cfg(feature="sqlite")]`；`media` 的图片解码 `#[cfg(feature="vision")]`（无 feature 时返回明确错误 MEDIA_INVALID 或编译期不含图片能力——按 SPEC 见 media 契约）。
- 8 个成员 crate 的 `Cargo.toml` 保持最小（无需变更，除非 lib 名）。

## 3. 模块契约与写域

### 3.1 W-heads：`src/heads/mod.rs`（可拆 `src/heads/head.rs`、`src/heads/checkpoint.rs`；由 W-heads 独占）
REQ-HEAD-LINEAR-1, REQ-HEAD-OPTION-2, REQ-HEAD-CKPT-3。先读 `src/decision_head/heads.py`（全文 330 行）。

```rust
pub const CHOICE_HEADS: [&str; 2] = ["linear", "option_scoring"];

pub struct NoulHead { pub weight: Vec<f32>, pub bias: f32, pub temperature: f64 }  // weight [1, dim]、bias [1]
impl NoulHead {
  pub fn new(dim: usize) -> Self;                  // 零初始化（未训练头由服务 seed 初始化，见下）
  pub fn logits(&self, features: &[f32]) -> f32;   // f32 点积 + bias，dim 不符报错
  pub fn scaled_logits(&self, f: &[f32]) -> f32;   // logits / temperature
  pub fn set_temperature(&mut self, t: f64) -> Result<(), GscDecisionError>; // t>0 有限
  pub fn forward(&self, f: &[f32]) -> Result<NoulResult, GscDecisionError>; // p=sigmoid(scaled) → NoulResult::new(p)
}
pub struct ChoiceHead { pub weight: Vec<f32>, pub bias: Vec<f32>, pub options: Vec<String>, pub temperature: f64 } // weight [k, dim]
  // logits, scaled_logits, set_temperature, forward -> ChoiceResult（softmax → 按 options 顺序的 IndexMap；choice = 最大概率首项；validate_distribution；confidence=max）
pub struct OptionScoringChoiceHead { pub state_proj: Vec<f32>, /* [dim,dim] row-major */ pub option_proj: Vec<f32>, /* [dim,dim] */ pub option_embeddings: Vec<Vec<f32>>, /* [k,dim] */ pub options: Vec<String>, pub temperature: f64 }
  // new(dim, options, option_embeddings) 校验 shape [k,dim] 且 k==options.len()；forward(features [dim])：a=state_proj·x (dim)、B=option_proj·E^T (k×dim)、logits_i = (a·B_i)*dim^-0.5；softmax/scaled 同 ChoiceHead
pub struct ScoreHead { pub weight: Vec<f32>, pub bias: Vec<f32>, pub levels: Vec<String>, pub temperature: f64 }
  // forward -> ScoreResult::new(levels, probs)

pub enum Head { Noul(NoulHead), Choice(ChoiceHead), OptionScoringChoiceHead(OptionScoringChoiceHead), Score(ScoreHead) }

pub struct DecisionHeads {
  pub dim: usize,
  pub choice_head: String,                    // "linear" | "option_scoring"
  pub questions: IndexMap<String, QuestionSpec>,
  pub heads: IndexMap<String, Head>,
}
impl DecisionHeads {
  pub fn new(dim: usize, questions: &IndexMap<String, QuestionSpec>, choice_head: &str,
             option_embeddings: Option<&IndexMap<String, Vec<Vec<f32>>>>) -> Result<Self, GscDecisionError>;
  pub fn logits(&self, features: &[Vec<f32>]) -> Result<IndexMap<String, Vec<f32>>, GscDecisionError>; // [n_questions, dim] 批量；返回每 question 的 logits 向量（noul 长度 1，choice/score 长度 k）
  pub fn evaluate(&self, features: &[Vec<f32>]) -> Result<IndexMap<String, DecisionResult>, GscDecisionError>; // features [n_questions, dim]，第 i 行对应第 i 个 question（IndexMap 顺序）
  pub fn evaluate_single(&self, name: &str, features: &[f32]) -> Result<DecisionResult, GscDecisionError>;
  pub fn temperatures(&self) -> IndexMap<String, f64>;
  pub fn set_temperatures(&mut self, values: &IndexMap<String, f64>) -> Result<(), GscDecisionError>; // 未知问题名报错（消息 "temperature for unknown questions: [...]"）
  pub fn save_checkpoint(&self, path: &Path) -> Result<PathBuf, GscDecisionError>;
  pub fn load_checkpoint(path: &Path, option_embeddings: Option<&IndexMap<String, Vec<Vec<f32>>>>) -> Result<Self, GscDecisionError>;
}
pub fn build_option_embeddings(questions: &IndexMap<String, QuestionSpec>,
  encode: &dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>) -> Result<IndexMap<String, Vec<Vec<f32>>>, GscDecisionError>;
```
- **未训练头初始化**：Python `torch.manual_seed(seed)` + `nn.Linear` 默认初始化（kaiming_uniform_ + bias uniform）。Rust 侧不做 torch 数值复刻（SPEC 未要求未训练头与 torch 逐位一致）；用 `rand_chacha::ChaCha8Rng::seed_from_u64(seed)` 生成确定性小权重（kaiming 缩放 + bias），种子默认由调用方传入。在文档注释说明不可逐位对拍 torch。
- **checkpoint 读取（`.pt`，Python torch.save ZIP/pickle 格式）**：用 `pytorch_reader::PytorchReader`：
  - 张量：`PytorchReader::with_top_level_key(path, "state_dict")` → `get("heads.<q>.linear.weight")` 等，`read()` 得字节，按 `dtype()`（F32/F64/F16/BF16）转 f32（`half` crate）。
  - 配置：`PytorchReader::load_config::<CheckpointHeader>(path, None)`，`CheckpointHeader { schema_version: Option<String>, dim: usize, choice_head: Option<String>, questions: IndexMap<String, Value>, temperature: Option<IndexMap<String, f64>> }`（参考实现 load_config 会跳过目标类型未命名的条目如 `state_dict`；用 `#[serde(default)]` 容忍缺省）。
  - 校验：`schema_version` 经 `crate::schema::migrate_checkpoint`/`is_compatible("1", v)`（缺省视为 1）；加载后校验 payload.dim == 由 weights 推断的 dim、choice_head 与服务一致、temperature 未知问题名报错、state_dict 形状兼容，不匹配返回错误（服务层记录 warning 后忽略）。
  - 键名：`heads.{name}.linear.weight/bias`；`heads.{name}.state_proj.weight`、`heads.{name}.option_proj.weight`。
  - **`option_embeddings` 不入文件**，由调用方传入（OptionScoring 时必需）。
- **checkpoint 写出**：safetensors 格式（`safetensors::serialize` + `__metadata__` 放 header JSON：`{schema_version, dim, choice_head, questions, temperature}`；tensor 名同 state_dict；f32）。文件扩展名 `.safetensors`（调用方传路径）。`load_checkpoint` 按文件头（首字节 `{`/`N` 长度前缀 vs ZIP `PK`）或扩展名分派 `.safetensors` 与 `.pt`。
- 测试（15–25 个）：三头前向数值（手算/对照 Python fixture）、温度缩放、option_scoring logits 公式、softmax/choice 并列取首项、validate 流程、evaluate 顺序、温度未知问题报错、safetensors 往返、`build_option_embeddings` 用 build_option_prompt 与 Hash 编码对齐、无 option_embeddings 时 option_scoring 报错。

### 3.2 W-pack：`src/pack/{mod.rs, metadata.rs, manifest.rs, signing.rs, index.rs}`（W-pack 独占）
REQ-PACK-LAYOUT-1, REQ-PACK-RESOLVE-2, REQ-PACK-SIGN-3, REQ-PACK-INDEX-4。先读：`src/packs_hub.py`(555)、`src/pack_signing.py`(281)、`src/heads_index.py`、`api/server/service.py` 中 `_find_checkpoint`/`_template_matches`/`_pack_dirs`/`_checkpoint_paths`/`warmup` 段。
```rust
// mod.rs
pub mod manifest; pub mod metadata; pub mod signing; pub mod index;
pub use ...;
// metadata.rs
pub struct PackCandidate { pub path: PathBuf, pub score: i32 ... }  // 按参考实现实现查找顺序：
pub fn find_checkpoint(checkpoint_dir: &Path, questions: &IndexMap<String,QuestionSpec>, dim: usize,
                       choice_head: &str, encoder_name: Option<&str>, index: Option<&SharedHeadsIndex>) -> Option<PathBuf>;
pub fn pack_dirs(checkpoint_dir: &Path) -> Vec<PathBuf>;         // <dir>/*/metadata.json 且 heads.pt 存在 + 根目录 heads.pt+metadata.json
pub fn checkpoint_paths(checkpoint_dir: &Path) -> Vec<PathBuf>;  // <dir>/*.pt + pack heads.pt，去重保序
pub fn template_matches(metadata: &Value, template: &str) -> bool;
pub fn warmup(...) -> Result<WarmupReport, GscDecisionError>;
pub enum UntrainedPolicy { Allow, Refuse, Fallback }  // parse: "allow"|"refuse"|"fallback"|"auto"（auto 依据显式 DECISION_CHECKPOINT_DIR）
```
- 查找顺序与规则逐字对齐 `service.py::_find_checkpoint` / REQ-PACK-RESOLVE-2：`<dir>/<signature>.pt` → 共享索引 lookup → 遍历 `<dir>/*/metadata.json`（精确签名优先；option_scoring 时模板签名匹配；dim 不匹配跳过记 fallback；同组内 encoder 尾段匹配优先；否则首个兼容）→ fallback 包（dim 不匹配）→ `<dir>/*/<signature>.pt` 兜底。metadata 字段名/缺省/`questions_signature` 与 `splits`/`metrics` 等结构照抄参考。
- `warmup`：遍历 `checkpoint_paths`，对每个 `heads.pt` 读取伴随 metadata；encoder 不匹配跳过；加载失败/dim 不匹配/choice_head 不匹配跳过告警；同签名保留先加载者；返回 `loaded` 计数与日志。**不做真实加载**（heads 加载由 service 回调注入：`load: &mut dyn FnMut(&Path, dim: usize) -> Result<Option<usize>, ...>` 或返回候选列表）——按参考实现语义用闭包参数，具体签名见下：
  `pub fn warmup(paths: &[PathBuf], expected_dim: usize, choice_head: &str, encoder_name: Option<&str>, load: &mut dyn FnMut(&Path, usize) -> Result<usize, GscDecisionError>) -> WarmupReport`
- **manifest.rs**（HF 拉取 pack）：`verify_manifest(root: &Path, require_signature: bool) -> Result<Manifest, GscDecisionError>`（`manifest.json`、`schema_version=='1'`、packs 非空、name 安全（无 `/` `\`、非 `.` `..`）、files 非空、文件名匹配 `[A-Za-z0-9._-]+`（用逐字符判定实现，不用正则）、sha256 64 hex、路径不逃逸、存在且 sha 匹配）；`parse_source(value) -> Result<PackSource, GscDecisionError>`（`owner/name[@revision]`）；`resolve_pack(...)` 负责缓存目录 `<cache>/<owner--name>/<revision>/`、命中即 verify、失败拒绝 symlink 后重下、`allow_patterns=[manifest.json, packs/*/*]`。下载器注入：`type Downloader = Box<dyn Fn(&PackSource, &Path, &[String]) -> Result<(), GscDecisionError> + Send + Sync>`；默认实现可返回 `BACKEND_UNAVAILABLE`（由 CLI 层用 hf-hub 提供，不强制 core 依赖 hf-hub）——**W-wire 不引入 hf-hub**。
- **signing.rs**：`SIGNATURE_ALG="Ed25519"`、`SIGNATURE_FIELD="signature"`、`KEY_ID_BYTES=8`；`PINNED_PUBKEYS` 含 `b862ead024018e5e=PoP6XcTi0jYTutNBJplktYEEkr7sa4feVcHBcE2/JBI=`；`canonical_payload(manifest) -> Vec<u8>`（去掉 `signature` 键的 `json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=False)`——**无空格紧凑分隔符**，注意与 `python_json_dumps` 默认分隔符不同，用 `serde_json::to_string` 对排序后的 `BTreeMap`/排序键 `Map` 或自写紧凑序列化函数，键排序按码点）；`verify_manifest_signature(manifest, keys: Option<&BTreeMap<String, VerifyingKey>>, require: bool) -> Result<Option<String>, GscDecisionError>` 返回 key_id；`sign_manifest(manifest, &SigningKey) -> Value`；`parse_public_key(text) -> Result<VerifyingKey, ...>`（base64/hex 32 字节/PEM）；`load_public_keys_from_env()`（`DECISION_PACK_PUBKEY`、`DECISION_PACK_PUBKEY_FILE`，`#` 注释、多行、PEM 块）与 `private_key_pem`/`load_private_key`/`generate_signing_key`。未知 key_id 或验签失败恒错；`DECISION_PACK_REQUIRE_SIGNATURE` 语义照参考。ed25519-dalek 2 API：`VerifyingKey::from_bytes(&[u8;32])`、`SigningKey::from_bytes(&[u8;32])`、`to_pkcs8_pem`/`from_pkcs8_pem`（`pkcs8::DecodePrivateKey`/`EncodePrivateKey` traits from `ed25519_dalek::pkcs8`）；SPKI PEM `VerifyingKey::from_public_key_pem`（`spki::DecodePublicKey` 经 `ed25519_dalek` 重导出）。若 trait 路径编译不确定，回报中标注。
- **index.rs**：`SharedHeadsIndex`（`INDEX_VERSION=1`, `INDEX_FILENAME="heads-index.json"`, `LOCK_FILENAME="heads-index.lock"`, `DEFAULT_MAX_ENTRIES=512`, `SHA_LIMIT_BYTES=256*1024*1024`, `LOCK_TIMEOUT_SECONDS=1.0`）：目录创建 0700（已存在宽权限告警）、文件 0600、`flock`（用 `fs2::FileExt::try_lock_exclusive` 重试 1s 超时）、原子写（tmp+rename）；`make_key(checkpoint_dir, signature, dim, choice_head, encoder) -> String`（`root|dim|choice_head|encoder|signature`）；`lookup(key, checkpoint_dir) -> Option<PathBuf>`（校验 checkpoint_dir、root mtime_ns、相对路径在 root 内、文件存在、mtime_ns/size、metadata 存在且 mtime/size、verify_sha 时 sha256 匹配（>256MB 跳过？按参考））；`store(...)`；`entries()`；`stats() -> Value`；索引目录不得等于 checkpoint 根（报错/拒绝）。时间戳用 `std::fs::Metadata::modified()` 转 ns。
- 测试 20–30 个：manifest 校验各失败分支、canonical payload 与 Python 对拍（fixture 字符串）、Ed25519 已知向量/自签验签往返、pinned key_id 计算、index 存取/过期/sha 校验、find_checkpoint 顺序 fixture（临时目录）。

### 3.3 W-backend-core：`src/backend/{mod.rs, protocol.rs, local.rs, cascade.rs, risk_cascade.rs, conformal_cascade.rs, router.rs}`（W-backend-core 独占；`backend/mod.rs` 还须声明 W-backend-http 拥有的 4 个模块）
REQ-CASCADE-BACKENDS-1, REQ-CASCADE-POLICY-2, REQ-CASCADE-USAGE-4, REQ-CASCADE-HTTP-3（协议部分）, REQ-RISK-FEWSHOT-4, REQ-CONF-CASCADE-2, REQ-ROUTER-MODES-1。先读：`src/backends/base.py`、`protocol.py`、`local.py`、`cascade.py`(含 RiskAware/Conformal 约 700 行？先 `wc -l`)、`src/question_router.py`。

```rust
// backend/mod.rs
pub const TEXT: &str = "text"; pub const IMAGE: &str = "image"; pub const VIDEO: &str = "video";
pub mod protocol; pub mod local; pub mod cascade; pub mod risk_cascade; pub mod conformal_cascade; pub mod router;
pub mod http; pub mod pricing; pub mod usage; pub mod benefit_cascade;   // 这 4 个由 W-backend-http 落盘

#[derive(Clone, Debug, PartialEq)]
pub enum MediaItem { Text(String), Bytes(Vec<u8>) }
#[derive(Clone, Debug, Default)]
pub struct MediaInput { pub images: Option<Vec<MediaItem>>, pub videos: Option<Vec<MediaItem>>, pub media_kwargs: Option<serde_json::Map<String, Value>> }
impl MediaInput { pub fn has_media(&self) -> bool; pub fn requested_modalities(&self) -> BTreeSet<String>; }

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Capabilities { pub modalities: BTreeSet<String>, pub accepts_feedback: bool }
#[derive(Clone, Debug)]
pub struct BackendResult { pub decisions: IndexMap<String, DecisionResult>, pub usage: IndexMap<String, Value> }

pub trait Backend: Send + Sync {
  fn name(&self) -> &str;
  fn capabilities(&self) -> Capabilities;
  fn readiness(&self) -> Value;   // {ready: bool, ...}
  fn decide(&self, state: &str, questions: &IndexMap<String, QuestionSpec>, media: &MediaInput) -> Result<BackendResult, GscDecisionError>;
  fn decide_many(&self, states: &[String], questions: &IndexMap<String, QuestionSpec>, media: &MediaInput) -> Result<Vec<BackendResult>, GscDecisionError>;
  // 可选钩子（默认 None/false）
  fn risk_model(&self) -> Option<Arc<ErrorRiskModel>> { None }
  fn risk_budget(&self) -> Option<f64> { None }
  fn policy(&self) -> Option<&str> { None }
  fn conformal_info(&self) -> Option<Value> { None }
  fn benefit_info(&self) -> Option<Value> { None }
  fn escalation_reason(&self) -> Option<String> { None }     // 最近一次调用原因（Mutex 内部记录）
  fn few_shot_questions(&self) -> Vec<String> { Vec::new() }
  fn example_counts(&self) -> IndexMap<String, usize> { IndexMap::new() }
  fn feedback_examples(&self) -> IndexMap<String, Vec<(DecisionResult, bool)>> { IndexMap::new() }
  fn feedback_restored(&self) -> usize { 0 }
  fn explore_calls(&self) -> u64 { 0 }
  fn add_examples(&self, question: &str, decisions: &[DecisionResult], correct: &[bool]) -> Result<Option<Arc<ErrorRiskModel>>, GscDecisionError> { Ok(None) }
  fn feedback_store(&self) -> Option<Arc<dyn FeedbackStore>> { None }
  fn close(&self) {}
}
pub fn requested_modalities(has_text: bool, media: &MediaInput) -> BTreeSet<String>;
pub fn missing_modalities(requested: &BTreeSet<String>, supported: &BTreeSet<String>) -> BTreeSet<String>;
pub fn backend_readiness(backend: &dyn Backend) -> Value;  // 参考 base.py::backend_readiness
pub fn decide_many_states(...);  // 参考 base.py::decide_many_states 语义（含 backend.decide_many 默认回退？——按参考）
```
- `usage` 是 `IndexMap<String, Value>`，键名与 Python 字典完全一致（"trained","route","escalated","reason","transferred","fallback" 等）。
- `protocol.rs`：`result_to_answer(&DecisionResult) -> Value`、`answer_to_result(&Value) -> Result<DecisionResult, GscDecisionError>`、`spec_to_request(&QuestionSpec) -> Value`（noul criteria 为 list/null；choice 含 options+criteria；score 含 levels+criteria；instructions 必含；与 Python `spec_to_request` 对齐）。`_number`/`_unit`/`_probabilities` 校验语义对齐。
- `local.rs`：`pub trait LocalEngine: Send + Sync { fn modalities(&self) -> BTreeSet<String>; fn decide(&self, state: &str, questions: &IndexMap<String, QuestionSpec>, media: &MediaInput) -> Result<IndexMap<String, DecisionResult>, GscDecisionError>; }`；`pub struct LocalHeadsBackend { engine: Arc<dyn LocalEngine>, name: String, router: RouterConfig }`（`new(engine)` 默认 name "local"；`router` 用于问题路由，默认 off）。实现 `Backend`：`_trained`（通过 `questions` 检查 engine 是否 trained —— 用 `LocalEngine::trained(&questions) -> Option<bool>` 扩展方法，默认 None）、`_route`（router 路由）、`_remap`（把目标结果复制给原始名）、`_usage`（参考 local.py 精确键：包含 `trained`、`route`（"option_scoring"/"transferred"/"local"）、`transferred`、`escalated: 0` 等，逐字对齐 local.py）。扩展 `LocalEngine` trait：
  ```rust
  fn trained(&self, questions: &IndexMap<String, QuestionSpec>) -> Option<bool> { None }
  fn known_specs(&self) -> IndexMap<String, QuestionSpec> { IndexMap::new() }
  ```
  `LocalEngine::decide` 输出若缺 question 结果或多余 → 报错（不静默）。
- `router.rs`：`ROUTER_MODES=["off","exact","embedding"]`、`DEFAULT_THRESHOLD=0.9`、`normalize_instructions(&str) -> String`（lower + 非 `[0-9a-zа-яё]` 转空格 + 压缩空白：逐字符判定，禁止 regex）、`spec_key(&QuestionSpec) -> SpecKey`、`route_questions(questions, catalog, mode, threshold, encode: Option<&dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>>) -> Result<(IndexMap<String,QuestionSpec>, IndexMap<String,String>), GscDecisionError>`（语义逐字对齐 `src/question_router.py`）。
- `cascade.rs`：`DEFAULT_THRESHOLD=0.6`；`CascadeBackend { primary: Arc<dyn Backend>, fallback: Arc<dyn Backend>, threshold: f64, last_reason: Mutex<Option<String>> }`；`new(primary, fallback, threshold)` 校验 0..=1；`untrained_falls_back()`；`decide`/`decide_many` 按 REQ-CASCADE-POLICY-2（模态缺失整单 fallback reason 'modality'；primary 抛 UNTRAINED 且引擎 untrained_policy=='fallback' → 整单 fallback reason 'untrained'；单状态：uncertain 子集非空才调 fallback.decide(state, subset) 一次；合并 primary decisions + fallback decisions；decide_many 逐状态、每个有不确定的状态各调一次 fallback；usage.escalated = 不确定问题总数（modality/untrained 时为 len(questions)）；`_merge_usage` 与 `_record_many` 对齐参考）。`Capabilities`：modalities = primary ∪ fallback；accepts_feedback=false。`readiness` = primary.ready 且 fallback 不可用则 degraded=true。
- `risk_cascade.rs`：`RiskAwareCascadeBackend`（含 few-shot、反馈恢复、`add_examples`、`example_counts`、`few_shot_questions`、`feedback_examples`、`feedback_examples`、`escalation_reason`、`risk_budget`、`risk_model()`、内部 `RwLock<HashMap<String, Vec<Example>>>` 等线程安全状态；RNG 用 `Mutex<ChaCha8Rng>` 或 `rand::rngs::StdRng` seeded）。构造参数用 builder/struct：
  ```rust
  pub struct RiskAwareConfig { pub risk_budget: f64, pub gate: Option<Value>, pub fallback_threshold: f64, pub gate_delta: f64,
    pub few_shot_n: Option<usize>, pub reference: Option<(Vec<[f64;6]>, Vec<f64>)>, pub feedback_path: Option<PathBuf>,
    pub max_examples_per_question: usize, pub max_questions: usize }
  impl RiskAwareCascadeBackend {
    pub fn new(primary: Arc<dyn Backend>, fallback: Arc<dyn Backend>, risk_model: Arc<ErrorRiskModel>, risk_budget: f64, cfg: RiskAwareConfig) -> Result<Self, GscDecisionError>;
  }
  ```
  常量为 `RISK_FEEDBACK_MAX_PER_QUESTION=1000`、`RISK_FEEDBACK_MAX_QUESTIONS=256`。升级判定：`gate_rejected`（`!gate_verdict(gate, gate_delta).0`）→ `confidence < fallback_threshold`；否则 `predict_error > risk_budget`（问题 few-shot 模型优先）。`escalation_reason`：gate_rejected → 'risk_gate' 否则 'risk'。few-shot：`add_examples` 新问题超 max_questions 抛 `ErrorCode::FeedbackLimitExceeded`；先写日志（`FeedbackStore`，record 用 `crate::store::feedback::decision_to_record` 加 `kind:"risk"`,`question`）再入内存；每问题保留最新 max_examples_per_question；`len(bucket)<few_shot_n` → 返回 None；已有模型且 pending<few_shot_n → None；否则 fit 并返回新模型；`reference` 来自构造参数或其它问题样本；恢复：`feedback_path` 存在时从日志 `kind=risk` 恢复 examples（截断到上限），`few_shot_n` 启用时对 `len>=few_shot_n` 立即 fit；`restored_examples` 总数。逐字对齐 `cascade.py` 的 `RiskAwareCascadeBackend`（先读该文件 340 行往后）。
  `accepts_feedback = few_shot_n.is_some()`。
- `conformal_cascade.rs`：`ConformalCascadeBackend`：`new(primary, fallback, risk_model, certificate: &Value, fallback_threshold)`；`validate_certificate` 先验；super(risk_budget = max(threshold,0.0), gate = cert.gate or {accepted:true,worse:[]}, gate_delta=0, few_shot_n=None)；escalation_reason: gate_rejected→'conformal_gate' 否则 'conformal'；policy() -> Some("conformal")；`conformal_info() -> Value`（字段：alpha,delta,threshold,coverage,risk,upper_bound,calibration_n,gate('rejected'|'ok'),gate_worse,test? 见 REQ-CONF-CASCADE-2）；升级判定：gate_rejected → `confidence < fallback_threshold`，否则 `predict_error > certificate_threshold`（注意 Python 用 certificate threshold 与 risk budget 的差异，读 `backends/conformal.py` 对齐）；`accepts_feedback=false`。
- 测试 20–30 个：protocol 往返、router 三模式、local 路由/使用字段、cascade 阈值/模态/untrained、risk few-shot 触发表、conformal 判定与 info 字段。

### 3.4 W-backend-http：`src/backend/{http.rs, pricing.rs, usage.rs, benefit_cascade.rs}`（W-backend-http 独占，不写 backend/mod.rs）
先读：`src/backends/http.py`、`src/pricing.py`、`src/backends/benefit.py`(485 行)、`api/server/usage.py`。
- `pricing.rs`：`DEFAULT_ENV="DECISION_PRICE_TABLE"`；`PriceTable { models: IndexMap<String,f64>, default_per_call_usd: Option<f64> }`；`PriceTable::from_value(&str | &Path | &Value)` 支持 JSON 文件或 inline JSON 文本或对象 `{models:{name: number|{per_call_usd}}, default_per_call_usd?}` 或扁平 `{name:number}`；价格有限 ≥0；空表报错；`price(model) -> Option<f64>`（models 命中否则 default）；`as_dict() -> Value`（`{models, default_per_call_usd}`）；`load_price_table(Option<&str>)`。
- `usage.rs`：`SERVER_USAGE_FIELDS = ["abstained","abstentions","cost_usd","latency_ms","route"]`；`strip_server_usage(Option<&Map<String,Value>>) -> Option<Map<String,Value>>`（递归移除顶层与 `fallback` 字典内的这几个键）；`classify_route(...)`、`compute_cost(...)`（REQ-CASCADE-USAGE-4：`cost_units = round(price*calls,8)` 或 `round(escalation_cost*escalated,6)`；`cost_usd` 规则见 REQ 原文；`latency_ms=round(elapsed_ms,3)`；Python round 语义与 benefit `round_six` 一致，自写 `round_to(x, digits)` 复刻 Python banker's rounding——可用 `format!` + parse 对 8 位/6 位/3 位，注意边界与参考对拍）；`merge_batch_usage(...)`（trained 三态合并、escalated 求和、fallback 取首个、transferred 求和（0 省略）、route 取首个 option_scoring、`decisions = Σ len`、latency 整批 elapsed）。
- `http.rs`：`HttpSystemOneBackend`：
  ```rust
  pub struct HttpSystemOneBackend { base_url: String, model: String, modalities: BTreeSet<String>, timeout: Duration, retries: usize, client: reqwest::blocking::Client, ... }
  impl HttpSystemOneBackend {
    pub fn new(base_url: &str, model: &str, modalities: &[String], timeout_secs: f64, retries: usize) -> Result<Self, GscDecisionError>;
  }
  impl Backend for HttpSystemOneBackend { ... }
  pub fn parse_modalities(value: &str) -> Result<Vec<String>, GscDecisionError>;  // 逗号分隔 → 去重排序（对齐 http.py::parse_modalities）
  ```
  常量 `DEFAULT_TIMEOUT=60.0`, `DEFAULT_RETRIES=1`, `RETRY_BACKOFF=0.2`, `RETRY_STATUS={429,500,502,503,504}`, `READY_PROBE_TIMEOUT=1.0`, `CONNECT_TIMEOUT=10.0`。请求体 `{model,state,questions:{name:spec_to_request},images?,videos?,media_kwargs?}`（仅非 None 时出现；images 为字符串或 base64? 按参考 http.py 原样）；`POST {base}/v1/systemone`；解析 `answers` 逐个 `answer_to_result`；`usage` 校验（必须对象；`escalated` 非负整数；`trained` bool|null；`reason` string|null；否则 `ErrorCode::BackendUnavailable`）。预算/重试：timeout 覆盖全部尝试；仅网络错误/超时/RETRY_STATUS 重试；退避 0.2s 不超剩余预算；4xx 立即 BackendUnavailable（带 status_code）；连接超时 10s；readiness probe `GET {base}/health` 或 `{base}/ready`? **读 http.py::readiness 对齐**，1s 超时。`decide_many` 逐状态调用。用 `reqwest::blocking`（带 `timeout`/`connect_timeout`），重试循环用 `std::thread::sleep`。
- `benefit_cascade.rs`：`BenefitAwareCascadeBackend`：`BenefitConfig { remote_accuracy: RemoteAccuracy, escalation_cost: f64, error_cost: f64, shrinkage: f64, explore: f64, explore_seed: Option<u64>, ledger_size: usize, feedback_path: Option<PathBuf>, gate: Option<Value>, fallback_threshold: f64, bound: Bound }`（`Bound ∈ {Point, Lower}` 影响 remote accuracy 取值）；内部 `Mutex`/`RwLock` 状态：`_observed: HashMap<String,(bool, u64)>`、`_weighted: HashMap<String,(f64,f64)>`、`_remote_log: HashMap<String, VecDeque<(Fingerprint,Fillicity)>>`、rng `Mutex<ChaCha8Rng>`、`explore_calls: AtomicU64`、`restored_examples`。decision 指纹 `(type, choice/score值, confidence)`（用 benefit 的 `decision_fingerprint`，f64 需可实现 Eq/Hash：用其字符串表示作为键）。逐条实现 REQ-BENEFIT-POLICY-1、REQ-BENEFIT-FEEDBACK-2、REQ-BENEFIT-EXPLORE-3 与 `src/backends/benefit.py` 的 `BenefitAwareCascadeBackend`（先读源码）。`benefit_info() -> Value` 字段对齐 PRD-REQ-BENEFIT-09-AC04 / benefit.py。`_on_escalated` 在每次 decide/decide_many 前清空线程局部 propensities → Rust 无线程局部（并发安全），改为**每次调用局部 `Vec<(String,f64)>`** 传入上游；`add_examples` 只处理有匹配 fingerprint 的项。
- 测试 15–25 个：价格表解析各形态/非法、strip 递归、route/cost 各分支、merge batch usage、Benefit 更新/探索/IPS/lock 匹配。

### 3.5 W-store2：`src/store/{sqlite.rs, audit.rs, stats.rs}`（W-store2 独占；不改 `store/mod.rs`，主会话在集成时补 `pub mod` 声明）
先读 `src/feedback_store.py`（SQLite 段）、`api/server/decision_log.py`(509)、`api/server/stats.py`、`api/server/policy.py`。
- `sqlite.rs`（`#[cfg(feature = "sqlite")]` 整个文件用 `#![cfg(feature = "sqlite")]`? 不行——文件内写 `#![cfg(...)]` 无效；改为 `store/mod.rs` 集成时用 `#[cfg(feature="sqlite")] pub mod sqlite;`，文件本身无需 cfg）：`SqliteFeedbackStore { path: PathBuf, limit: usize, conn: Mutex<rusqlite::Connection>, last_id: AtomicI64, cache: RwLock<Vec<Value>>, read_only: bool }`；
  `new(path, limit, read_only)`：目录路径报错；`PRAGMA user_version=1`；`PRAGMA journal_mode=WAL`；`busy_timeout` 5000ms；建表 SQL 照抄 REQ-STORE-SQLITE-2（含 `dedup_key TEXT NOT NULL UNIQUE`）；文件权限 0600；`append`：单事务 `BEGIN IMMEDIATE`、每记录 payload=`python_json_dumps`（sort_keys=True, ensure_ascii=False）、`dedup_key=sha256(payload)` hex、`INSERT OR IGNORE`、`DELETE FROM feedback WHERE id NOT IN (SELECT id FROM feedback ORDER BY id DESC LIMIT ?)`、`COMMIT`、错误 ROLLBACK，`SQLITE_BUSY`/锁冲突映射 `ErrorCode::FeedbackStoreBusy`（503）；`load(kind)`/`stats()` 读最近 limit 条（刷新缓存）；`read_only` append 报错；实现 `FeedbackStore` trait。rusqlite 0.32 API：`Connection::open`、`busy_timeout(Duration)`、`pragma_update(None, "journal_mode", "WAL")`、`execute_batch`、`prepare_cached`、`params![]`、`rusqlite::Error::SqliteFailure(err, _)` 判 `ErrorCode::DatabaseBusy`。返回 `Result<_, GscDecisionError>`。测试用 `#[cfg(test)]`（feature sqlite 开启时才编译该模块，测试自然在其中）：建表/去重/裁剪/load kind 过滤/read_only/busy 错误映射。
- `audit.rs`：常量 `AUDIT_TTL_HOURS_DEFAULT=168`、`AUDIT_MAX_EVENTS_DEFAULT=100000`、`AUDIT_MAX_BYTES_DEFAULT=50000000`；`AuditKey`（`key_id = hex(sha256(key)[..8])`）、`parse_key_file(path)`（每行一个 32 字节 hex/base64、`#` 注释；首行当前密钥；文件不得 group/world 可读否则错误）、`encrypt_state(key, decision_id, state) -> Value {v:1,alg:"AES-256-GCM",key_id,nonce:base64(12B),ct:base64}`（AAD = `decision-cascade:audit:state:v1:` + decision_id；aes-gcm 0.10：`Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key))`、`Nonce::from_slice(&nonce12)`、`cipher.encrypt(nonce, Payload { msg: state.as_bytes(), aad: aad.as_bytes() })`）、`decrypt_state(keys, decision_id, enc) -> Option<String>`（按 key_id 选密钥；失败/无密钥 None）；`DecisionAuditLog { path, state_enabled, keys: Vec<(key_id, [u8;32])>, ttl_hours, max_events, max_bytes, ... Mutex<...> }`：`new(path, state_enabled, key_file, ttl_hours, max_events, max_bytes)`（目录 0700、文件 0600）、`record(entry)`（字段：v=1, decision_id, ts(UTC `%Y-%m-%dT%H:%M:%SZ`), questions{name:type}, decisions{name:result_dict}, usage, trained, backend, policy?, state? 或 state_enc?；`exclude_none` 语义）、`get(id)`/`get_many`/`delete(id) -> bool`/`is_expired`/`compact()`（每 1000 次或超字节上限：按 TTL 与 max_events/max_bytes 裁剪，原子重写）、追加失败仅告警不破坏响应（返回 Result 让调用方决定；提供 `try_record` 永不 panic）。JSONL 每行用 `python_json_dumps`。chrono 用 `Utc::now()`。测试 12–20 个（加解密往返/AAD 绑定/key_id 轮换/过期/删除/compact/权限）。
- `stats.rs`：`Stats`（`Mutex<StatsInner>`：decisions/abstained/escalated/routes Counter/feedback_events/feedback_questions）；`observe(decisions: &IndexMap<String,DecisionResult>, usage: &BackendResult usage...)`— 精确签名按 `api/server/stats.py` 读后定；`observe_feedback`；`snapshot(cache, packs, calibration) -> Value`；`apply_budget_abstentions` 若在 stats 里（参考 main.py）则在 service/policy 层。`expected_calibration_error(pairs: &[(f64 /*p*/, bool /*correct*/)]) -> f64`（10 bins，index=min(9,max(0,(p*10) as i32))）；`drift_report(examples: &IndexMap<String, Vec<(DecisionResult,bool)>>, known: &BTreeSet<String>, ece_threshold: f64, min_examples: usize) -> Option<Value>`；`calibration_payload(...) -> Option<Value>`（catalog/example_counts/few_shot 输入由调用方传入，字段见 REQ-STORE-STATS-4：questions{name:{examples,ece,gate,retrained}}、retraining_threshold、drift、unpacked、gate 缺失 'unknown'、pack ece 取 metrics.val|test|train.questions[name].ece）。常量 `DEFAULT_DRIFT_ECE=0.15`、`DEFAULT_DRIFT_MIN_EXAMPLES=20`。测试 12–18 个（ECE 10-bin 边界、drift 判定、snapshot 字段/rate 分母 0）。

### 3.6 W-media：`src/media/{mod.rs, video.rs}`（W-media 独占）
REQ-MEDIA-VALIDATION-1, REQ-MEDIA-VIDEO-2, REQ-MEDIA-FUSION-3。先读 `src/media/__init__.py`、`src/media/video.py`、`src/encoder/vision.py`、`service.py` 的 `_media_settings/_encode_media/_fuse`。
- `pub const DEFAULT_MEDIA_WEIGHT: f64 = 0.5; pub const DEFAULT_VISION_DIM: usize = 512;`（vision dim 1..8192）；`DEFAULT_MEDIA_MAX_BYTES=10_000_000`（1..100_000_000）；`DEFAULT_MEDIA_MAX_PIXELS=40_000_000`（1..1_000_000_000）。
- `MediaSettings { root: Option<PathBuf>, max_bytes: u64, max_pixels: u64, vision_dim: usize }`；`resolve_media_ref(item: &MediaItem, settings: &MediaSettings) -> Result<ResolvedMedia, GscDecisionError>`（bytes 检查大小；`data:` 解析 base64（必须 `;base64,` 头与逗号；非法报错；解码后检查大小）；无 root → inline UTF-8 检查大小（字节长度）；有 root → 相对路径拼 root，symlink 拒绝（`symlink_metadata`），`canonicalize` 后仍须在 root 下，stat 必须普通文件，大小 ≤ max_bytes，读取至多 max_bytes+1 验证未增长）；所有错误消息不含路径/内容 → `ErrorCode::MediaInvalid`。
- 图像解码（`#[cfg(feature = "vision")]`）：先读宽高（`image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()` → `into_dimensions()`）检查 `w*h <= max_pixels`；解码失败/超限 → MediaInvalid；转 RGB8。无 feature 时提供函数返回 `ErrorCode::MediaInvalid`（或 `Unsupported`？用 MediaInvalid，消息 "image decoding not enabled"）——实现时 `#[cfg(feature="vision")]`/`#[cfg(not(...))]` 双分支，注意不引入未使用 import。
- `video.rs`：`VideoTool { ffmpeg: PathBuf, ffprobe: PathBuf, max_seconds: f64, timeout: Duration }`；`detect(env_mode: "auto"|"on"|"off", max_seconds, timeout) -> Result<Option<VideoTool>, GscDecisionError>`（auto：检查 ffmpeg/ffprobe 存在且版本 ≥4.4（`ffmpeg -version` 首行解析），否则禁用并告警；on 缺失报错；off 禁用）；`probe(&self, path: &Path) -> Result<VideoInfo {width,height,duration}, GscDecisionError>`（命令参数逐字照 REQ-MEDIA-VIDEO-2：`ffprobe -v error -select_streams v:0 -show_entries stream=width,height,codec_name:format=duration -of json`；非 0/超时/非法 JSON 报错；duration ≤ max_seconds；空/超 max_bytes 报错）；`frames(&self, path, max_frames: usize, max_pixels: u64) -> Result<Vec<Vec<u8>>, GscDecisionError>`（`ffmpeg -v error -i <path> -vf fps=... ?` 逐字照 video.py；PNG image2pipe 按 PNG 签名切帧；最多 max_frames 帧；逐帧解码校验像素 ≤ max_pixels；无帧报错；错误不含 stderr/路径）。用 `std::process::Command` + 超时（`wait_timeout` 无 crate → 用 `child.try_wait` 轮询 5ms 计 deadline，超时 kill）。临时文件 O_EXCL 0600（`OpenOptions::create_new(true).mode(0o600)`）并在临时目录清理。
- 视觉编码：`pub trait VisionEncoder: Send + Sync { fn encode_images(&self, images: &[Vec<u8>]) -> Result<Vec<Vec<f32>>, GscDecisionError>; fn encode_videos(&self, videos: &[Vec<Vec<u8>>]) -> Result<Vec<Vec<f32>>, GscDecisionError>; fn dim(&self) -> usize; fn name(&self) -> &str; }`；`HashVisionEncoder { dim: usize }`（实现 REQ-MEDIA-FUSION-3：64 字节分块 blake2b(digest_size=8) int % dim 累加；L2；空返回空/`[0,dim]` 行；encode_videos 每视频帧向量均值）。`encode_media(images: Option<&[Vec<u8>]>, videos: Option<&[Vec<Vec<u8>>]>, encoder, max_frames, media_weight) -> Result<Option<Vec<f32>>, GscDecisionError>`（images 编码向量 mean(0)；videos mean(0)；拼接后 stack().mean(0)）；`fuse_features(features: &mut [Vec<f32>], media: &[f32], weight: f64)`（`features + weight * project(media)`，project 同文本投影：dim 相等原样否则 eye 截断/补零）；`media_settings_from_kwargs(media_kwargs) -> Result<(usize /*max_frames 1..64 默认 8 or 参考值*/, f64 /*media_weight 有限 [0,1] 默认 0.5*/), GscDecisionError>`（非法 → MediaInvalid）。
- 测试 15–22 个：resolve 各分支（data URI/大小/逃逸/symlink/增长）、HashVision 确定性向量（与 Python 对拍 fixture 用 blake2b 自算）、视频均值/融合/投影。

### 3.7 W-config：`src/config/{mod.rs, device.rs}`（W-config 独占）
REQ-GPU-DEVICE-1, REQ-SEC-LIMITS-1, REQ-ENC-TEXT-2（env 名）, REQ-MEDIA-*, REQ-CASCADE-* 环境变量；先读 `api/server/limits.py`、`src/device.py`、`api/server/main.py` 中环境变量读取段（grep `DECISION_`）。
- `config/mod.rs`：`DecisionConfig`（全量强类型字段 + 默认值，来源 `from_env()` 与 builder 链式 `with_*`；也允许 `from_map(&HashMap<String,String>)` 便于测试与嵌入式调用）。包含：checkpoint_dir, encoder_backend, device, dtype, feature_dim(768, 1..8192), max_length(256), encode_batch(16,1..4096), model_id, encoder_kind, vision_model_id, vision_dim(512), media_root, cache_size(256), heads_cache_size(64), choice_head("linear"), untrained("allow"|auto), warmup(bool), backend("local"|"http"|"cascade"), backend_url, backend_model("remote"), backend_modalities("text"), backend_timeout(60), backend_retries(1), cascade_fallback_url, cascade_fallback_model, cascade_fallback_modalities, cascade_policy, cascade_threshold(0.6), cascade_risk_budget, cascade_escalation_cost, cascade_error_cost, cascade_feedback_shrinkage(50), cascade_explore(0), cascade_explore_seed, cascade_remote_accuracy, cascade_remote_accuracy_bound, risk_model_path, risk_gate_delta, risk_few_shot_n(10), conformal_path, feedback_path, feedback_backend("jsonl"), price_table, question_router("off"), question_router_threshold(0.9), decision_threshold, abstain_confidence(0.6), decision_log, decision_log_state, decision_log_key_file, decision_log_ttl_hours(168), decision_log_max_events(100000), decision_log_max_bytes(50000000), heads_index_dir, heads_index_verify_sha, pack_repo, pack_cache, pack_pubkey, pack_pubkey_file, pack_require_signature, limits（max_state_chars=32768, max_instructions_chars=4096, max_questions=256, max_options=255, max_option_chars=1024, max_media_items=8, max_body_bytes=2097152, max_risk_budget=1.0, max_cost_units=1.0, max_cost_usd=1.0, max_latency_ms=5000.0）, video("auto"), video_max_seconds(120), video_timeout(10), media_max_bytes, media_max_pixels, device_rank("performance"), device_cache("data/device_rank.json"), seed(0)。
  按参考 `limits.py::parse_dim/parse_float` 语义：非法值 **启动错误**（Rust 返回 `Result<DecisionConfig, GscDecisionError>`）；解析整数/浮点、上下界、名称出现在错误消息。`DecisionConfig::validate()` 做跨字段校验（如 `vision_model_id` 需 `media_root`；http 后端需要 `backend_url` 等——按参考错误消息）。默认 `DECISION_ENCODER_BACKEND=auto`、`DECISION_DEVICE=auto`、`DECISION_DTYPE=float32`，未知值报错；`DECISION_FEATURE_DIM`、`DECISION_MAX_LENGTH` 等。
  `DECISION_DEVICE_RANK=performance|static`（默认 performance）；`DECISION_DEVICE_CACHE` 默认 `data/device_rank.json`，空串禁用。
- `config/device.rs`：`DeviceSpec` 枚举（`Cpu, Cuda(Option<usize>), Hip(Option<usize>), Mps, Intel(Option<usize>)`）`parse_device_spec(&str) -> Result<DeviceSpec, GscDecisionError>`（`auto|cpu|cuda|cuda:N|hip|hip:N|mps|intel|intel:N`，未知/负索引报错）；`DeviceBackend` 枚举；`DeviceCandidate { backend, index, score: Option<f64>, selected: bool, reason: Option<String> }`；`DeviceProbe` trait：`fn backend(&self) -> DeviceBackend; fn name(&self) -> &'static str; fn probe(&self) -> Vec<ProbeCandidate>; fn benchmark(&self, cand: &ProbeCandidate) -> Result<f64, String>;`；`DeviceRegistry { probes: Vec<Box<dyn DeviceProbe>> }`（`register`；`available_backends()`）；`select_device(spec: &DeviceSpec, rank: DeviceRank, registry: &DeviceRegistry, dtypes: ..., cache: Option<&Path>, gpu_fingerprint: &str) -> Result<ResolvedDevice, GscDecisionError>`：显式设备跳过排序并校验可用性（不可用报错）；`auto` 枚举全部候选 → 确定性微基准（`benchmark`，由 probe 提供；CPU probe 内置纯 Rust GEMM/attention 代表形状微基准，固定 warmup/repeat/seed；线程数固定）→ 评分排序 → tie-break `cuda>hip>mlx>intel>cpu` + 索引升序；`static` 按同样优先级不测分；缓存文件 `{version, gpu_fingerprint, candidates:[{backend,index,score,selected,reason}], selected}` 读写（失效重测；文件损坏/JSON 非法 → 忽略重测并告警，不崩）；探测失败候选记 reason 跳过不影响启动；显式设备失败=启动错误。返回 `ResolvedDevice { selected: DeviceCandidate, candidates: Vec<DeviceCandidate> }`。测试 12–18 个（parse、tie-break、static 顺序、缓存失效、显式不可用报错）。

### 3.8 W-service：`src/service/{mod.rs, policy.rs, explain.rs}`（W-service 独占）
REQ-LIB-EMBED-1, REQ-EXPLAIN-PAYLOAD-1, REQ-POLICY-FIELDS-1, REQ-POLICY-ABSTAIN-2, REQ-ENC-CACHE-3, REQ-PERF-BATCH-1, REQ-PERF-CONCURRENCY-2。先读 `api/server/service.py`(1177)、`api/server/policy.py`、`src/explain.py`、`api/server/main.py` 的 `/decisions` 流程段。
- `policy.rs`：`PolicyMode { Off, Abstain, Risk, Conformal }`；`Policy { mode, risk_budget: Option<f64>, max_cost_units: Option<f64>, max_cost_usd: Option<f64>, latency_ms: Option<f64> }`（serde `deny_unknown_fields`）；`validate_policy(&Policy, &DecisionLimits) -> Result<(), GscDecisionError>`（负/非有限 → RequestInvalid；超限 → `ErrorCode::PolicyLimitExceeded` 422）；`apply_policy(...)`（REQ-POLICY-ABSTAIN-2：off/abstain/risk/conformal 判定 + `_apply_budget_abstentions`（cost_units/cost_usd/latency）+ 输出 `abstained` 排序列表、`abstentions` map；risk 无 risk_model/budget → PolicyUnsupported 409；conformal 需 backend.policy()=="conformal" 且 gate 未拒（否则 PolicyUnsupported）；max_cost_usd 外部模型无价格 → PolicyUnsupported）。
- `explain.rs`：REQ-EXPLAIN-PAYLOAD-1（读 `src/explain.py` 与 `service.py::explain`；`EXPLAIN_MAX_SOURCE=500`、`EXPLAIN_NEIGHBORS=5`、`EXPLAIN_MAX_NEIGHBORS=20`）：`option_scores(result) -> Vec<Value>`、`neighbor_matches(result,label) -> bool`、`cosine_distances`、`rank_neighbors`；`explain(state, questions, decisions, neighbor_source) -> Result<IndexMap<String,Value>, GscDecisionError>`（字段逐字对齐参考：per-question `option_scores`, `neighbors{...}`）。
- `mod.rs`：
  - `pub mod explain; pub mod policy;`
  - `DecisionService { encoder: Arc<dyn StateEncoder>, dim, seed, checkpoint_dir, choice_head, untrained_policy, question_router..., feature_cache: Mutex<LruCache<String, Vec<f32>>>, heads_cache: Mutex<LruCache<String, Arc<HeadsEntry>>>, ... }`（线程安全！所有可变状态 `Mutex/RwLock`；无全局状态；可同进程多实例）。`new(config ...)` 或 `DecisionService::from_config(&DecisionConfig, ...)`；关键方法：`modalities()`, `known_questions()`, `encoder_id()`, `get_heads(dim, questions) -> Result<Arc<DecisionHeads>, GscDecisionError>`（LRU 键 `{dim}:{signature}` 容量 heads_cache_size 1..1024；未训练头按 untrained policy：allow 用 seed 初始化、refuse/fallback 抛 UNTRAINED_HEADS；加载 checkpoint 校验 payload.dim/choice_head/state_dict 形状，不匹配告警忽略；`option_scoring` 时现算 option embeddings），`is_trained`, `info()`, `readiness()`, `known_specs()`, `route()`, `catalog()`, `warmup()`, `save_heads()`, `decide`/`decide_many`（`#replicate service.py::decide`，含特征缓存 LRU（键 prompt；0 关闭；去重批编码；有 media 时 decide 禁用缓存；decide_many 始终启用）、masked_mean_pool 无 → 用 `StateEncoder` 输出）、`catalog_info` 等；实现 `LocalEngine` trait（供 `LocalHeadsBackend` 使用）；`DecisionEngine`（同步库 API，组合 `DecisionService` + `Backend` + `Stats` + audit log + feedback store，暴露 `decide(state, questions, media) -> Result<DecisionResponse, GscDecisionError>`、`decide_many`、`feedback`、`calibrate`、`info`、`readiness`、`shutdown`；返回类型化 `DecisionResponse { decisions: IndexMap<String, DecisionResult>, usage: IndexMap<String, Value>, abstained: Vec<String>, abstentions: IndexMap<String,String>, ... }`）；`AsyncDecisionEngine`（包装 `DecisionEngine`，`async fn decide` 用 `tokio::task::spawn_blocking`? 需要 tokio → **核心库不依赖 tokio**：用 `std::thread`/`std::sync::mpsc` 或 `async fn` 直接同步调用（无 await 点）。实现为 `pub async fn decide(&self, ...)` 直接调用同步引擎，不 spawn；说明文档）。`DecisionResponse` 提供 `to_json(&self) -> Value` 生成 HTTP 形状。
  - 精确定义 `DecisionEngine::new(config: DecisionConfig) -> Result<Self, GscDecisionError>`（构建 encoder/backend/service/audit/stats；校验配置；backend="local" → `LocalHeadsBackend`；"http" → `HttpSystemOneBackend`；"cascade" → `CascadeBackend`/`RiskAware`/`Conformal`/`BenefitAware` 按 `cascade_policy` 选，以及 price table、risk.json、conformal.json 加载；untrained/refuse/fallback 策略）。
- 测试 15–25 个：policy 校验/超限/abstain 各分支、预算 abstentions、service 缓存与去重、heads LRU、explain 字段、DecisionEngine 端到端（本地 Hash+未训练头）decide/decide_many/info/readiness。

### 3.9 W-kernels：`src/kernels/{mod.rs, cpu.rs, ops.rs, graph.rs}`（W-kernels 独占）
REQ-KERNEL-STACK-5（CPU 部分）+ REQ-PERF-BATCH-1。先读 `SPEC/12-ALGORITHMS.html` 算法段 + `src/encoder/pooling.py`、`transformer.py`、`factory.py`、`vision.py`（了解图与池化/投影）。
- `mod.rs`：`pub mod cpu; pub mod ops; pub mod graph;`
  `pub trait KernelBackend: Send + Sync { fn name(&self) -> &str; fn supports_dtype(&self, dtype: DType) -> bool; fn supports_device(&self) -> bool; /* GEMM: C[m,n] = A[m,k] * B[k,n] ; softmax_row; layer_norm; rms_norm; gelu; swiglu; attention; ... */ }` ——具体原语集合按 SPEC REQ-KERNEL-STACK-5（embedding lookup、RMSNorm/LayerNorm、RoPE、GQA/MHA attention 因果/非因果 + 在线 softmax、SwiGLU/GELU MLP、残差、masked mean pool、固定投影、Linear/Bilinear 决策头、softmax/sigmoid）。
  `pub enum DType { F32, BF16, F16 }`；`Tensor2D { rows, cols, data: Vec<f32> }`（CPU f32 规范输出）。
- `cpu.rs`：自研 CPU SIMD 内核（`#[cfg(target_arch="x86_64")]` 用 `std::arch::x86_64::*` 的 AVX2/AVX-512 运行期 `is_x86_feature_detected!` 分派，`#[cfg(target_arch="aarch64")]` NEON `std::arch::aarch64::*`；标量回退仅用于未支持特性——不是业务 fallback，是 ISA 分派，文档说明），GEMM 用分块 + 缓存友好循环 + SIMD累加；`softmax_inplace`、`sigmoid`、`layer_norm`、`rms_norm`、`gelu`、`swiglu`、`masked_mean_pool`、`project_features`（eye 截断/补零）；线程池：`pub struct CpuThreadPool { workers: usize }`（仅显式创建；`par_chunks` 风格 `map_rows`；实现线程数 = `std::thread::available_parallelism` 或配置；小矩阵不并行阈值）。
- `ops.rs`：`matmul(a: &[f32], m, k, b: &[f32], n) -> Vec<f32>`（走 cpu SIMD）、`linear(x, weight[out,in], bias[out])`、`softmax(logits) -> Vec<f64>`（f64 计算稳定 softmax 输出 f64，与 heads 契约）、`bilinear`、`attention(q,k,v, causal, scale)`、`rope`、`embedding` 等。
- `graph.rs`：模型图结构 `ModelConfig { arch: Arch, hidden_size, num_layers, num_heads, num_kv_heads, intermediate_size, vocab_size, layer_norm_eps, rope_theta, activation, ... }`（从 HF `config.json` 解析：gpt2/llama/gemma/bert）；`weight loading` 由 text encoder 负责（W-enc-仍然 未派，Wave 3），此处只提供 `execute_graph(config, weights: &dyn WeightSource, tokens, position_ids, masks) -> Vec<f32>` 结构；`masked_mean_pool(hidden [T,H], mask [T]) -> [H]`；`project_features(hidden [H], feature_dim) -> [feature_dim]`。**Wave 2 只要求 `ops.rs`/`cpu.rs` 与 `pool`/`project`/RoPE/attention/norm/激活原语完整 + graph.rs 的 ModelConfig 解析 + 前向函数骨架完整实现（支持 gpt2/llama/bert 三层块），权重通过 `trait WeightSource { fn get(&self, name: &str) -> Option<&[f32]>; }` 注入**。测试 15–25 个：matmul 与标量对拍/形状、softmax 数值稳定、layernorm/rmsnorm、attention 因果、pooling（mask=0 行为）、project 截断补零、ModelConfig 解析 fixture。

### 3.10 W-enc（可选，若时间允许另行派发）：`src/encoder/{cache.rs, text.rs, vision.rs, registry.rs}` + 修改 `encoder/mod.rs` 声明子模块
Wave 2 暂不派发，Wave 3 处理。

## 4. 回报格式（W2 执行体）
- 写入文件清单（路径 + 行数）
- 对外公共 API 列表（签名）
- REQ 锚
- 测试清单（名称 + 断言来源）
- 未验证项 / 对参考实现或契约的偏离（必须如实）
- 自检：`rustfmt --edition 2021 --check` 结果
