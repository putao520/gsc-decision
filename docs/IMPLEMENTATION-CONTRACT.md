# 实现契约（Implementation Contract）— 第一波

> 本文件是给执行体（E）的**单一实现契约**：所有类型名、字段名、函数签名、模块路径、行为语义、容差与测试断言以本文件为准；行为真源为 `~/code/tools/decision-cascade`（v1.16.4, commit a5642ae）；SPEC 真源为 `SPEC/02-SYSTEM.html`、`SPEC/04-DATA-MODEL.html`、`SPEC/12-ALGORITHMS.html`、`SPEC/14-RUNTIME.html`。**先读本文件，再写代码**；遇到本文件与参考实现冲突时以参考实现为准并回报。

## 0. 全局约束（硬门）

- Rust stable 1.100；edition 2021（或 2024）；workspace 根 `Cargo.toml`。
- **开发期禁止**：`cargo build`、`cargo test`、`cargo clippy`、`cargo check`（除非任务书明确配额 `cargo check -p <crate>` 同波 ≤2 次）；只做静态编写 + 轻量语法自检（如 `rustfmt --check` 单文件或人工核对）。全量验证由主会话在波末单路收口。
- **禁止**：占位（`todo!()`/`unimplemented!()`/空返回冒充实现）、静默 fallback/吞错、关键字/正则判定业务语义、未验证的第三方 API 名（先读参考实现源码确认）、`unwrap()` 在请求路径（用类型化错误）。
- **必须**：每个模块带单元测试（`#[cfg(test)]`）；测试断言来自 SPEC AC 或参考实现行为；类型与错误信息中文/英文与参考实现语义一致（错误码、消息模板、字段名逐字对齐）。
- **JSON 契约**：字段名与参考实现 dataclass/BaseModel 逐字一致；`Option::None` 字段用 `skip_serializing_if = "Option::is_none"` 实现 exclude_none；概率/选项/legend 顺序保序（`IndexMap` 或 `Vec<(String,f64)>`）。
- **依赖白名单（仅这些，锁版本；crates.io 可用）**：`serde = "1"`（derive）、`serde_json = "1"`、`indexmap = "2"`（serde）、`thiserror = "2"`、`sha2 = "0.10"`、`blake2 = "0.10"`、`base64 = "0.22"`、`hex = "0.4"`、`subtle = "2"`、`rand = "0.8"`、`rand_chacha = "0.3"`、`parking_lot = "0.12"`、`lru = "0.12"`、`uuid = "1"`（v4）、`chrono = "0.4"`、`statrs = "0.18"`、`ed25519-dalek = "2"`、`aes-gcm = "0.10"`、`rusqlite = "0.32"`（features=["bundled"]，可选）、`fs2 = "0.4"`、`libc = "0.2"`、`half = "2"`、`flate2 = "1"`、`byteorder = "1"`、`tokio = "1"`（features=["rt","rt-multi-thread","sync","time","macros"]）、`reqwest = "0.12"`（features=["json","blocking","rustls-tls"] 或默认；仅 http backend）、`axum = "0.8"`、`tower = "0.5"`、`tower-http = "0.6"`、`hyper = "1"`、`prometheus = "0.14"`、`tracing = "0.1"`、`tracing-subscriber = "0.3"`、`clap = "4"`（derive）、`image = "0.25"`（features=["png","jpeg","webp"]）、`criterion = "0.5"`（dev）。**禁止**引入任何 ML 框架（candle/ort/onnx/torch/wgpu）。GPU 后端 crate 第一波只建桩（feature 关闭，不编译第三方内核依赖），第二波启用。
- **文件写域互斥**：每个执行体只写任务书列出的文件/目录；不得改其他执行体的文件；不得改 SPEC/PRD（发现缺口回报主会话）。

## 1. Workspace 布局（第一波创建）

```
Cargo.toml                         # workspace members + [workspace.package] + [workspace.dependencies]
crates/gsc-decision-core/          # 主库（默认 features = ["hash","cpu-simd","store"]）
  Cargo.toml
  src/lib.rs                       # 公共导出
  src/schema.rs                    # 类型化决策与校验
  src/question.rs                  # QuestionSpec/prompt/signature
  src/error.rs                     # GscDecisionError + 错误码枚举
  src/config.rs                    # DecisionConfig（后续波次）
  src/encoder/mod.rs               # StateEncoder/VisionEncoder trait + HashStateEncoder
  src/heads/mod.rs                 # 头实现（后续波次）
  src/pack/mod.rs                  # pack 解析/签名/索引（后续波次）
  src/risk.rs                      # 风险特征/IRLS/gate（后续波次）
  src/conformal.rs                 # 保形证书（后续波次）
  src/backend/mod.rs               # 后端与级联策略（后续波次）
  src/store/mod.rs                 # 反馈/审计/统计（后续波次）
  src/media/mod.rs                 # 媒体（后续波次）
  src/service.rs                   # DecisionService/DecisionEngine（后续波次）
crates/gsc-decision-server/        # axum HTTP 面（后续波次）
crates/gsc-decision-mcp/           # MCP（后续波次）
crates/gsc-decision-cli/           # bin gsc-decision（后续波次）
crates/gsc-decision-client/        # Rust client（后续波次）
crates/gsc-decision-encoder-cuda/  # 桩：feature 关闭，空 lib（后续波次）
crates/gsc-decision-encoder-hip/   # 桩
crates/gsc-decision-encoder-intel/ # 桩
crates/gsc-decision-encoder-mlx/   # 桩
```
第一波只要求 `gsc-decision-core` 内的 `schema.rs`、`question.rs`、`error.rs`、`encoder/mod.rs`（Hash）、`risk.rs`（特征+IRLS+gate）、`conformal.rs`、`store/feedback.rs`（JSONL）、`benefit.rs`（策略函数）可编译（主会话验证），其余文件可先建模块骨架（`pub mod` + 类型定义）但不得含占位实现（后续波次补齐）。

## 2. 模块契约

### 2.1 `schema.rs`（REQ-SCHEMA-TYPES-1 / REQ-SCHEMA-VERSION-2）

```rust
pub const SCHEMA_VERSION: &str = "1";
pub const PROBABILITY_SUM_TOLERANCE: f64 = 1e-6;

pub enum DecisionResult {
    Noul(NoulResult),
    Choice(ChoiceResult),
    Score(ScoreResult),
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoulResult { pub r#type: String /* "noul" */, pub noul: f64, pub confidence: f64 }
pub struct ChoiceResult { pub r#type: String, pub choice: String, pub probabilities: IndexMap<String, f64>, pub confidence: f64 }
pub struct ScoreResult { pub r#type: String, pub score: f64, pub probabilities: IndexMap<String, f64>, pub confidence: f64, pub legend: Vec<String> }
```
- `NoulResult::new(noul)`：`validate_noul`（0≤p≤1，NaN 拒绝）；`confidence = (2.0*noul - 1.0).abs()`。
- `ChoiceResult::new(choice, probabilities, options)`：`validate_distribution`（键集==options 集合、非负、和 1±1e-6）；`confidence=max`；`choice` 必须在键集。
- `ScoreResult::new(levels, probabilities)`：`score = Σ i * p_i`；`confidence=max`；`legend=levels`。
- `normalize_probabilities(weights: &IndexMap<String,f64>) -> Result<IndexMap<String,f64>, SchemaError>`：空/负/和≤0 报错；否则按和归一化（保持插入顺序）。
- `validate_distribution(probabilities, options) -> Result<(), SchemaError>`：键集相等（集合比较）、非负、`|sum-1|<=1e-6`。
- `is_compatible(version: &str) -> bool`：major==1（缺省视为 1）；解析规则：取第一个 '.' 前为 major；非数字报错。
- JSON 形状（`serde` 手工实现或 `#[serde(tag="type", rename_all="lowercase")]` 保持字段顺序：noul `{type,noul,confidence}`；choice `{type,choice,probabilities,confidence}`；score `{type,score,probabilities,confidence,legend}`）。`probabilities` 用 `IndexMap` + `serde_json` 保留顺序（serde_json 默认 Map 为 BTreeMap 会排序——**必须**启用 `serde_json` 的 `preserve_order` feature 或用自定义序列化 `Vec<(String,f64)>`；契约选择：`serde_json = { version="1", features=["preserve_order"] }`）。
- `SystemOne` 答案解析（`parse_systemone_answer`）与 `decision_to_record/record_to_decision` 的校验规则按 REQ-STORE-FEEDBACK-1-AC03（后续波次）。

### 2.2 `question.rs`（REQ-ENC-TEXT-2 / REQ-PACK-LAYOUT-1）

```rust
pub enum QuestionSpec {
    Noul { instructions: String, criteria: Option<[String; 2]> },
    Choice { instructions: String, options: Vec<String>, criteria: Option<IndexMap<String, String>> },
    Score  { instructions: String, levels: Vec<String>, criteria: Option<Vec<String>> },
}
```
- `spec_to_dict(&QuestionSpec) -> serde_json::Value`：与参考实现 `spec_to_dict` 逐字一致：noul `{type:"noul",instructions,criteria: list|null}`；choice `{type:"choice",instructions,options:list,criteria:dict|null}`；score `{type:"score",instructions,levels:list,criteria:list|null}`（criteria 为空时显式 `null`）。
- `questions_signature(&IndexMap<String, QuestionSpec>) -> String`：**必须复刻 Python `json.dumps(payload, sort_keys=True, ensure_ascii=False)` 的默认分隔符 `", "` 与 `": "`**（不是紧凑分隔符！）→ sha256 hex 前 16 字符。实现方式：自写序列化器按 sort_keys 递归输出（对象键排序、数组保持顺序、字符串按 JSON 转义、null/true/false、数字按 JSON 规则）；或 `serde_json` 序列化后解析为 Value 再按 Python 规则重排（注意 Python 默认 `ensure_ascii=False` 保留 Unicode，`serde_json` 同样保留 UTF-8）。**必须与 Python 输出逐字节一致**（测试用参考实现生成 fixture 对比）。
- `template_signature`：choice 去掉 `options` 与 `criteria`，其余同；score 保留 `levels`。
- `build_prompt(state, spec)`：逐字复刻 `src/sampler/questions.py::build_prompt`：
  - 首行 `State: {state}`；第二行 `Question: {instructions}`；
  - Noul 且有 criteria：`True means: {c0}. False means: {c1}.`；
  - Choice 且有 criteria：`Options: ` + `"; ".join(f"{opt}: {criteria.get(opt, "")}".rstrip(": "))`；无 criteria：`Options: ` + `", ".join(options)`；
  - Score 且有 criteria：`Scale: ` + `"; ".join(f"{lvl}: {desc}")`；无：`Scale: ` + `", ".join(levels)`；
  - 行间 `\n`。
- `build_option_prompt(spec: &ChoiceSpec, option: &str)`：`Question: {instructions}\nOption: {option}` + 可选 `\nMeans: {criteria[option]}`；option 不在 options 报错。
- `spec_from_dict`（pack 加载）与 `validate_question_spec`（限额校验见 REQ-API-HTTP-1：instructions ≤4096、options/levels 2..255 唯一、文本 ≤1024、criteria 约束）。

### 2.3 `error.rs`（REQ-API-ERR-2）

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorCode { UntrainedHeads, ModalityNotSupported, PolicyUnsupported, PolicyLimitExceeded, Unauthorized, DecisionLogDisabled, DecisionNotFound, DecisionExpired, IdempotencyConflict, QuestionRequired, DecisionLogInvalid, MediaInvalid, RequestInvalid, RequestTooLarge, FeedbackLimitExceeded, FeedbackUnsupported, FeedbackStoreBusy, JobNotFound, JobQueueFull, BackendUnavailable, InvalidQuestion, HostNotAllowed, OriginNotAllowed, InvalidContentLength, EngineNotReady, EngineShutdown, Internal, /* ... */ }
pub struct GscDecisionError { pub code: ErrorCode, pub status: u16, pub message: String, pub extra: Option<serde_json::Map<String, Value>>, pub detail: Option<Vec<Value>> }
```
- `code_str()`：UPPER_SNAKE（`UNTRAINED_HEADS`、`MODALITY_NOT_SUPPORTED`、`POLICY_UNSUPPORTED`、`POLICY_LIMIT_EXCEEDED`、`UNAUTHORIZED`、`DECISION_LOG_DISABLED`、`DECISION_NOT_FOUND`、`DECISION_EXPIRED`、`IDEMPOTENCY_CONFLICT`、`QUESTION_REQUIRED`、`DECISION_LOG_INVALID`、`MEDIA_INVALID`、`REQUEST_INVALID`、`REQUEST_TOO_LARGE`、`FEEDBACK_LIMIT_EXCEEDED`、`FEEDBACK_UNSUPPORTED`、`FEEDBACK_STORE_BUSY`、`JOB_NOT_FOUND`、`JOB_QUEUE_FULL`、`BACKEND_UNAVAILABLE`、`INVALID_QUESTION`、`HOST_NOT_ALLOWED`、`ORIGIN_NOT_ALLOWED`、`INVALID_CONTENT_LENGTH`、`ENGINE_NOT_READY`、`ENGINE_SHUTDOWN`、`INTERNAL`）。
- `status_for(code)` 按 SPEC 错误表：409/422/401/404/410/413/429/502/503/403/400/500。
- `to_envelope()`：`{"error":{"code","message", ...extra, "detail"?}}`（detail 仅 422 校验错误）。`MODALITY_NOT_SUPPORTED` extra `{supported:[...], requested:[...]}`（排序）；`UNTRAINED_HEADS` extra `{signature, checkpoint_dir}`；`BACKEND_UNAVAILABLE` extra `{backend, status_code}`；`UNAUTHORIZED` 需附 `WWW-Authenticate: Bearer`（HTTP 层）。
- 消息不含 state/images/反馈体；内部错误只含类名。

### 2.4 `encoder/mod.rs`（REQ-ENC-HASH-1）

```rust
pub trait StateEncoder: Send + Sync {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>;
    fn feature_dim(&self) -> usize;
    fn name(&self) -> &str;
}
pub struct HashStateEncoder { dim: usize }
impl HashStateEncoder {
    pub fn new(dim: usize) -> Self;            // 默认 64；dim>0
    pub fn encode_one(&self, text: &str) -> Vec<f32>;
}
```
- 算法（ALGO-HASH-ENCODE，逐字节复刻参考实现 `src/encoder/hash.py`——先读该文件确认大小写/空白 split/hex 细节）：
  1. `text.to_lowercase()`（Unicode lowercase，与 Python `str.lower` 一致；注意 Rust `to_lowercase` 对某些字符与 Python 一致，测试覆盖常见 Unicode）。
  2. `split_whitespace()`（Python `str.split()` 等价：任意空白分隔并丢弃空串）。
  3. 每个 token：`blake2b(token.as_bytes(), digest_size=8)` → 16 hex 小写 → `u64::from_str_radix(hex,16)` → `idx = (value % dim as u64) as usize` → `vec[idx] += 1.0`。
  4. 行 L2 范数 >0 则除以范数；范数 0（空文本/空白文本）保持零向量。
  5. 输出 f32 行；`encode(&[])` 返回空 `Vec`（对应 `[0,dim]`）。
- 先读 `~/code/tools/decision-cascade/src/encoder/hash.py`（或 `factory.py` 里 Hash 实现）确认精确细节（例如是否用 `hashlib.blake2b(digest_size=8).hexdigest()`、是否对每个 token 单独哈希、L2 归一化阈值）。

### 2.5 `risk.rs`（REQ-RISK-FEATURES-1 / REQ-RISK-MODEL-2 / REQ-RISK-GATE-3）

```rust
pub const FEATURE_NAMES: [&str; 6] = ["confidence","entropy","margin","log_odds_gap","n_classes","noul_logit"];
pub const LEGACY_FEATURE_NAMES: [&str; 3] = ["confidence","entropy","margin"];
pub fn decision_distribution(d: &DecisionResult) -> Vec<f64>;
pub fn decision_features(d: &DecisionResult) -> [f64; 6];   // f64，与 numpy 对齐
pub fn fit_logistic(features: &[[f64;6]], labels: &[f64], c: f64, max_iter: usize, tol: f64) -> (Vec<f64>, f64);
pub fn gate_verdict(gate: Option<&serde_json::Value>, delta: f64) -> (bool, Vec<String>);
```
- `decision_distribution`：noul → `[p, 1-p]`；choice/score → probabilities 值（若 sum≤0 或空则退化 `[confidence]`；参考实现 `decision_distribution` 先读源码确认归一化/退化逻辑）；否则 `[confidence]`。
- 特征：`order = dist 降序`；`confidence=order[0]`；`entropy = -Σ p*ln(clip(p,1e-12,1)) / ln(n)`（n=1→0.0）；`margin=order[0]-order[1]`（n=1→1.0）；`log_odds_gap=ln(clip(p1,1e-12))-ln(clip(p2,1e-12))`（n=1→0.0）；`n_classes=n`；`noul_logit=ln(p/(1-p))`（p=clip(noul,1e-12,1-1e-12)，仅 noul 否则 0.0）。**逐项复刻 `src/risk.py::decision_features`**（先读源码）。
- `fit_logistic`（IRLS）：C=0.2 默认；最小化 `0.5||w||² + C·Σ logloss`（bias 不正则）；n<2 或单类 → weights 全 0、bias = `ln(p/(1-p))`，p=clip(mean,1e-6,1-1e-6)；牛顿步：`r=p-y`，`s=clip(p(1-p),1e-12,∞)`，grad=[`w + C Xᵀr`, `C Σr`]，H=[[`I + C Xᵀdiag(s)X + 1e-8I`, `C Xᵀs`], [`C sᵀX`, `C Σs + 1e-8`]]；线性求解（高斯消元或 nalgebra 不在白名单 → 自写小矩阵 LU 求解，维度 7）；`max|grad|<tol` 或 max_iter 停止；求解失败停止。与 numpy 结果容差 1e-5。
- `ErrorRiskModel { weights: Vec<f64>, bias: f64, feature_names: Vec<String>, gate: Option<Value> }`；`predict_error` 稳定 sigmoid（z≥0: 1/(1+e^-z)）；`should_escalate(p, budget)=p>budget`；`from_dict` 缺 feature_names 按 weights 长度选 LEGACY(3) 或 FEATURE_NAMES(6)。
- `gate_verdict(gate, delta)`：None/空→`(true, [])`；有 `excess` 字典→`worse = [k where float(v) > delta]`，返回 `(worse.is_empty(), worse)`；否则 `accepted = gate.accepted 默认 true`，`worse = gate.worse 默认 []`，返回 `(accepted, worse)`。`gate_rejected = !gate_verdict(gate, 0.0).0`。**先读 `src/risk.py::gate_verdict` 逐字对齐**。

### 2.6 `conformal.rs`（REQ-CONF-CERT-1）

```rust
pub const DEFAULT_ALPHA: f64 = 0.05; pub const DEFAULT_DELTA: f64 = 0.1; pub const DEFAULT_MIN_COVERAGE: f64 = 0.3;
pub const SCHEMA_VERSION: &str = "1";
pub const METHOD: &str = "split_conformal_fixed_sequence_clopper_pearson";
pub const LEGACY_METHOD: &str = "split_conformal_clopper_pearson";
pub const SELECTION_GRID_POINTS: usize = 101;
pub fn min_certifiable_n(alpha: f64, delta: f64) -> Result<usize, ConformalError>;
pub fn clopper_pearson_upper(errors: usize, total: usize, delta: f64) -> Result<f64, ConformalError>;
pub fn selective_certificate(scores: &[f64], correct: &[u8], groups: Option<&[String]>, alpha: f64, delta: f64, min_coverage: f64, grid_points: usize) -> Result<Value, ConformalError>;
pub fn validate_certificate(cert: &Value) -> Result<(), ConformalError>;
```
- 常量与公式逐字复刻 `src/conformal.py`（先读源码）：
  - `min_certifiable_n = max(1, ceil(ln(delta)/ln(1-alpha)))`；alpha/delta∈(0,1)。
  - `clopper_pearson_upper`: errors/total 范围检查；`total==0 || errors==total → 1.0`；`errors==0 → 1 - delta^(1/total)`；否则 `Beta(errors+1, total-errors).inverse_cdf(1-delta)`（`statrs::distribution::Beta`）。
  - `selective_certificate`: 校验 scores∈[0,1]、correct∈{0,1}、groups 长度、参数范围、grid_points≥2；稳定 argsort scores（相等按原顺序）；分组 one-hot 累积 accepted/errors；`per_delta = delta / groups_count`（无 groups 时 1 组）；`min_group_n = min_certifiable_n(alpha/2, per_delta)`；遍历 `linspace(0,1,grid_points)`：`accepted = searchsorted(sorted_scores, threshold, 'right')`（即 `sorted_scores.partition_point(|s| *s <= threshold)`）；accepted==0 或 accepted/n < min_coverage 跳过；任一组 accepted < min_group_n 跳过（不终止）；任一 `upper_bound > alpha` → break；否则记录 best（best = 当前 threshold 及其统计）；无 best → `threshold=-1.0, accepted=0, coverage=0.0, empirical_risk=None, upper_bound=1.0`，groups 各 `{accepted:0, empirical_risk:null, upper_bound:1.0}`；返回完整证书 JSON（含 `gate: null`、`groups` 为 object 或 null、`schema_version:"1"`、`method`）。
  - `validate_certificate`: 对象、schema_version=='1'、method==LEGACY 报错（要求重拟）、method!=METHOD 报错、alpha/delta∈(0,1)、threshold∈[-1,1]、coverage∈[0,1]、gate None 或对象、groups None 或对象。

### 2.7 `benefit.rs`（REQ-BENEFIT-POLICY-1 / -2 / -3）

```rust
pub const DEFAULT_ESCALATION_COST: f64 = 0.05; pub const DEFAULT_ERROR_COST: f64 = 1.0; pub const DEFAULT_FEEDBACK_SHRINKAGE: f64 = 50.0; pub const DEFAULT_LEDGER_SIZE: usize = 4096; pub const EXPLORE_WEIGHT_CAP: f64 = 20.0;
pub fn threshold_for(q: f64, c: f64, d: f64) -> f64;      // q - C/(1+D)
pub fn expected_gain(q: f64, confidence: f64, c: f64, d: f64) -> f64; // (q-c) - C/(1+D)
pub fn shrink_accuracy(prior: f64, w: f64, sum_w: f64, sum_wy: f64) -> f64; // (prior*W + sum_wy)/(W+sum_w)
pub fn explore_weight(propensity: f64) -> f64;             // min(1/ε, 20)
pub fn decision_fingerprint(d: &DecisionResult) -> (String, String, f64); // (type, choice|round(value,6), round(confidence,6))
```
- 逐字复刻 `src/backends/benefit.py` 的常量与函数（先读源码）；`load_remote_accuracy`、`BenefitAwareCascadeBackend` 状态机在后续波次实现，但上述纯函数本波次必须带单测。

### 2.8 `store/feedback.rs`（REQ-STORE-FEEDBACK-1 JSONL 部分）

- 记录校验：`v=1`、`kind∈{risk,benefit}`；`decision_to_record` / `record_to_decision` / `predicted_probability` / `group_records` / `check_record` 逐字复刻 `src/feedback_store.py`（先读源码）。
- JSONL 读写：`sort_keys=True, ensure_ascii=False`（Python 默认分隔符 `", "`/`": "` 与紧凑？参考实现 `json.dumps(record, sort_keys=True, ensure_ascii=False)` 默认含空格——**逐字复刻**，包括 `json.dumps` 默认分隔符与键排序）；追加 `fsync`；超限（10000）tmp+fsync+rename 原子重写；load 跳过非法/异版本/异 kind 行并计数告警；`records_written` 计数。路径父目录可创建检查。
- SQLite 后端后续波次（先写 trait `FeedbackStore` 抽象 + JSONL 实现）。

## 3. 参考实现先读清单（编码前必读）

- `src/schemas.py`（全文）
- `src/sampler/questions.py`（全文）
- `src/encoder/hash.py` 或 `src/encoder/factory.py` 中 Hash 实现（全文）
- `src/risk.py`（features/fit_logistic/gate_verdict/ErrorRiskModel）
- `src/conformal.py`（全文）
- `src/backends/benefit.py`（常量与纯函数）
- `src/feedback_store.py`（record 转换与 JSONL 类）
- `src/errors.py`、`api/server/main.py` 的错误映射（错误码与状态）

## 4. 交付与回报格式（E 回报主会话）

- 写入文件清单（路径 + 行数）
- 每个模块对应的 REQ/AC 锚
- 未验证项/假设（例如未跑 cargo check 的 API 名、参考实现未读到的细节）
- 测试清单（`#[cfg(test)]` 测试名与断言来源）
- 禁止自报「已通过 cargo test」——主会话波末统一验证。
