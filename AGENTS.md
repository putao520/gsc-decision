# gsc-decision — Rust 高性能 decision-cascade 实现

> **一句话定义**：把 `decision-cascade`（Python 本地类型化决策引擎，Noul/Choice/Score + 校准 + 便宜→昂贵级联 + SystemOne 协议）用 Rust 重写为**可内嵌库、无 GIL、高吞吐低延迟**的兼容实现，对外保持 1.x 语义契约（`schema_version = "1"`、pack 格式、`DECISION_*` 环境变量语义、错误码）。

- 行为真源（参考实现，只读）：`~/code/tools/decision-cascade`（v1.16.4，commit `a5642ae`，Apache-2.0）
- 目标真源：`PRD/`（HTML 2.0 载体）
- 契约真源：`SPEC/`（HTML 2.0 载体；`SPEC/02-SYSTEM.html` 为模块/接口/架构决策与 REQ 契约主载体，`SPEC/10-REQUIREMENTS.html` 为需求索引，`SPEC/04-DATA-MODEL.html` 为实体/域模型，`SPEC/11-TESTING.html` 为 TEST 载体，`SPEC/12-ALGORITHMS.html` 为算法，`SPEC/14-RUNTIME.html` 为生命周期/并发/时序设计）
- 测绘报告：`docs/SURVEY.md`（Python 模块 → Rust 模块映射、算法、契约、性能特征）
- 计划工作清单：`openspec/changes/rust-high-perf-decision-engine/`（proposal/design/tasks）

## 派生链（PRD → SPEC → Code，单向）

| 层 | 载体 | 规则 |
|---|---|---|
| **PRD**（目标真源） | `PRD/*.html` | 用户要什么/给谁/场景/指标/验收；PRD-REQ 是能力条目 |
| **SPEC**（契约真源） | `SPEC/*.html` | REQ 的 `data-groundedin` 必须指向存活 PRD-REQ；AC 逐条可测 |
| **Code** | `crates/` | 无独立立法权；实现以 SPEC 为准 |

- 新能力先写 PRD-REQ，再派生 SPEC REQ（`data-groundedin`），再编码；禁「先改代码后补 SPEC」。
- 派生链审计要求：漏派生=0 / 孤儿=0 / 断链=0（`scripts/check_derivation.py`）。
- 行为兼容的最终裁决以对拍 Python 参考实现（同一输入、同一 pack）为准；数值容差见 SPEC/11-TESTING.html。

## 交付形态（硬边界）

1. **可内嵌库为唯一形态**：`gsc-decision-core` 等库 crate 被调用方进程内链接；不提供 HTTP 服务、MCP 服务器、CLI 或独立二进制；不引入 helper 进程（ffmpeg/ffprobe 作为视频抽帧的外部工具子进程是参考实现既有契约，允许）。
2. **自研算子 + 低层原生栈，无 Python/框架依赖**：运行时不需要 torch/transformers/numpy/scipy/ONNX Runtime/Candle；算子（GEMM、attention、norm、RoPE、激活、softmax、pooling、heads）以 Rust 自研并针对本项目 decision-cascade 编码器图深度定制融合（非通用推理引擎），经 `KernelBackend` + `StateEncoder`/`VisionEncoder` trait 动态抽象，运行期 `DECISION_ENCODER_BACKEND=auto|hash|cpu|cuda|hip|intel|mlx` 选择（客户端矩阵：macOS/Linux/Windows × NVIDIA/AMD/Intel/无 GPU；不引入 wgpu；DECISION_DEVICE=auto 性能优先探测选择最快设备）：CUDA 用 `cudarc` 0.19（Driver/NVRTC/cuBLASLt，dynamic-loading）+ `cutile` 0.5.x（NVIDIA cuTile Rust tile 内核/Tensor Core，SM80+/CUDA 13.3+；可选 `cuda-oxide` 0.5 SIMT）；AMD ROCm 用 `hiprc` 0.3（HIP Driver/hiprtc/hipBLASLt，dynamic-loading，rocm-* ABI 特性 6.4–10.2）+ 自研 HIP 内核（可选 `cubecl-hip` 0.12）；Intel GPU 用 `oxicuda-levelzero` 0.5（可选，Level Zero）；Apple Silicon 用 `mlx-rs` 0.34（Metal/统一内存）；CPU 用自研 SIMD 内核（AVX2/AVX-512/NEON/SVE 运行期分派）；Hash 纯 Rust。模型权重直接读取 HF 目录 `config.json` + `tokenizer.json` + `*.safetensors`；`heads.pt` 用 `pytorch-reader`（ZIP+pickle 张量）或转换的 safetensors。后端/设备/内核选择失败为启动错误，不静默回退。允许采用 2026-12 最新低层 crate（cudarc/cutile/hiprc/oxicuda-levelzero/mlx-rs 等），锁精确版本并经 trait 隔离。
3. **纯库交付**：库 crate 提供同步/异步 API、显式 Config、同进程多实例、最小默认 feature 集（`hash`+`cpu-simd`+`store`），不要求构建二进制、不依赖任何外部 ML 框架。
4. **兼容面**：决策结果形状、错误码、`DECISION_*` 环境变量、pack 目录格式、`schema_version="1"`、SystemOne 出站协议，按 SPEC 逐项对齐参考实现。
5. **高性能**：批合并（coalescing）在编码 worker 内部完成；特征/头缓存无 GIL 竞争；热路径零额外分配；编码器批处理按 `DECISION_ENCODE_BATCH`；目标数值见 PRD/04-METRIC 与 SPEC/12-ALGORITHMS。

## 项目核心事实（来自参考实现测绘，写代码前必读）

1. **无生成**：全链路 `state → prompt → encoder → features[batch,dim] → heads → typed decisions`，没有 token 循环。
2. **prompt 拼接**：`build_prompt` 固定为 `State: {state}\nQuestion: {instructions}` 加类型行：
   - noul：`True means: {a}. False means: {b}.`（有 criteria 时）
   - choice：`Options: {opt1, opt2, ...}` 或 `opt: desc; ...`（有 criteria 时）
   - score：`Scale: {lvl1, lvl2, ...}` 或 `lvl: desc; ...`（有 criteria 时）
3. **questions_signature**：`sha256(json.dumps({name: spec_to_dict(spec)}, sort_keys=True, ensure_ascii=False))[:16]`；注意 `json.dumps` 默认分隔符是 `", "` 与 `": "`（带空格），不是 compact；`template_signature` 对 choice 去掉 `options`/`criteria` 用于 option_scoring 查找。
4. **编码器输出**：masked mean pooling（按 attention_mask，`clamp(min=1)`），再固定投影到 `feature_dim`：超出取前 `feature_dim` 列，不足右补零（等价 `torch.eye(feature_dim, hidden)` 左乘）；推理恒返回 CPU float32。
5. **头**：`NoulHead`（Linear(dim,1) → sigmoid(logit/T)）；`ChoiceHead`（Linear(dim,k) → softmax(logits/T)，choice 取最大概率，Python `max` 首个最大值）；`ScoreHead`（Linear(dim,k) → softmax(logits/T)，score=Σ i·p_i）；`OptionScoringChoiceHead`（`<state_proj(f), option_proj(e_i)> / sqrt(dim)`，temperature 同样作用于 logits）。temperature 默认 1.0，逐头存储。
6. **HashStateEncoder**：小写按空白分词，每 token `blake2b(digest_size=8)` 取 `int(hex,16) % dim` 累加 1.0，L2 归一化；dim 默认 64。这是离线/冒烟基线（未训练头随机初始化）。
7. **特征缓存**：LRU 以 prompt 字符串为 key（默认 256）；`heads` 缓存 LRU 以 `f"{dim}:{signature}"` 为 key（默认 64）。有 media 时 `decide` 不使用特征缓存。
8. **级联优先级**：benefit > conformal > risk budget > confidence threshold。升级原因写入 `usage.reason`（`benefit` / `conformal` / `conformal_gate` / `risk` / `risk_gate` / `modality` / `untrained`）。
9. **risk 模型**：逻辑回归 `P(error)`，特征顺序固定 `["confidence","entropy","margin","log_odds_gap","n_classes","noul_logit"]`；legacy 3 特征按名取；L2 `C=0.2`，牛顿/IRLS；hard gate 可被 `DECISION_RISK_GATE_DELTA` 重算；few-shot 在每问题 `DECISION_RISK_FEW_SHOT_N`（默认 10，<2 关闭）新样本后重训，参考行来自其它问题累计样本。
10. **benefit 模型**：阈值 `p < q - C/(1+D)`；`q_new = (q_prior*W + Σ w_i y_i) / (W + Σ w_i)`，`w_i = min(1/epsilon, 20)`（IPS）；升级决策 fingerprint `(type, value, confidence)` 记入 ledger 与反馈匹配。
11. **conformal**：split conformal + 固定网格（101 点）fixed-sequence 检验 + Clopper–Pearson 上界（`Beta(errors+1, total-errors)` 分位数 `1-delta`），跨问题 Bonferroni 分摊 delta；`min_certifiable_n = ceil(ln(delta)/ln(1-alpha))`；证书 `schema_version="1"`，method `split_conformal_fixed_sequence_clopper_pearson`，legacy method 拒绝；conformal 不接受反馈。
12. **错误码**（`GscDecisionError{code,message,extra,detail}`，不暴露 HTTP 状态码）：`UNTRAINED_HEADS`、`MODALITY_NOT_SUPPORTED`、`POLICY_UNSUPPORTED`、`POLICY_LIMIT_EXCEEDED`、`DECISION_LOG_DISABLED`、`DECISION_NOT_FOUND`、`DECISION_EXPIRED`、`IDEMPOTENCY_CONFLICT`、`QUESTION_REQUIRED`、`DECISION_LOG_INVALID`、`MEDIA_INVALID`、`REQUEST_INVALID`、`FEEDBACK_LIMIT_EXCEEDED`、`FEEDBACK_UNSUPPORTED`、`FEEDBACK_STORE_BUSY`、`BACKEND_UNAVAILABLE`、`INVALID_QUESTION`、库生命周期 `ENGINE_NOT_READY`/`ENGINE_SHUTDOWN`/`INTERNAL`。
13. **请求限额默认**：state 32768 字符、instructions 4096、questions 256、options/levels 255、option/level/criterion 1024 字符、media items 8、body 2 MiB（可关）、heads cache 64、abstain 0.6、policy 上限 risk 1.0 / cost_units 1.0 / cost_usd 1.0 / latency 5000ms。
14. **隐私**：`state`、images、feedback 体不进日志/错误消息；审计日志写 `state` 需显式 `DECISION_DECISION_LOG_STATE=1`，有 key file 时只写 AES-256-GCM 密文（AAD 绑定 `decision_id`，nonce 每记录新鲜）；内部错误只返回异常类名。
15. **多 worker 共享索引**：`DECISION_HEADS_INDEX_DIR` 只缓存「签名→checkpoint 路径」选择结果（mtime_ns/size/sha256 校验），不缓存张量。
16. **pack 签名**：manifest 的 `signature = {alg:"Ed25519", key_id: sha256(pubkey)[:16], value: base64}`，签名字节是去掉 `signature` 字段后的 canonical JSON（`sort_keys=True, separators=(",",":")`, UTF-8）；`PINNED_PUBKEYS` 内建 key_id `b862ead024018e5e`。

## 模块地图（M01–M12）

| ID | 模块 | 职责 | 参考实现对应 |
|---|---|---|---|
| M01 | `schema` | Noul/Choice/Score 类型、校验、`schema_version` | `src/schemas.py`, `src/versioning.py` |
| M02 | `question` | QuestionSpec、prompt 拼接、signature/template_signature、question router | `src/sampler/questions.py`, `src/question_router.py` |
| M03 | `encoder` + `kernels` | 自研算子内核（GEMM/attention/norm/RoPE/激活/softmax/pool/heads）+ KernelBackend（CpuSimd/Cuda cudarc+cuTile/Hip hiprc/Intel/Mlx）+ Hash/Transformer/Vision 编码器、pooling、缓存 | `src/encoder/*`, `src/device.py` |
| M04 | `heads` | 4 种头 + 温度 + option embeddings + checkpoint 读写 | `src/decision_head/heads.py` |
| M05 | `pack` | pack 目录格式、manifest 校验、Ed25519、HF 拉取、共享索引 | `src/packs_hub.py`, `src/pack_signing.py`, `src/heads_index.py` |
| M06 | `service` | 本地决策引擎：缓存、pack 查找、warmup、readiness、explain、catalog | `api/server/service.py` |
| M07 | `risk` | 风险特征、逻辑回归、IRLS、hard gate | `src/risk.py` |
| M08 | `conformal` | 证书选择、Clopper–Pearson、校验/读写 | `src/conformal.py` |
| M09 | `backend` | local / http(SystemOne) / cascade / risk / benefit / conformal | `src/backends/*` |
| M10 | `store` | 反馈日志（JSONL/SQLite）、决策审计日志（AES-GCM）、统计/漂移 | `src/feedback_store.py`, `api/server/decision_log.py`, `api/server/stats.py` |
| M11 | `media` | 媒体路径安全、图像解码、ffmpeg 抽帧、融合 | `src/encoder/vision.py`, `src/media/video.py` |
| M12 | `train` | 头训练、温度校准、风险/conformal 拟合、评估指标（库函数） | `training/*`, `src/calibration.py` |

## 关键不变量（INV，实现与测试必须钉死）

```
INV-01: 无生成循环；单次决策 = 1 次编码（每 prompt）+ 每头 1 次线性/双线性前向
INV-02: 概率分布满足非负、和为 1±1e-6；noul/confidence ∈ [0,1]
INV-03: schema_version 恒为 "1"；响应字段只增不改
INV-04: state 原样进入 prompt，不解析、不排序、不裁剪空白（仅按 max_length 截断 token）
INV-05: option/level 顺序进入 prompt 与 signature；linear 头位置绑定不可重排
INV-06: 未训练头 + DECISION_UNTRAINED=refuse/auto(显式 checkpoint dir) → UNTRAINED_HEADS
INV-07: 外部后端 4xx 不重试；超时预算覆盖全部重试；错误消息不含 state
INV-08: hard gate 被拒绝时 risk/conformal 必须退回 confidence threshold 且 usage.reason 反映
INV-09: conformal 证书 legacy method 拒绝；zero coverage 证书 threshold=-1.0 全升级
INV-10: 反馈/审计日志不含 state（审计需显式 opt-in + 加密）；删除 decision_id 后不可再读
INV-11: 媒体路径必须落在 DECISION_MEDIA_ROOT 内、拒绝 symlink/非普通文件/超限
INV-12: 特征缓存命中必须与未命中逐位/容差一致；缓存不改变结果
INV-13: 并发请求不共享可变请求态（benefit propensities 等按请求隔离）
INV-14: 配置错误在启动失败（fail-closed），不在首请求静默降级
```

## 工程纪律

- **语言/工具链**：Rust stable（当前 1.100），workspace；`cargo build/test/clippy/fmt` 统一 `--jobs 1`。
- **依赖选型（成熟 crate，禁手搓协议/格式；计算内核自研）**：`serde`/`serde_json`、`indexmap`、`cudarc =0.19.x`（dynamic-loading/cublaslt/nvrtc/driver）、`cutile 0.5.x`（cuTile Rust，可选 feature）、`hiprc 0.3.x`（hip/hiprtc/hipblaslt/dynamic-loading，rocm-* ABI 特性）、`oxicuda-levelzero 0.5.x`（Intel）、`mlx-rs 0.34`（Apple Silicon）、`safetensors`、`tokenizers`、`pytorch-reader`（读取 heads.pt）、`statrs`（Beta 分位数）、`ed25519-dalek`、`aes-gcm`、`sha2`、`blake2`、`base64`、`uuid`、`parking_lot`、`lru`、`rusqlite`（可选 feature `sqlite`）、`reqwest`（可选非默认 feature `http-client`：外部 SystemOne 出站客户端，默认关闭以保持默认依赖树不含 `axum`/`hyper`/`tokio`）、`ureq`（可选非默认 feature `hf-download`：同步下载 HF 模型，本地路径与本地 HF 缓存默认始终可用）、`tokenizers`（HF `tokenizer.json` 解析）、`image`（可选 feature `vision`）、`flate2`。禁止引入 Candle/ONNX Runtime/torch 等框架层与 wgpu 等通用图形层；不引入 HTTP 服务器/CLI/异步运行时依赖；算子只针对本项目 decision-cascade 编码器图深度定制融合（非通用推理引擎）。
- **JSON 契约**：serde 显式字段名（camel/snake 与参考实现一致），`deny_unknown_fields` 仅用于参考实现同样严格的输入（如 `media_kwargs`、`policy`）；概率字典保序（indexmap）。
- **数值**：所有推理默认 f32；`f64` 用于风险模型/统计（与 numpy float64 对齐）；温度缩放与 softmax 与 PyTorch 在 1e-5 内对齐。
- **禁止**：关键字/正则判定业务语义（格式解析用成熟库）；静默 fallback/吞错；占位实现；`unwrap` 于请求路径（用类型化错误）。
- **测试**：单元 + 契约 + 对拍（Python 参考实现生成 golden JSON：同一 pack/同一输入，比较 decisions/usage/错误码）+ 性能基准（criterion，p50/p95 回归门）。无浏览器 UI（纯库）。
- **提交**：完整 PLAN 收口后自动 commit+push；提交信息带 REQ 锚。

## 参考实现位置与版本

- 参考仓：`~/code/tools/decision-cascade`（clone 自 `https://github.com/slavabars/decision-cascade.git`）
- 版本：`1.16.4`；commit：`a5642ae`
- 参考测试数：130 个测试文件（pytest），覆盖率门 ≥90%；本仓对拍用例以参考测试行为为输入源。
