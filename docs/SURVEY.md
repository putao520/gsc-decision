# decision-cascade 测绘与识别报告（Rust 高性能重写输入）

- 参考仓：`https://github.com/slavabars/decision-cascade.git` → 本地 `~/code/tools/decision-cascade`
- 版本：`1.16.4`（`pyproject.toml` 动态版本 `src.__version__`）；commit `a5642aeeb2921e49cf6c10b9c732c3ba7db290b4`（2026-12-22，tag `snake-v1-9-ga5642ae`）
- 许可：Apache-2.0；运行时：Python 3.11+、FastAPI/uvicorn、torch/transformers、numpy/scipy、pydantic
- 测试：130 个 pytest 文件，覆盖率门 ≥90%；文档 47 篇（含 20 篇英文）；部署脚本 7 个

## 1. 源码规模（实测）

| 层 | 文件 | 行数 |
|---|---:|---:|
| `src/`（核心库） | 39 | 6,942 |
| `api/`（HTTP/MCP/CLI/SDK） | 21 | 8,920 |
| `training/`（SFT/RLCD/校准/风险/发布） | 22 | — |
| `eval/`（基准/校准/延迟/conformal/risk/drift） | 60+ | — |
| `sdk/typescript/` | 8 | — |

最大单文件：`api/server/main.py` 2,493 行、`api/cli.py` 1,462 行、`api/server/service.py` 1,177 行。

## 2. 核心链路（识别结论）

```
state(不透明字符串) ──build_prompt(spec)──▶ prompt 文本
   ├─ HashStateEncoder: Unicode lowercase → 空白 split → blake2b(digest_size=8) % dim 累加 → L2 归一
   ├─ Transformer(causal|encoder): tokenize → 前向 → masked_mean_pool(clamp min 1) → project_features(截断/补零) → CPU f32
   └─ Vision: 图像解码像素校验 / ffmpeg 抽帧 → 视觉编码 → features + weight*project(media)
                 ▼ [batch, feature_dim]
   Heads: NoulHead(Linear→sigmoid/T) | ChoiceHead(Linear→softmax/T) | ScoreHead(Linear→softmax/T) | OptionScoringChoiceHead(<state_proj(f),option_proj(e)>/√d)
                 ▼
   NoulResult{type,noul,confidence=2|p-0.5|} / ChoiceResult{type,choice,probabilities,confidence} / ScoreResult{type,score,probabilities,confidence,legend}
                 ▼
   Policy(abstain/risk/conformal) → Backend(local | http(SystemOne) | cascade{threshold|risk|benefit|conformal}) → usage(route/escalated/reason/cost/latency)
```

- 无 token 自回归生成；单次决策 = 每 prompt 1 次编码 + 每问题 1 次头前向。
- `questions_signature`：`sha256(json.dumps({name: spec_to_dict(spec)}, sort_keys=True, ensure_ascii=False))[:16]`（Python 默认分隔符 `", "` / `": "`）；`template_signature` 对 choice 去 `options`/`criteria`、保留 score `levels`。
- 特征缓存 LRU 以 prompt 为键（默认 256）；头缓存 LRU 键 `f"{dim}:{signature}"`（默认 64）。

## 3. Python 模块 → Rust 模块映射（M01–M15）

| SPEC 模块 | Rust crate / 子模块 | 参考实现 | 关键契约 |
|---|---|---|---|
| M01 `schema` | `gsc-decision-core::schema` | `src/schemas.py`, `src/versioning.py` | 三型结果、置信度、分布校验、`schema_version="1"` |
| M02 `question` | `core::question` | `src/sampler/questions.py`, `src/question_router.py` | prompt 模板、signature/template_signature、off/exact/embedding 路由 |
| M03 `encoder` | `core::encoder` + feature 后端 crate | `src/encoder/{base,caching,factory,pooling,transformer,gemma,vision}.py`, `src/device.py` | Hash/CpuSimd/Cuda(cudarc+cuTile)/Hip(hiprc)/Intel/Mlx 自研融合算子后端、pooling、投影、缓存、批处理 |
| M04 `heads` | `core::heads` | `src/decision_head/heads.py` | 4 种头、温度、option embeddings、checkpoint |
| M05 `pack` | `core::pack` | `src/packs_hub.py`, `src/pack_signing.py`, `src/heads_index.py` | 目录/metadata/manifest/Ed25519/HF 缓存/共享索引 |
| M06 `service` | `core::service` | `api/server/service.py`, `src/explain.py` | decide/decide_many、warmup、untrained、readiness、explain |
| M07 `risk` | `core::risk` | `src/risk.py` | 6 特征、IRLS（C=0.2）、gate、few-shot |
| M08 `conformal` | `core::conformal` | `src/conformal.py` | CP 上界、fixed-sequence 101 点、Bonferroni、证书校验 |
| M09 `backend` | `core::backend` | `src/backends/{base,local,http,cascade,benefit,conformal,protocol}.py` | local/http/cascade 与 4 策略、usage 合并、价格表 |
| M10 `store` | `core::store` | `src/feedback_store.py`, `api/server/{decision_log,stats}.py` | 反馈 JSONL/SQLite、审计 JSONL+AES-GCM、Stats/ECE/drift |
| M11 `media` | `core::media` | `src/encoder/vision.py`, `src/media/video.py` | root allow-list、像素/字节限制、ffmpeg 抽帧、融合 |
| M12 `train` | `core::train` | `training/*`, `src/calibration.py` | 头训练、温度校准、风险/conformal 拟合、评估指标 |

> 本项目为可内嵌库：参考实现中的 `api/server`、`api/mcp_server.py`、`api/cli.py`、`api/sdk` 等服务面不在范围内。

## 4. 环境变量（98 个 `DECISION_*` 引用，核心面）

- 编码器/模型：`MODEL_ID, FEATURE_DIM, ENCODER_KIND, DEVICE, DTYPE, MAX_LENGTH, ENCODE_BATCH, WARMUP, UNTRAINED, CHOICE_HEAD, VISION_MODEL_ID, VISION_DIM`
- 后端/级联：`BACKEND, BACKEND_URL, BACKEND_MODEL, BACKEND_MODALITIES, BACKEND_TIMEOUT, BACKEND_RETRIES, CASCADE_FALLBACK_URL, CASCADE_FALLBACK_MODEL, CASCADE_FALLBACK_MODALITIES, CASCADE_THRESHOLD, CASCADE_POLICY, CASCADE_RISK_BUDGET, CASCADE_ESCALATION_COST, CASCADE_ERROR_COST, CASCADE_FEEDBACK_SHRINKAGE, CASCADE_EXPLORE, CASCADE_EXPLORE_SEED, CASCADE_REMOTE_ACCURACY, CASCADE_REMOTE_ACCURACY_BOUND, RISK_MODEL_PATH, RISK_FEW_SHOT_N, RISK_GATE_DELTA, CONFORMAL_PATH`
- pack：`CHECKPOINT_DIR, PACK_REPO, PACK_CACHE, PACK_PUBKEY, PACK_PUBKEY_FILE, PACK_REQUIRE_SIGNATURE, HEADS_CACHE_SIZE, HEADS_INDEX_DIR, HEADS_INDEX_VERIFY_SHA`
- 存储/审计：`FEEDBACK_PATH, FEEDBACK_BACKEND, DECISION_LOG, DECISION_LOG_STATE, DECISION_LOG_KEY_FILE, DECISION_LOG_TTL_HOURS, DECISION_LOG_MAX_EVENTS, DECISION_LOG_MAX_BYTES, STATS_TOKEN, DRIFT_ECE, DRIFT_MIN_EXAMPLES`
- 限额/policy：`MAX_STATE_CHARS, MAX_INSTRUCTIONS_CHARS, MAX_QUESTIONS, MAX_OPTIONS, MAX_OPTION_CHARS, MAX_MEDIA_ITEMS, MAX_BODY_BYTES, ABSTAIN_CONFIDENCE, MAX_RISK_BUDGET, MAX_COST_UNITS, MAX_COST_USD, MAX_LATENCY_MS`
- 媒体：`MEDIA_ROOT, MEDIA_MAX_BYTES, MEDIA_MAX_PIXELS, VIDEO, VIDEO_MAX_SECONDS, VIDEO_TIMEOUT`
- 库内其余：`PRICE_TABLE, QUESTION_ROUTER, QUESTION_ROUTER_THRESHOLD`（参考实现的服务面 env 不在范围内）
- Rust 新增：`ENCODE_COALESCE`（默认 1）、`ENCODE_THREADS`（默认 min(4, cores)）、`ENCODER_BACKEND`（auto|hash|cpu|cuda|hip|intel|mlx）

## 5. 错误码（对拍矩阵基础）

库错误码：`UNTRAINED_HEADS`、`MODALITY_NOT_SUPPORTED`、`POLICY_UNSUPPORTED`、`POLICY_LIMIT_EXCEEDED`、`DECISION_LOG_DISABLED`、`DECISION_NOT_FOUND`、`DECISION_EXPIRED`、`IDEMPOTENCY_CONFLICT`、`QUESTION_REQUIRED`、`DECISION_LOG_INVALID`、`MEDIA_INVALID`、`REQUEST_INVALID`、`FEEDBACK_LIMIT_EXCEEDED`、`FEEDBACK_UNSUPPORTED`、`FEEDBACK_STORE_BUSY`、`BACKEND_UNAVAILABLE`、`INVALID_QUESTION`，以及库生命周期 `ENGINE_NOT_READY`/`ENGINE_SHUTDOWN`/`INTERNAL`。

## 6. 参考实现性能特征（来源：README / docs/en/latency.md / docs/en/benchmarks.md）

| 场景 | 参考实现实测 | Rust 目标（PRD-METRIC-PERF） |
|---|---|---|
| hash 编码器（CPU，3 问题） | Python 单请求（含 GIL/序列化开销） | 吞吐 ≥5×；p50 ≤0.5ms，p95 ≤2ms |
| gpt2 CPU（max_length=64，batch 8） | 175.2 ms/state（batch 32 最优） | p50 ≤参考 0.5×（≥2× 加速） |
| gpt2 GPU（max_length=256，bf16） | 8.8–9.5 ms/state（batch 16） | p50 ≤10ms，p95 ≤25ms |
| rubert-tiny2 CPU/GPU | 1.6–4.5 ms/state | 批合并 + 无 GIL |
| 头前向（3 头 batch 64） | 0.019 ms p50 | 一次 GEMM/问题 |
| /health /ready | — | p50 ≤0.1ms |

关键性能杠杆（测绘结论）：`DECISION_ENCODE_BATCH` 批处理（GPU 12×/CPU 1.5–2.7×）、`DECISION_MAX_LENGTH` 截断（256→64 省 2.3×）、bf16/fp16（GPU 2.5×）、无 GIL 并发、跨请求编码合并（Rust 新增）、无全局锁热路径。

## 7. 数值契约与容差

- 概率/置信度/score/cost：1e-5（f32 推理）；未训练头（hash+seed）1e-4；GPU bf16/fp16 1e-3。
- 统计量（ECE/Brier/AURC/Clopper–Pearson）：1e-6；IRLS 权重 1e-5。
- 结构键集合精确相等；字符串/整数/bool 精确；时间/ID 字段仅格式校验。

## 8. 风险与识别缺口（Rust 侧必须显式处理）

1. `.pt` 读取：参考实现产出 PyTorch zip+pickle；Rust 用 `pytorch-reader`（ZIP+pickle 张量）读取，或转换工具（safetensors）；不依赖 Candle。zip 路径/张量布局需 fixtures 对拍（`pack_v0.8.0.pt`、公开 gpt2 pack）。
2. `json.dumps` 默认分隔符含空格：signature 计算必须逐字节复刻，不能用紧凑分隔符（Rust 侧用自定义序列化器或手工拼装）。
3. `torch.eye(feature_dim, hidden)` 左乘语义：等价截断/右补零，但需对 hidden<feature_dim 与 hidden>feature_dim 双向单测。
4. Python `random` 与 Rust RNG 不逐位一致：benefit 探索路径只要求分布语义一致（exploration 仅影响统计期望），对拍时固定 seed 且比较非探索路径。
5. 图像解码差异（Pillow vs `image` crate）：像素上限与 RGB 转换一致，JPEG 解码像素值可能有 ±1 差异，媒体路径容差需在 golden 中显式放宽（仅媒体特征路径）。
6. 外部后端 4xx/超时/重试语义、`usage` 清洗、`escalated` 计数需逐条契约测试。
7. 多后端（自研 CPU SIMD / cudarc+cuTile / hiprc / mlx）数值一致性：CPU f32 1e-5、GPU bf16/fp16 1e-3；cudarc+cuTile 与 mlx 需各自平台 CI 门；第三方内核依赖（cudarc/cutile/mlx-rs）锁版本 + KernelBackend trait 隔离。
8. 内嵌库形态：库不强制 runtime/不强制 axum；默认 feature 最小集；多实例隔离需显式测试。

## 9. 交付形态决策

- 主形态：可内嵌 Rust 库（`gsc-decision-core` + feature 内核 crate），同步/异步 API、显式 `DecisionConfig`、同进程多实例；纯库交付（不要求构建二进制、不依赖任何外部 ML 框架）。
- 内核栈：自研融合算子（只针对 decision-cascade 编码器图，非通用推理引擎）经 KernelBackend trait 落在 cudarc 0.19 + cutile 0.5.x（CUDA）、hiprc 0.3（AMD ROCm）、oxicuda-levelzero 0.5（Intel）、mlx-rs 0.34（Apple）、CPU SIMD；无 Candle/ONNX Runtime/wgpu。客户端矩阵：macOS/Linux/Windows × NVIDIA/AMD/Intel/无 GPU，厂商原生 + CPU 基线，无 wgpu。
- 外壳：`gsc-decision` 单二进制（serve/mcp/doctor/pack/feedback/batch/eval/train），兼容参考实现 HTTP/MCP/CLI/pack/env/错误契约。
