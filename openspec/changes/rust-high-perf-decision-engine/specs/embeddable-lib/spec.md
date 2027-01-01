# embeddable-lib delta

## Purpose

可内嵌库形态：`DecisionEngine`/`AsyncDecisionEngine`、显式 `DecisionConfig`、同进程多实例、最小默认 feature 集、类型化错误。契约真源为 `SPEC/02-SYSTEM.html`（REQ-LIB-EMBED-1、REQ-LIB-ERR-1、REQ-RUNTIME-LIFE-1）与 `SPEC/05-DEPLOYMENT.html`。

默认嵌入模型为 `ibm-granite/granite-embedding-311m-multilingual-r2`（~311M 参数，ModernBERT 架构，52 种语言，Apache-2.0；`hidden_size=768`，RoPE + GeGLU + GQA/MHA、局部滑窗与全局注意力交替的双向 encoder-only）。模型权重与分词器随 crate 编译期嵌入，`cargo add` 后运行期无需网络即可离线使用；首次构建若缺少本地嵌入缓存，可从 Hugging Face Hub 自动下载至 `~/.cache/gsc-decision` 后嵌入（缓存命中构建不联网，失败且无缓存则构建失败）。支持模型图路径收敛为 `gpt2`（因果，显式 `causal`）、`bert`（encoder-only）、`modernbert`（RoPE+GeGLU+GQA/局部+全局注意力，默认 `encoder`），另保留 `hash` 确定性编码路径；非目标 decoder 架构不再支持。

<!-- @trace REQ-LIB-EMBED-1 [criterion:REQ-LIB-EMBED-1-AC01,REQ-LIB-EMBED-1-AC02,REQ-LIB-EMBED-1-AC03,REQ-LIB-EMBED-1-AC04] -->
<!-- @trace REQ-LIB-ERR-1 [criterion:REQ-LIB-ERR-1-AC01,REQ-LIB-ERR-1-AC02,REQ-LIB-ERR-1-AC03] -->
<!-- @trace REQ-RUNTIME-LIFE-1 [criterion:REQ-RUNTIME-LIFE-1-AC01,REQ-RUNTIME-LIFE-1-AC02,REQ-RUNTIME-LIFE-1-AC03] -->

## ADDED Requirements

### Requirement: 库 API 不强制进程与运行时

`gsc-decision-core` SHALL 导出 `DecisionEngine`（同步 decide/decide_many/feedback/calibrate/info/readiness/shutdown）与 `AsyncDecisionEngine`（async fn 包装，不创建 runtime、不依赖 tokio）；库不自行启动全局运行时/线程（除显式创建的编码 worker）；类型化错误 `GscDecisionError` 覆盖全部错误码。

#### Scenario: 外部 crate 进程内调用

- WHEN 外部 Rust 程序依赖 gsc-decision-core 并调用 decide
- THEN 无需启动进程或端口即可得到与参考实现决策契约同语义的 DecisionResponse；doctest 通过

### Requirement: 显式配置与多实例隔离

库 SHALL 支持 `DecisionConfig::from_env()` 与显式构造；`DecisionConfig::default()` 与 `from_env()` 在 `DECISION_MODEL_ID` 未设置时 SHALL 使用默认 `model_id = Some("ibm-granite/granite-embedding-311m-multilingual-r2")`、`encoder_kind = "encoder"`（`EncoderKind::default` 同步为 `Encoder`）；默认模型权重（BF16 safetensors，实测 623,341,952 字节）、分词器（tokenizer.json，33,384,821 字节）与 config.json 在编译期嵌入 crate，运行期加载默认模型不得访问网络或依赖外部模型目录；显式 `model_id = None` 或 `DECISION_ENCODER_BACKEND=hash` SHALL 选择 Hash 编码器（dim 默认 64）；显式 `model_id` 为 gpt2 时调用方须显式选择 `encoder_kind = "causal"`；同一进程可创建多个 DecisionEngine 实例（不同 pack/后端/策略），实例间缓存/统计/反馈存储隔离。

#### Scenario: 两实例互不干扰

- WHEN 同进程创建两个不同配置的引擎并交替调用
- THEN 各自返回各自 pack/策略的结果，缓存与统计互不影响

#### Scenario: 默认嵌入模型离线可用

- WHEN 外部 Rust 程序 cargo add 后使用默认 DecisionConfig（不设置 DECISION_MODEL_ID）并在断网环境初始化编码器
- THEN 使用内嵌的 ibm-granite/granite-embedding-311m-multilingual-r2 权重与分词器以 encoder 模式编码成功，不发起 HF Hub 请求；非目标 model_type（非 gpt2/bert/modernbert）配置加载返回启动错误

### Requirement: 纯库交付与最小默认 feature 集

默认 feature 集 SHALL 保持 `hash` + `cpu-simd` + `store`（hash 编码器仍可选，CPU SIMD 可运行内嵌 ModernBERT 默认模型），不引入 HTTP/CLI/异步运行时依赖；cuda/hip/intel/mlx/vision/sqlite/http-client/hf-download 均为可选 feature（默认模型的运行期内嵌加载不依赖 `hf-download`）；不提供独立二进制、HTTP/gRPC 服务、MCP 或 CLI。首次构建缺嵌入资产时的 HF Hub 下载缓存目录为 `~/.cache/gsc-decision`。

#### Scenario: 依赖裁剪

- WHEN 外部 crate 仅启用默认 features
- THEN 依赖树不含 axum/hyper/cudarc/cutile/hiprc/mlx/tokio

### Requirement: 库错误模型

`GscDecisionError` SHALL 携带 ErrorCode（覆盖参考实现错误码 + ENGINE_NOT_READY/ENGINE_SHUTDOWN/INTERNAL）、message、extra、detail；消息不含 state/images/反馈体；不暴露 HTTP 状态码或 HTTP 头。

#### Scenario: 错误码与附加字段

- WHEN 未训练头 / 模态不支持 / 后端不可用
- THEN 返回对应 ErrorCode 与 signature/checkpoint_dir、supported/requested、backend/status_code 附加字段
