# embeddable-lib delta

## Purpose

可内嵌库形态：`DecisionEngine`/`AsyncDecisionEngine`、显式 `DecisionConfig`、同进程多实例、最小默认 feature 集、类型化错误。契约真源为 `SPEC/02-SYSTEM.html`（REQ-LIB-EMBED-1、REQ-LIB-ERR-1、REQ-RUNTIME-LIFE-1）与 `SPEC/05-DEPLOYMENT.html`。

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

库 SHALL 支持 `DecisionConfig::from_env()` 与显式构造；同一进程可创建多个 DecisionEngine 实例（不同 pack/后端/策略），实例间缓存/统计/反馈存储隔离。

#### Scenario: 两实例互不干扰

- WHEN 同进程创建两个不同配置的引擎并交替调用
- THEN 各自返回各自 pack/策略的结果，缓存与统计互不影响

### Requirement: 纯库交付与最小默认 feature 集

默认 feature 集 SHALL 为 `hash` + `cpu-simd` + `store`，不引入 HTTP/CLI/异步运行时依赖；cuda/hip/intel/mlx/vision/sqlite/http-client/hf-download 均为可选 feature；不提供独立二进制、HTTP 服务、MCP 或 CLI。

#### Scenario: 依赖裁剪

- WHEN 外部 crate 仅启用默认 features
- THEN 依赖树不含 axum/hyper/cudarc/cutile/hiprc/mlx/tokio

### Requirement: 库错误模型

`GscDecisionError` SHALL 携带 ErrorCode（覆盖参考实现错误码 + ENGINE_NOT_READY/ENGINE_SHUTDOWN/INTERNAL）、message、extra、detail；消息不含 state/images/反馈体；不暴露 HTTP 状态码或 HTTP 头。

#### Scenario: 错误码与附加字段

- WHEN 未训练头 / 模态不支持 / 后端不可用
- THEN 返回对应 ErrorCode 与 signature/checkpoint_dir、supported/requested、backend/status_code 附加字段
