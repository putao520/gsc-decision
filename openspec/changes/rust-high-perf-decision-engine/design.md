# Design: rust-high-perf-decision-engine

## Context

参考实现是 Python 单包（`src/` 6.9k 行 + `api/` 8.9k 行），行为真源为 `~/code/tools/decision-cascade` v1.16.4。目标是在 `gsc-decision` 仓库以 Rust 重建：可内嵌库、多后端动态适配、契约 1.x 兼容、性能显著优于 Python。

契约真源：`SPEC/02-SYSTEM.html`（模块/接口/决策 + REQ 正文）、`SPEC/04-DATA-MODEL.html`（实体）、`SPEC/11-TESTING.html`（TEST）、`SPEC/12-ALGORITHMS.html`（算法）、`SPEC/14-RUNTIME.html`（生命周期/并发/时序）。本 design 只做实现层编排，不引入新契约。

## Goals / Non-Goals

- Goals：进程内嵌库（无独立进程/端口）；零 Python 运行时；决策结果/错误码/pack/env 语义对齐；hash 路径 p50 ≤0.5ms；gpt2 CPU ≥2× 加速；GPU bf16 p50 ≤10ms；动态后端可插拔；同进程多实例；库内训练/校准。
- Non-Goals：HTTP/MCP/CLI/独立二进制；Web 管理后台；Prometheus/OTel 导出；1.x 之外协议；训练框架全量重写。

## Decisions

1. **Workspace 布局**（对齐 DEC-ARCH-01 / REQ-LIB-EMBED-1）：
   - `crates/gsc-decision-core`：schema、question、encoder、heads、pack、risk、conformal、backend、store、media、service、train、kernels（默认 features `["hash","cpu-simd","store"]`）。
   - `crates/gsc-decision-encoder-cuda|hip|intel|mlx`：各后端 crate 实现 `KernelBackend`/`StateEncoder`/`VisionEncoder` trait，经 `EncoderBackendRegistry` 动态注册。
2. **动态后端抽象**（DEC-ARCH-01 / REQ-ENC-BACKENDS-4）：`EncoderBackendRegistry::build(name, cfg)`；`auto` 按设备性能探测结果选择；每个后端独占 worker（GPU/Metal 会话不并发）；统一输出 CPU f32 `[batch, feature_dim]`，复用 pooling/投影/缓存/批处理。
3. **并发与批合并**（DEC-ARCH-03 / REQ-PERF-BATCH-1 / REQ-RUNTIME-CONC-2）：调用方线程执行同步 API；编码 worker 收集 1ms 窗口或满批的缺失 prompt 合并 encode 后按调用拆回；特征/头缓存 16 分片 `parking_lot::RwLock<LruCache>`，前向不持锁；库不创建异步运行时。
4. **JSON 契约**（DEC-ARCH-05）：serde 显式字段 + `skip_serializing_if` 实现 exclude_none；概率字典 `IndexMap` 保序；signature 计算复刻 Python `json.dumps` 默认分隔符（自定义序列化器）。
5. **数值**（DEC-ARCH-06）：推理 f32，统计 f64；`statrs::distribution::Beta::inverse_cdf` 实现 Clopper–Pearson；IRLS 线性求解自研高斯消元（f64）。
6. **存储**（DEC-ARCH-08）：JSONL 原子重写（tmp+fsync+rename）；`rusqlite` WAL + busy_timeout + dedup_key UNIQUE；AES-256-GCM（`aes-gcm`）AAD 绑定 decision_id。
7. **错误模型**（REQ-LIB-ERR-1）：`GscDecisionError{code,message,extra,detail}`，ErrorCode 覆盖参考实现错误码 + 库生命周期错误；消息不含 state。
8. **契约对拍**（REQ-COMPAT-GOLDEN-1）：`scripts/parity/` 调 Python 参考实现生成 golden JSON，固定 seed 与 pack 夹具；Rust 侧按容差比较（结构精确、浮点 1e-5/1e-4/1e-3）。

## Risks / Trade-offs

- `.pt` pickle 读取与 zip 布局：用 `pytorch-reader`（ZIP+pickle 张量）+ fixtures 对拍；不匹配即修，不静默跳过。
- cudarc/cutile/hiprc/mlx-rs 早期阶段依赖：锁精确版本并经 KernelBackend trait 隔离；仅在对应平台 CI 门验证；其他平台请求该后端为构造错误。
- 探索 RNG 不逐位对拍：benefit 探索路径按统计语义测试。
- 图像解码差异：媒体 golden 仅对特征向量容差放宽并记录依据。

## Migration Plan

1. 脚手架 workspace + CI（`cargo fmt --check`、`clippy -D warnings`、`test --jobs 1`、`check_derivation.py`）。
2. 核心链路：schema/question/encoder-hash/heads/pack → 本地 decide + golden 冒烟。
3. 级联策略（threshold/risk/conformal/benefit）+ 存储/审计 + 媒体。
4. 自研融合算子内核 + 后端 crate（cpu-simd/cuda cudarc+cuTile/hip hiprc/intel/mlx）+ 数值门 + 性能基线 + 内嵌库 doctest。
5. 训练/校准库函数 + 对拍（库调用回放）+ 波末全量验证：build → test → fmt → 派生链审计 → 基准回归门 → 提交。

## Open Questions

- 无（契约以 SPEC 为准；实现细节在实施中按对拍结果收敛）。
