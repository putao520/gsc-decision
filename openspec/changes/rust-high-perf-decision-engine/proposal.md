# Proposal: rust-high-perf-decision-engine

## Why

`decision-cascade`（Python，v1.16.4，commit `a5642ae`）是本地类型化决策引擎（Noul/Choice/Score + 校准 + 便宜→昂贵级联 + SystemOne 协议），但受 GIL、torch/transformers 运行时与进程模型限制。用户要求把它在 `gsc-decision` 以 Rust 重写为**可内嵌库（纯库交付）**的高性能兼容实现：算子自研、低层原生栈（CUDA cudarc+cuTile / ROCm hiprc / Intel oxicuda-levelzero / Apple MLX / CPU SIMD / Hash）动态抽象，不使用 Candle/ONNX Runtime 等多层框架，对调用方保持 1.x 语义契约。

本项目是内嵌决策引擎库：不存在 HTTP 服务、MCP 服务器、CLI 或独立二进制。

## What Changes

- 新建 Rust workspace：`gsc-decision-core`（schema/question/encoder/heads/pack/risk/conformal/backend/store/media/service/train/kernels）+ 可选编码器后端 crate（`encoder-cuda`(cudarc+cuTile) / `encoder-hip`(hiprc) / `encoder-intel`(oxicuda-levelzero) / `encoder-mlx`(mlx-rs)）；CPU SIMD 与 Hash 内置于 core。
- 计算后端动态抽象：`StateEncoder`/`VisionEncoder` trait + `EncoderBackendRegistry`，运行期 `DECISION_ENCODER_BACKEND=auto|hash|cpu|cuda|hip|intel|mlx` 选择，能力自描述，失败 fail-closed；设备探测性能优先（`DECISION_DEVICE=auto`，`DECISION_DEVICE_RANK=performance|static`）。
- 可内嵌库形态：`DecisionEngine` / `AsyncDecisionEngine`，显式 `DecisionConfig`（可绕过 env），同进程多实例隔离，最小默认 feature 集（不引入 HTTP/CLI/异步运行时依赖）。
- 契约兼容：决策结果形状（Noul/Choice/Score）、错误码（GscDecisionError）、级联策略、反馈/审计/统计存储、pack 目录/manifest/Ed25519、`DECISION_*` 环境变量语义、`schema_version="1"`、SystemOne 出站协议；以 Python golden 对拍为验收。
- 性能：调用内去重 + 跨调用编码批合并（coalescing，Rust 新增 `DECISION_ENCODE_COALESCE`/`DECISION_ENCODE_THREADS`）、无全局锁热路径（分片 LRU）、每问题一次 GEMM。
- 训练/校准库函数：`train::heads`、`train::calibrate`、`train::risk_conf`、`train::metrics`。
- 治理载体：`PRD/`、`SPEC/`（HTML 2.0，59 REQ / 23 Entity / 46 TEST / 19 ALGO）、`AGENTS.md`、`docs/SURVEY.md`、`scripts/check_derivation.py`。

## Out of Scope

- HTTP 服务、MCP 服务器、CLI、独立二进制、Web 控制台、Prometheus/OTel 导出、Python/TypeScript SDK、systemd/Docker 部署脚本（均非本库需求）。
- 不修改参考实现；不引入 Python 运行时；不做训练框架全量重写（仅库内训练头/温度校准/风险与 conformal 拟合/指标）。
- 不实现 1.x 之外的协议扩展；模型权重直接读取 HF safetensors + tokenizer.json + config.json（自研图执行与算子，无 ONNX/Candle）。

## REQ Anchors

REQ-LIB-EMBED-1, REQ-LIB-ERR-1, REQ-RUNTIME-LIFE-1, REQ-SCHEMA-TYPES-1, REQ-ENC-HASH-1, REQ-ENC-TEXT-2, REQ-ENC-BACKENDS-4, REQ-HEAD-LINEAR-1, REQ-HEAD-OPTION-2, REQ-PACK-LAYOUT-1, REQ-PACK-RESOLVE-2, REQ-PACK-SIGN-3, REQ-CASCADE-POLICY-2, REQ-RISK-MODEL-2, REQ-CONF-CERT-1, REQ-BENEFIT-POLICY-1, REQ-STORE-FEEDBACK-1, REQ-STORE-AUDIT-3, REQ-MEDIA-VALIDATION-1, REQ-TRAIN-HEADS-1, REQ-TRAIN-CALIB-2, REQ-TRAIN-RISKCONF-3, REQ-TRAIN-METRICS-4, REQ-PERF-BATCH-1, REQ-PERF-BENCH-5, REQ-COMPAT-GOLDEN-1, REQ-GPU-DEVICE-1, REQ-GPU-PRECISION-2, REQ-KERNEL-STACK-5.

## Impact

- 新增 crates/ 与 Cargo workspace；不影响参考仓。
- 验收门：`python3 scripts/check_derivation.py` 全绿；golden 对拍全绿；criterion 基线回归门；多后端数值门（CPU 1e-5 / GPU 1e-3）。
