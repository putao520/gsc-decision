# encoder-backends delta

## Purpose

编码器多后端动态抽象：`StateEncoder`/`VisionEncoder` trait + `EncoderBackendRegistry`，后端 hash/cpu(自研 SIMD)/cuda(cudarc 0.19+cuTile 0.5.x)/hip(hiprc 0.3)/intel(oxicuda-levelzero)/mlx(mlx-rs 0.34) 运行期可选，统一输出 CPU f32 `[batch, feature_dim]`。契约真源为 `SPEC/02-SYSTEM.html`（REQ-ENC-*、REQ-GPU-*）与 `SPEC/03-PROCESS.html`（PIPE-ENCODE）。

<!-- @trace REQ-ENC-BACKENDS-4 [criterion:REQ-ENC-BACKENDS-4-AC01,REQ-ENC-BACKENDS-4-AC02,REQ-ENC-BACKENDS-4-AC03,REQ-ENC-BACKENDS-4-AC04,REQ-ENC-BACKENDS-4-AC05] -->
<!-- @trace REQ-ENC-HASH-1 [criterion:REQ-ENC-HASH-1-AC01,REQ-ENC-HASH-1-AC02] -->
<!-- @trace REQ-GPU-DEVICE-1 [criterion:REQ-GPU-DEVICE-1-AC01,REQ-GPU-DEVICE-1-AC02] -->
<!-- @trace REQ-GPU-PRECISION-2 [criterion:REQ-GPU-PRECISION-2-AC01,REQ-GPU-PRECISION-2-AC02] -->
<!-- @trace REQ-PERF-BATCH-1 [criterion:REQ-PERF-BATCH-1-AC01,REQ-PERF-BATCH-1-AC02] -->

## ADDED Requirements

### Requirement: 统一编码器 trait 与后端注册表

`core::kernels` SHALL 定义 `KernelBackend`（张量/GEMM/attention/norm/激活/softmax/pool/heads 原语）与 `StateEncoder { encode(&[String]) -> Result<Tensor2D>; feature_dim() }`、`VisionEncoder`；`EncoderBackendRegistry` 按名称（hash/cpu/cuda/hip/intel/mlx）动态构造；所有后端输出 CPU f32 `[batch, feature_dim]` 并复用 masked mean pool + 固定投影 + 特征缓存 + 批处理；自研算子不依赖 Candle/ONNX Runtime/torch。

#### Scenario: 同进程多后端与能力自描述

- WHEN 同一进程创建两个不同后端实例或调用 info()
- THEN 各自独立工作；capabilities 返回 {modalities,devices,dtypes,formats}；config.encoder_backend 回显生效后端

### Requirement: 运行期后端选择 fail-closed

`DECISION_ENCODER_BACKEND=auto|hash|cpu|cuda|hip|intel|mlx` SHALL 在启动期解析；auto 按性能优先探测（无 MODEL_ID→hash；有 MODEL_ID→候选设备微基准评分选最高；DECISION_DEVICE_RANK=static 时按 cuda→hip→mlx→intel→cpu）；显式不可用/未编译 feature/模型格式不支持为启动错误，不回退其他后端。

#### Scenario: 不可用后端启动失败

- WHEN 在无 CUDA 的 Linux 主机设 DECISION_ENCODER_BACKEND=cuda 或未启用 mlx feature 设 mlx
- THEN 引擎构造失败并输出可操作提示，列出可用后端

### Requirement: cudarc 纯 CUDA 与 MLX 后端

`encoder-cuda` SHALL 用 cudarc 0.19（Driver API + NVRTC/cuBLASLt，dynamic-loading）+ cutile 0.5.x 自研 tile 内核执行 Transformer 前向（Tensor Core mma，SM80+/CUDA 13.3+），不依赖 torch/Python/ONNX Runtime/Candle；`encoder-hip` SHALL 用 hiprc 0.3（HIP Driver/hiprtc/hipBLASLt，dynamic-loading，rocm-* ABI 特性）+ 自研 HIP 内核执行（可选 cubecl-hip 0.12）；`encoder-mlx` SHALL 用 mlx-rs 0.34 在 Apple Silicon 执行并由独占 worker 驱动（mlx Array 不 Send）；CPU 后端 SHALL 用自研 SIMD 内核；全部与 torch 参考容差 GPU 1e-3（bf16/fp16）、fp32 1e-5。

#### Scenario: 后端数值门

- WHEN 对同一模型与输入分别用 torch 参考、自研 CPU SIMD、cudarc+cuTile、hiprc、mlx-rs 编码
- THEN CPU f32 差异 ≤1e-5，GPU bf16/fp16 差异 ≤1e-3；模型权重绑定契约（PIPE-ENCODE：config.json+safetensors+tokenizer.json）缺文件/架构不支持/形状不符启动失败

### Requirement: 编码批合并与并发隔离

编码 worker SHALL 将请求内去重后的缺失 prompt 按 DECISION_ENCODE_BATCH 分块，并跨请求在 1ms 窗口或满批时合并为一次 encode 后按请求拆回（错误归属原请求）；DECISION_ENCODE_COALESCE=0 关闭；GPU/Metal 会话独占，CPU 并发按 DECISION_ENCODE_THREADS；特征缓存 16 分片无全局锁。

#### Scenario: 合并结果一致

- WHEN 并发请求同时编码相同与不同 prompt
- THEN 合并/非合并路径结果逐位一致，缓存命中不改变数值

### Requirement: 跨平台客户端矩阵（厂商原生低层 + CPU 基线，无 wgpu）

库 SHALL 在 Windows/Linux/macOS × NVIDIA/AMD/Intel/无 GPU 每格提供可用路径：CPU SIMD 基线（所有 OS/无 GPU 默认）、厂商原生可选（cuda/hip/intel/mlx）、Hash；auto 性能优先探测（枚举 CUDA/ROCm/MLX/Intel/CPU 候选 → 微基准评分 → 选最高分，同分 cuda→hip→mlx→intel→cpu tie-break；DECISION_DEVICE_RANK=static 时退回固定顺序）；无厂商 SDK 构建机可编译（dynamic-loading）；不引入 wgpu 等通用图形层。

#### Scenario: 无 GPU 与跨平台自动选择

- WHEN 客户端在无 GPU 的 Windows 主机或 Apple Silicon Mac 上初始化引擎
- THEN 无 GPU 时 auto 选 cpu；Apple Silicon 选 mlx（若启用 feature）；显式请求不可用后端启动失败
