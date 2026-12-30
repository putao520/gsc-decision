# 性能方法学与基准报告（gsc-decision-core）

> 锚点：`REQ-PERF-BENCH-5`、`REQ-PERF-HEADS-3`、`REQ-PERF-BATCH-1`、`REQ-KERNEL-STACK-5`、`TEST-PERF-BENCH-1`、`PRD-METRIC-PERF`。
> **实测数字状态**：已由 **2026-12-31 波末真实跑分**填入。基线来自本机真实 `cargo bench --workspace --jobs 1`（06:11–06:17，Flat 采样，31 个 benchmark）后经 `check_bench_regression.py --update` 写入的 `crates/gsc-decision-core/benches/baseline.json`；验证列来自 06:23–06:28 独立第二轮 `check_bench_regression.py --spec-gates --csv`（62 个指标行全部 `OK`，`--spec-gates` 通过）。所有数字均由脚本读取上述实测文件核对计算，非编造。

## 1. 测量方法与纪律

- **测量框架**：criterion 0.5（`crates/gsc-decision-core/benches/kernels.rs`、`benches/engine.rs`，`Cargo.toml` 声明 `harness = false`）。
- **统计量来源**：
  - `target/criterion/<group>/<bench>/new/estimates.json` 的 `median.point_estimate`（均值/中位点估计，单位 ns）；
  - `target/criterion/<group>/<bench>/new/sample.json` 的逐样本单迭代耗时 `times[i] / iters[i]` 排序后线性插值取 **p95**（回退无 `sample.json` 时用 median 代替 p95）。
- **采样参数**：全部 criterion group 均显式使用 `SamplingMode::Flat`（`benches/kernels.rs` 的 `kernels`、`heads`、`kernels_gpt2`；`benches/engine.rs` 的 `hash_encode`、`prompt`、`engine`），固定每样本迭代数，样本目标时长 ≈ `measurement_time / sample_size`：
  - `kernels` 单算子与 `heads` 头前向：`sample_size = 100`（criterion 默认）、`measurement_time = 5s`（默认）→ 约 50 ms/样本；
  - `hash_encode`（含 `threads_8`）与 `prompt`：全局 `Criterion` 配置 `measurement_time = 3s`，`sample_size = 100`（默认）→ 约 30 ms/样本；
  - `engine` 组：`sample_size = 50`、`measurement_time = 3s`（全局配置）→ 约 60 ms/样本；
  - `kernels_gpt2/gpt2_cpu_simd_2layer_seq64`：`sample_size = 20`，`measurement_time = 3s` → 约 150 ms/样本。
  - **采用 Flat 采样的原因**：共享宿主上 criterion Linear 采样的早期样本迭代预算小（仅 ~1 ms 量级），单次 OS 调度抢占/中断即可把逐样本分布尾部拉高 >10%，触发 p95 误报；Flat 采样拉长固定样本预算后，单次抢占在更长样本内被摊薄，同时保持 10% 回归阈值与 p50/p95 统计定义不变。
- **实测环境与负载脚注**：CPU 为 Intel Core i9-10900KF（10 物理核 / 20 逻辑核，最高 4.9 GHz，governor `schedutil`）。基线采集窗口（06:11–06:17）宿主 load average 约 **18–23**（共享宿主存在其它会话编译负载）；06:23–06:28 独立验证窗口 load average 约 **11→7**。基线仅在相同二进制、相同配置与同一 CPU/微架构上有效；跨负载/跨机器比较无效。
- **验证历史（如实记录）**：在共享宿主高外部负载窗口（外部 `gllm` 编译进程占用约 600–1100% CPU）曾出现微基准 p95 抖动 >10% 的失败轮次；切换 Flat 采样并在负载回落后重测，06:23–06:28 独立验证轮 31 项（62 个 p50/p95 指标）劣化全部未超过 +10%（全部 `status=OK`），且 `--spec-gates` 通过（`decide_hash_3q` p50 ≤ 0.5 ms / p95 ≤ 2 ms，`readiness` / `info` p50 ≤ 0.1 ms）。
- **确定性夹具**：内核/头输入向量与 GPT-2 合成权重均由固定算术序列生成（非随机种子漂移）；prompt/hash 文本集固定；`DecisionEngine` 固定 `feature_dim = 64`、`encoder_backend = hash`、`untrained = allow`、`warmup = false`，临时空 checkpoint 目录（不产生磁盘 IO 抖动）。
- **线程与环境控制**：
  - CPU SIMD 内核线程数由 `BENCH_CPU_THREADS` 控制（默认 1）；
  - 编码并发配置参考 `DECISION_ENCODE_THREADS`（SPEC 默认 `min(4, cores)`；Hash 编码器在库内内联执行，不经 worker 池）；
  - `verify.sh` 与回归命令默认 `RUSTC_WRAPPER= CARGO_BUILD_RUSTC_WRAPPER=`，禁用 sccache 避免编译/包装器抖动；
  - 跑分机器必须固定 governor、无并发重型构建负载；比较两次基准应在同一机器、同一 CPU 型号/微架构与 feature 集下完成。
- **基线失效条件**（满足任一即须用 `--update` 重建基线并在 PR 说明）：
  1. CPU 型号/核心拓扑/AVX 特性集或 GPU 型号/CUDA/ROCm 驱动版本变更；
  2. Rust 工具链 major/minor、release profile（LTO/codegen-units/opt-level）或 feature 集变更；
  3. 算子定义、张量布局或 benchmark 参数（维度/batch/seq/层数）变更；
  4. SPEC 目标阈值变更。

## 2. SPEC 性能门槛清单（原文数值抄录）

| 锚点 | 场景 | 门槛（SPEC 原文数值） |
| --- | --- | --- |
| `PRD-METRIC-PERF` | CPU hash 编码器，3 问题/请求，8 并发闭环 | 吞吐 ≥ 参考实现 Python 的 **5×**；单请求 **p50 ≤ 0.5 ms**，**p95 ≤ 2 ms** |
| `PRD-METRIC-PERF` / `TEST-PERF-BENCH-1` | `readiness()` / `info()` | **p50 ≤ 0.1 ms** |
| `PRD-METRIC-PERF` / `REQ-KERNEL-STACK-5` | CPU 自研内核（gpt2，`max_length=64`，batch 8） | **p50 ≤ 参考实现 CPU 的 0.5×**（≥ 2× 加速）且 **p95 不高于参考实现** |
| `PRD-METRIC-PERF` / `REQ-KERNEL-STACK-5` | GPU 自研内核（cudarc+cuTile，gpt2，bfloat16，`max_length=256`） | **p50 ≤ 10 ms**，**p95 ≤ 25 ms** |
| `REQ-PERF-BENCH-5` / `TEST-PERF-BENCH-1` | `benches/baseline.json` 回归门 | 基线记录 **p50/p95**；劣化 **≤10%** 通过，劣化 **>10% 失败**（注：PRD-METRIC-PERF 文本写作“劣化 ≤10% 即失败”，以 SPEC `REQ-PERF-BENCH-5`/`TEST-PERF-BENCH-1` 的“>10% 失败”为准，脚本默认 `threshold_pct = 10.0`） |
| `TEST-KERNEL-STACK-1` / `REQ-KERNEL-STACK-5` | 自研 GEMM/attention vs cuBLAS / hipBLAS | 同尺寸 **≥ cuBLAS 90%**（HIP ≥ hipBLAS 90%）并记录于 `docs/PERF.md` |
| `REQ-KERNEL-STACK-5` | 启动时间（`DecisionEngine::new` 完成 warmup 到 ready，PRD-METRIC-PERF） | **≤ 3 s**（不含模型下载） |

### 数值精度与对拍容差（与性能测量同约束）

| 场景 | 容差（SPEC 原文） | 来源 |
| --- | --- | --- |
| CPU f32（自研内核 / hash 编码 + 测试 pack） | **1e-5**（未训练头 hash+seed 容差 **1e-4**，`REQ-COMPAT-GOLDEN-1`） | `REQ-GPU-PRECISION-2`、`REQ-COMPAT-GOLDEN-1` |
| GPU bf16 / fp16（CUDA、ROCm）与 MLX f16 | **1e-3** | `REQ-GPU-PRECISION-2`、`REQ-KERNEL-STACK-5` |
| 结构化 golden 键集合 / 字符串 / 整数 / bool | 精确相等；时间/ID 字段（`latency_ms`、`decision_id`、`created_at`、`updated_at`）仅格式校验 | `REQ-COMPAT-GOLDEN-1` |

## 3. 基准清单与 criterion ID 对应

`check_bench_regression.py` 的 `REQUIRED_BENCHMARKS` 与 `target/criterion/<id>/new/estimates.json` 一一对应：

| 类别 | criterion benchmark id |
| --- | --- |
| 单算子 GEMM / Linear / Embedding | `kernels/gemm_768x768`、`kernels/linear_16x768x768`、`kernels/embedding_768` |
| Norm / 激活 / 池化 / 投影 | `kernels/layer_norm_64x768`、`kernels/rms_norm_64x768`、`kernels/gelu_tanh_64x768`、`kernels/swiglu_64x2048`、`kernels/masked_mean_pool_64x768`、`kernels/project_features_768_to_64` |
| Softmax / Sigmoid / Attention | `kernels/softmax_rows_64x3`、`kernels/sigmoid_64x768`、`kernels/attention_64x12x64_causal` |
| 决策头前向（3 类型 + 融合 Linear / Bilinear） | `heads/evaluate_3_types`、`heads/fused_linear_noul_64x64`、`heads/fused_linear_choice_64x64`、`heads/fused_linear_score_64x64`、`heads/option_scoring_bilinear` |
| 自研 gpt2 图（CPU SIMD） | `kernels_gpt2/gpt2_cpu_simd_2layer_seq64` |
| Hash encode（批 1/16/64 与 8 线程） | `hash_encode/batch_1`、`hash_encode/batch_16`、`hash_encode/batch_64`、`hash_encode/threads_8` |
| Prompt build + signature | `prompt/build_3q`、`prompt/signature_3q` |
| `DecisionEngine` 端到端 | `engine/decide_hash_3q`、`engine/readiness`、`engine/info`、`engine/decide_many_16`、`engine/decide_many_64`、`engine/decide_concurrent_8`、`engine/decide_concurrent_64` |

> GPU（cudarc+cuTile）内核基准不在本文件默认 CPU 套件内；GPU 基准需在启用对应 encoder feature 的专用机器窗口单独运行并追加到 `docs/PERF.md` 与基线。

## 4. 复现命令

```bash
export CARGO_HOME="${CARGO_HOME:-/tmp/cargo-home}"
export RUSTC_WRAPPER= CARGO_BUILD_RUSTC_WRAPPER=

# 1) 运行 criterion 基准（默认写入 target/criterion/）
cargo bench -p gsc-decision-core --jobs 1

# 2) 首次建基线（在同机稳定状态下）
python3 scripts/ci/check_bench_regression.py --update

# 3) 回归门校验（默认劣化 >10% 失败；--spec-gates 额外检查 p50/p95 绝对延迟门）
python3 scripts/ci/check_bench_regression.py
python3 scripts/ci/check_bench_regression.py --spec-gates --csv /tmp/bench_report.csv

# 4) 波末全链路验证（默认含 cargo bench + baseline 回归门；--skip-bench 仅调试主流程）
scripts/ci/verify.sh
scripts/ci/verify.sh --skip-bench
```

`baseline.json` 结构：`{"schema_version": 1, "threshold_pct": 10, "bench_version": "criterion-0.5", "metrics": {"<criterion id>": {"p50_ns": ..., "p95_ns": ...}}}`。
门控 fail-closed：`baseline.json` 缺失、必需 benchmark 缺项、当前 `target/criterion` 缺结果或任一 p50/p95 劣化超过阈值均以退出码 1 失败。

## 5. 实测结果表（2026-12-31 波末实测）

> 时间单位统一为 µs（保留 3 位小数；完整原始 ns 值见 `baseline.json` 与回归 CSV）。Δ% = `(验证值 − 基线值) / 基线值 × 100%`：**正值表示劣化，负值表示改善**；回归门只拦截 `Δ% > +10%`，负向改善（即使绝对值 >10%）记 `OK`。

### 5.1 本机 CPU 单算子与头前向

| Benchmark ID | 基线 p50 (µs) | 基线 p95 (µs) | 验证 p50 (µs) | 验证 p95 (µs) | Δp50% | Δp95% | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `kernels/gemm_768x768` | 87837.951 | 89943.621 | 80929.220 | 82007.994 | -7.87% | -8.82% | 回归门通过（p95 Δ 精确值 -8.8229%） |
| `kernels/linear_16x768x768` | 3044.344 | 3295.845 | 3268.485 | 3404.319 | +7.36% | +3.29% | 劣化 <10%，回归门通过 |
| `heads/evaluate_3_types` | 1.968 | 2.017 | 2.044 | 2.212 | +3.82% | +9.66% | p95 Δ 精确值 +9.6606%，接近但未超 +10% |
| `kernels_gpt2/gpt2_cpu_simd_2layer_seq64` | 255260.638 | 259303.510 | 229828.829 | 231522.013 | -9.96% | -10.71% | 2 层合成 GPT-2，seq=64，单序列单线程；负 Δ 为加速改善（非劣化） |

### 5.2 Hash encode 与 `DecisionEngine` 延迟

p50/p95 列为基线值（µs）；验证 Δ 为独立第二轮相对基线的百分比变化。SPEC 达标按 SPEC 绝对延迟门与吞吐门实测判定（无绝对门槛的项目标 `—`）。

| Benchmark ID | 基线 p50 (µs) | 基线 p95 (µs) | 验证 Δp50% / Δp95% | SPEC 目标 | 达标 |
| --- | ---: | ---: | ---: | --- | --- |
| `hash_encode/batch_1` | 1.976 | 1.992 | +0.50% / +2.60% | — | — |
| `hash_encode/batch_16` | 31.456 | 31.667 | +0.49% / +1.84% | — | — |
| `hash_encode/batch_64` | 127.389 | 128.663 | +0.87% / +5.38% | — | — |
| `engine/decide_hash_3q` | 15.729 | 16.092 | +0.74% / +2.83% | p50 ≤ 0.5 ms，p95 ≤ 2 ms | 达标（基线 p50 15.729 µs ≤ 500 µs、p95 16.092 µs ≤ 2000 µs；验证 15.846/16.548 µs 亦达标，`--spec-gates` 通过） |
| `engine/decide_concurrent_8`（每请求均摊报告值） | 6.940 | 12.739 | -69.55% / -73.79% | 8 并发吞吐 ≥ Python 5× | 达标（吞吐换算见表下注与 §5.3） |
| `engine/decide_concurrent_64`（每请求均摊报告值） | 1.894 | 2.053 | -7.23% / -10.03% | — | — |
| `engine/readiness` | 16.466 | 16.745 | +1.37% / +1.52% | p50 ≤ 0.1 ms | 达标（16.466 µs ≤ 100 µs） |
| `engine/info` | 5.309 | 5.369 | -4.82% / -4.70% | p50 ≤ 0.1 ms | 达标（5.309 µs ≤ 100 µs） |

- **`decide_concurrent_8` 吞吐换算依据**：`benches/engine.rs` 的 `iter_custom` 返回 `wall_elapsed / threads`（计时覆盖 `iters` 轮），criterion 再除以 `iters`，故表格报告值 `reported_time = wall / (threads × iters)`（每请求均摊耗时）。有效吞吐 ≈ `1 / reported_time`：验证 p50 报告值 2.113 µs（精确 2.112956 µs）对应 `1 / 2.112956 µs ≈ 473,271 req/s`，为 Python 8 并发 2,758.34 req/s 的 **≈171.58×**（≥5×）。基线 p50 报告值 6.940 µs（精确 6.939536 µs）对应 ≈144,102 req/s（≈52.24×），偏高源于基线采集窗口宿主 load 18–23 下 8 线程同步屏障等待被外部负载放大；验证窗口负载较低（load ≈11→7），基线 6.94 µs 与验证 2.11 µs 的差异主要反映宿主机调度负载而非代码回归。
- 完整 31 项基线见 §5.4。

### 5.3 与 Python 参考实现对比（`REQ-PERF-BENCH-5` 要求记录）

参考实现：`~/code/tools/decision-cascade` v1.16.4（commit `a5642ae`），Python 3.12.3，torch 2.16.0+cpu，CPU 20 逻辑核（实测 JSON 来源：2026-12-31 本机 Python 参考脚本输出，线性插值分位数）。跑分夹具：hash decide 为 3 问题/请求、单请求 1000 samples（warmup 50，feature cache 256）、8 并发 8000 请求；GPT-2 为 2 层合成权重、`batch=8`、`seq_len=64`、`hidden=768`、`num_heads=12`、`torch.set_num_threads(1)`、15 个 batch 样本。

| 场景 | Rust p50/p95 | Python p50/p95 | 加速比 / 吞吐比 | SPEC 目标 | 达标 |
| --- | --- | --- | --- | --- | --- |
| hash 编码器 3 问题 decide | 基线 **15.729 / 16.092 µs**（0.0157 / 0.0161 ms）；验证 15.846 / 16.548 µs | **0.245011 / 0.319635 ms**（0.2450105 / 0.3196346 ms） | 单请求吞吐（按 p50 倒数）Rust ≈63,576/s（验证 ≈63,109/s）vs Python 3,937.94/s ⇒ **≈16.14×**（验证 ≈16.03×）；8 并发报告值吞吐比 **≈171.58×**（见注 1） | 吞吐 ≥ 5×，p50 ≤ 0.5 ms（脚本 `--spec-gates` 另核 p95 ≤ 2 ms） | **达标**（p50 0.0157 ms ≤ 0.5 ms，p95 0.0161 ms ≤ 2 ms；单请求吞吐 ≈16.14× ≥ 5×；8 并发吞吐比 ≈171.58× ≥ 5×） |
| gpt2 CPU `max_length=64`, batch 8 | Rust benchmark 为**单序列** `gpt2_cpu_simd_2layer_seq64`（2 层合成 GPT-2，seq=64，`BENCH_CPU_THREADS` 默认 1）：验证 **229.829 / 231.522 ms**（基线 255.261 / 259.304 ms） | 同 2 层合成 GPT-2 **batch=8**、单线程：**125.396 / 131.755 ms**（均摊 per-seq **15.675 / 16.469 ms**） | Rust 单序列验证 p50 是 Python 单线程 batch8 p50 的 **1.83×**（基线 2.04×）；与 Python 均摊 per-seq p50 相比慢 **14.66×**（基线 16.28×，约 16×）；若 batch8 顺序执行 Rust 8 次单序列验证 p50 合计 ≈**1.84 s**（1838.631 ms） | Rust p50 ≤ Python 0.5×（≥2× 加速）且 p95 不高于参考实现 | **未达标** |
| GEMM 自研 vs cuBLAS/hipBLAS（GPU 窗口） | 未测（本机 GPU 不满足，需 GPU 专用窗口） | cuBLAS / hipBLAS 未测 | — | ≥ cuBLAS 90%（HIP ≥ hipBLAS 90%） | **未测** |

- **注 1（hash 吞吐与 GIL）**：单请求吞吐 = `1e9 / p50_ns`（基线 `1e9/15729.104 ≈ 63,576/s`，验证 `1e9/15845.604 ≈ 63,109/s`）。8 并发 Rust 有效吞吐 ≈ `1 / 2.112956 µs ≈ 473,271/s`（473,270.62/s），Python 8 并发实测 8000 请求耗时 2.90029 s ⇒ 吞吐 **2,758.34/s**，比值 = **171.58×**。Python 直劈多线程吞吐低主要受 GIL 限制（线程池无法并行执行 Python 侧 prompt/后处理字节码），此处如实展示端到端参考实现行为。
- **注 2（GPT-2 对比口径与差距原因）**：两侧对比基准同为 2 层合成权重、同 shape（`seq=64, hidden=768`）、同 GELU erf（`approximate='none'`），参考脚本数值自检 `smoke_max_abs_diff_batch_vs_single = 0.0`。Rust 侧为单序列、单线程自研 SIMD 内核，尚未实现 batch8 并行与高性能寄存器分块 GEMM；Python 侧即使 `torch.set_num_threads(1)` 也受益于 PyTorch 优化的 BLAS 批内 GEMM 调用，batch8 摊薄了逐层固定开销。SPEC 要求 `max_length=64, batch 8` 下 Rust p50 ≤ Python 0.5×：无论按 Python batch8 整体 p50（125.396 ms，0.5× 门槛 = 62.698 ms，而 Rust 8 次顺序执行约 1838.631 ms）还是按单序列直接对 batch 延迟（Rust 229.829 ms vs 门槛 62.698 ms）比较均未达标。附加探测（非参考脚本 JSON 记录）：PyTorch 默认 10 线程跑同 batch8 实测 p50 约 **29.37 ms**，差距更大。
- **注 3（GPU 未测原因）**：本机 GPU 为 GTX 1060（计算能力 SM61 < cuTile 要求的 SM80，且本机 `nvcc` 13.2 < cuTile 要求的 CUDA 13.3），无 AMD/Intel GPU，亦非 Apple Silicon（无 Metal/MLX 窗口）；按 SPEC/AGENTS 约定 GPU 后端选择失败为启动 fail-closed，不做静默回退。因此 GPU 自研内核与 cuBLAS/hipBLAS 对拍须留待满足硬件/CUDA 版本的 GPU 专用窗口实测补录，不填造数字。

### 5.4 完整 31 项基线与独立验证对照表

数据来源：`crates/gsc-decision-core/benches/baseline.json`（基线）与 2026-12-31 06:23–06:28 第二轮验证输出 CSV（当前值与 `delta_pct`）；两者 `baseline_ns` 已逐项核对一致，62/62 行 `status=OK`，`threshold_pct=10.0`。所有时间列单位统一为 **µs**（保留 3 位小数），按 benchmark ID 字典序排列：

| Benchmark ID | baseline p50 (µs) | baseline p95 (µs) | 验证 p50 (µs) | 验证 p95 (µs) | Δp50% | Δp95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `engine/decide_concurrent_64` | 1.894 | 2.053 | 1.757 | 1.847 | -7.23% | -10.03% |
| `engine/decide_concurrent_8` | 6.940 | 12.739 | 2.113 | 3.339 | -69.55% | -73.79% |
| `engine/decide_hash_3q` | 15.729 | 16.092 | 15.846 | 16.548 | +0.74% | +2.83% |
| `engine/decide_many_16` | 114.492 | 122.212 | 114.704 | 116.375 | +0.18% | -4.78% |
| `engine/decide_many_64` | 470.363 | 779.219 | 444.660 | 449.598 | -5.46% | -42.30% |
| `engine/info` | 5.309 | 5.369 | 5.053 | 5.117 | -4.82% | -4.70% |
| `engine/readiness` | 16.466 | 16.745 | 16.692 | 16.999 | +1.37% | +1.52% |
| `hash_encode/batch_1` | 1.976 | 1.992 | 1.985 | 2.044 | +0.50% | +2.60% |
| `hash_encode/batch_16` | 31.456 | 31.667 | 31.611 | 32.248 | +0.49% | +1.84% |
| `hash_encode/batch_64` | 127.389 | 128.663 | 128.497 | 135.579 | +0.87% | +5.38% |
| `hash_encode/threads_8` | 47.367 | 59.654 | 35.476 | 59.566 | -25.10% | -0.15% |
| `heads/evaluate_3_types` | 1.968 | 2.017 | 2.044 | 2.212 | +3.82% | +9.66% |
| `heads/fused_linear_choice_64x64` | 9.312 | 9.522 | 9.307 | 9.373 | -0.05% | -1.57% |
| `heads/fused_linear_noul_64x64` | 7.661 | 8.122 | 7.677 | 7.711 | +0.20% | -5.05% |
| `heads/fused_linear_score_64x64` | 7.899 | 8.078 | 7.909 | 7.971 | +0.13% | -1.33% |
| `heads/option_scoring_bilinear` | 0.169 | 0.172 | 0.169 | 0.171 | -0.38% | -0.77% |
| `kernels/attention_64x12x64_causal` | 2159.573 | 2373.276 | 2151.167 | 2170.959 | -0.39% | -8.52% |
| `kernels/embedding_768` | 0.075 | 0.081 | 0.073 | 0.074 | -1.42% | -9.13% |
| `kernels/gelu_tanh_64x768` | 184.301 | 186.177 | 185.888 | 201.325 | +0.86% | +8.14% |
| `kernels/gemm_768x768` | 87837.951 | 89943.621 | 80929.220 | 82007.994 | -7.87% | -8.82% |
| `kernels/layer_norm_64x768` | 103.789 | 107.028 | 103.360 | 104.179 | -0.41% | -2.66% |
| `kernels/linear_16x768x768` | 3044.344 | 3295.845 | 3268.485 | 3404.319 | +7.36% | +3.29% |
| `kernels/masked_mean_pool_64x768` | 10.693 | 11.715 | 10.604 | 10.678 | -0.83% | -8.85% |
| `kernels/project_features_768_to_64` | 0.022 | 0.028 | 0.023 | 0.024 | +5.68% | -17.12% |
| `kernels/rms_norm_64x768` | 54.850 | 55.765 | 54.736 | 55.280 | -0.21% | -0.87% |
| `kernels/sigmoid_64x768` | 244.124 | 290.481 | 242.382 | 245.960 | -0.71% | -15.33% |
| `kernels/softmax_rows_64x3` | 1.339 | 1.400 | 1.335 | 1.361 | -0.30% | -2.79% |
| `kernels/swiglu_64x2048` | 850.961 | 944.669 | 848.551 | 864.656 | -0.28% | -8.47% |
| `kernels_gpt2/gpt2_cpu_simd_2layer_seq64` | 255260.638 | 259303.510 | 229828.829 | 231522.013 | -9.96% | -10.71% |
| `prompt/build_3q` | 1.014 | 1.031 | 1.054 | 1.064 | +3.88% | +3.16% |
| `prompt/signature_3q` | 7.067 | 7.236 | 7.025 | 7.228 | -0.59% | -0.11% |
