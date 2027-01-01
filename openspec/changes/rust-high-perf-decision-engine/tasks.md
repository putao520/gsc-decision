# Tasks: rust-high-perf-decision-engine

每个任务标注 SPEC REQ 锚与写域（文件域互斥，可并发；执行体禁跑共享 cargo build/test/clippy）。

## 1. Workspace 与治理门

- [x] 1.1 建立 Cargo workspace（`crates/gsc-decision-core`（含自研 kernels/CPU SIMD）, `-encoder-cuda`, `-encoder-hip`, `-encoder-intel`, `-encoder-mlx`），feature 矩阵按 `SPEC/05-DEPLOYMENT` crate-matrix；REQ-LIB-EMBED-1
- [x] 1.2 接入 `scripts/check_derivation.py` 到 CI 门；`cargo fmt --check` / `clippy -D warnings` / `test --jobs 1` 脚本；REQ-LIB-EMBED-1

## 2. 核心库：类型/问题/编码/头/包

- [x] 2.1 `core::schema`：Noul/Choice/Score 结果、置信度、分布校验、`schema_version="1"`、`is_compatible`；REQ-SCHEMA-TYPES-1, REQ-SCHEMA-VERSION-2
- [x] 2.2 `core::question`：QuestionSpec、build_prompt/build_option_prompt、questions_signature/template_signature（复刻 Python json 分隔符）、question router off/exact/embedding；REQ-ENC-TEXT-2, REQ-ROUTER-MODES-1
- [x] 2.3 `core::encoder` + `core::kernels`：`KernelBackend`/`StateEncoder`/`VisionEncoder` trait、`EncoderBackendRegistry`、自研算子与 CPU SIMD 内核、HashStateEncoder、text/vision 编码器、masked_mean_pool、project_features、特征 LRU 分片缓存、批合并 worker；REQ-ENC-HASH-1, REQ-ENC-TEXT-2, REQ-ENC-CACHE-3, REQ-ENC-BACKENDS-4, REQ-KERNEL-STACK-5, REQ-PERF-BATCH-1, REQ-PERF-CONCURRENCY-2
- [x] 2.4 `core::heads`：Noul/Choice/Score/OptionScoring 头、温度、option embeddings、checkpoint 读写（`pytorch-reader` ZIP+pickle 张量 / safetensors）、头缓存 LRU；REQ-HEAD-LINEAR-1, REQ-HEAD-OPTION-2, REQ-HEAD-CKPT-3
- [x] 2.5 `core::pack`：pack 目录/metadata/temperature、查找顺序与 warmup、untrained 策略、manifest sha256/Ed25519、HF 缓存、共享 heads 索引（flock）；REQ-PACK-LAYOUT-1, REQ-PACK-RESOLVE-2, REQ-PACK-SIGN-3, REQ-PACK-INDEX-4

## 3. 级联/校准/存储/媒体

- [x] 3.1 `core::risk`：decision_features、IRLS fit_logistic、ErrorRiskModel、gate_verdict、few-shot 重训与恢复；REQ-RISK-FEATURES-1, REQ-RISK-MODEL-2, REQ-RISK-GATE-3, REQ-RISK-FEWSHOT-4
- [x] 3.2 `core::conformal`：min_certifiable_n、Clopper–Pearson（statrs Beta）、fixed-sequence 选择、validate_certificate；REQ-CONF-CERT-1, REQ-CONF-CASCADE-2
- [x] 3.3 `core::backend`：local/http(SystemOne 客户端预算重试)/cascade + threshold/risk/benefit/conformal 策略、usage 清洗与合并、价格表；REQ-CASCADE-BACKENDS-1, REQ-CASCADE-POLICY-2, REQ-CASCADE-HTTP-3, REQ-CASCADE-USAGE-4, REQ-BENEFIT-POLICY-1, REQ-BENEFIT-FEEDBACK-2, REQ-BENEFIT-EXPLORE-3
- [x] 3.4 `core::store`：反馈 JSONL/SQLite（WAL/dedup_key/裁剪）、审计日志 JSONL+AES-256-GCM、Stats/ECE/drift、幂等缓存；REQ-STORE-FEEDBACK-1, REQ-STORE-SQLITE-2, REQ-STORE-AUDIT-3, REQ-STORE-STATS-4
- [x] 3.5 `core::media`：root allow-list/路径安全、图像解码像素校验、ffmpeg/ffprobe 抽帧、HashVision/Clip 融合；REQ-MEDIA-VALIDATION-1, REQ-MEDIA-VIDEO-2, REQ-MEDIA-FUSION-3
- [x] 3.6 `core::service`：DecisionService decide/decide_many、缓存、warmup、readiness、explain、catalog、`DecisionEngine`/`AsyncDecisionEngine` 同步/异步库 API 与 `DecisionConfig`；REQ-LIB-EMBED-1, REQ-LIB-ERR-1, REQ-RUNTIME-LIFE-1, REQ-EXPLAIN-PAYLOAD-1, REQ-POLICY-FIELDS-1, REQ-POLICY-ABSTAIN-2

## 4. 多后端 crate 与数值门

- [x] 4.1 `encoder-cuda`：cudarc 0.19（dynamic-loading/NVRTC/cuBLASLt）+ cutile 0.5.x tile 内核（GEMM/attention/norm/softmax，Tensor Core mma，SM80+/CUDA 13.3+）；模型加载契约（PIPE-ENCODE）；REQ-ENC-BACKENDS-4, REQ-KERNEL-STACK-5, REQ-GPU-DEVICE-1, REQ-GPU-PRECISION-2
- [x] 4.2 `kernels`：自研算子集（embedding/norm/RoPE/GQA-MHA attention 在线 softmax/GELU/残差/pool/project/heads/softmax-sigmoid）+ CPU SIMD 内核（AVX2/AVX-512/NEON 分派/线程池）+ gpt2/bert 基线图执行（非目标架构移除与 ModernBERT 新增见第 6 节未完成任务）；REQ-KERNEL-STACK-5, REQ-ENC-BACKENDS-4
- [x] 4.3 `encoder-hip`：hiprc 0.3（dynamic-loading/hiprtc/hipBLASLt，rocm-* ABI 特性）+ 自研 HIP 内核；REQ-ENC-BACKENDS-4, REQ-KERNEL-STACK-5
- [x] 4.4 `encoder-mlx`：mlx-rs 0.34 Apple Silicon Metal，独占 worker；REQ-ENC-BACKENDS-4
- [x] 4.5 `encoder-intel`：oxicuda-levelzero 0.5 Intel Level Zero（SPIR-V/XMX，libloading）；REQ-ENC-BACKENDS-4, REQ-KERNEL-STACK-5
- [x] 4.6 训练/校准库函数：train::heads、train::calibrate、train::risk_conf、train::metrics；REQ-TRAIN-HEADS-1, REQ-TRAIN-CALIB-2, REQ-TRAIN-RISKCONF-3, REQ-TRAIN-METRICS-4

## 5. 对拍/测试/性能/验收

- [x] 5.1 `scripts/parity/` 生成 Python golden（decide、decide_many、SystemOne 协议转换、级联策略、反馈、pack 加载、训练/校准产物）并与库调用结果比较；REQ-COMPAT-GOLDEN-1, REQ-COMPAT-ERRORS-2, REQ-COMPAT-PACK-3
- [x] 5.2 单元/契约/安全/内嵌库测试落地（对应 SPEC/11-TESTING 46 条 TEST）；REQ-SEC-LIMITS-1, REQ-SEC-PRIVACY-2, REQ-SEC-FILES-4, REQ-LIB-EMBED-1, REQ-LIB-ERR-1
- [x] 5.3 criterion 基准 + baseline.json 回归门 + docs/PERF.md；REQ-PERF-BENCH-5, REQ-PERF-HEADS-3
- [x] 5.4 波末全量验证：`cargo fmt --check` → `clippy -D warnings` → `cargo test --jobs 1` → golden 对拍 → 基准门 → `check_derivation.py` → 提交（提交信息带 REQ 锚）；REQ-COMPAT-GOLDEN-1

## 6. 默认嵌入模型切换与非目标架构清理（待实现）

- [ ] 6.1 默认模型切换为 granite-embedding-311m-multilingual-r2（嵌入权重、离线可用）：`DecisionConfig::default()`/`from_env()` 默认 `model_id=Some("ibm-granite/granite-embedding-311m-multilingual-r2")`、`encoder_kind="encoder"`（`EncoderKind::default` 同步），编译期嵌入 `config.json`/`tokenizer.json`/`model.safetensors`，运行期离线加载；首次构建缺嵌入资产时从 Hugging Face Hub 下载至 `~/.cache/gsc-decision` 后嵌入（缓存命中构建离线，失败无缓存则构建失败）；REQ-ENC-TEXT-2, REQ-LIB-EMBED-1
- [ ] 6.2 `kernels::graph` 与配置架构收敛：删除非目标 decoder 架构变体/解析/前向分派，`arch_from_name` 仅接受 gpt2/bert/modernbert；新增 ModernBERT 前向（`norm_eps` LayerNorm、`norm_bias` 控制 bias、`embeddings.norm`、融合 `Wqkv`/`Wo`、按 `Wi` 前 `input` 后 `gate` 切分的 GeGLU `act(input)*gate`、MLP `Wo`、`layer_id % global_attn_every_n_layers == 0` 全局层用 `global_rope_theta` 与全局双向掩码、否则局部滑窗 `|i-j|<=local_attention/2` + `local_rope_theta` 并叠加 key padding mask、第 0 层 Identity `attn_norm`、`mlp_norm` 后残差、`final_norm`）；`ModelConfig` 对 modernbert 的 `layer_norm_eps` 字段从 JSON `norm_eps` 读取（缺省 1e-5）、激活 JSON 键集合补 `hidden_activation` 且 modernbert 缺省 `"gelu"`（`Activation::Gelu`）、补 `global_rope_theta`（亦接受 `rope_theta` 别名，缺省 160000.0）/`local_rope_theta`（缺省 10000.0，null 时取 global）/`global_attn_every_n_layers`（缺省 3）/`local_attention`（缺省 128），`resolved_head_dim` 保持显式 `head_dim` 优先、否则 `hidden_size/num_heads`；保留 gpt2/bert/hash 路径；REQ-KERNEL-STACK-5, REQ-ENC-TEXT-2, REQ-ENC-HASH-1
- [ ] 6.3 清理代码与文档中的非目标架构残留（含 `encoder/mod.rs` 的 causal 注释）并更新测试/benchmark/对拍：覆盖 gpt2（显式 causal）、bert、modernbert（默认 granite 模型离线编码与 torch ModernBertModel 对拍，CPU f32 1e-5/GPU 按精度契约）、hash 四条路径，以及非目标架构 fail-closed 拒绝；验证 crates.io 包体积上限与 docs.rs 构建网络策略；REQ-KERNEL-STACK-5, REQ-LIB-EMBED-1, REQ-COMPAT-PACK-3, REQ-PERF-BENCH-5
