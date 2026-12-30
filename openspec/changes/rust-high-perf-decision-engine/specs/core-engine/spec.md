# core-engine delta

## Purpose

核心决策库 `gsc-decision-core`：类型化决策、问题规格/prompt/signature、决策头、权重包、级联策略、风险模型、保形证书、反馈/审计存储与媒体融合。契约真源为 `SPEC/02-SYSTEM.html`、`SPEC/04-DATA-MODEL.html`、`SPEC/12-ALGORITHMS.html`。

<!-- @trace REQ-SCHEMA-TYPES-1 [criterion:REQ-SCHEMA-TYPES-1-AC01,REQ-SCHEMA-TYPES-1-AC02,REQ-SCHEMA-TYPES-1-AC03] -->
<!-- @trace REQ-ENC-TEXT-2 [criterion:REQ-ENC-TEXT-2-AC01,REQ-ENC-TEXT-2-AC02] -->
<!-- @trace REQ-HEAD-LINEAR-1 [criterion:REQ-HEAD-LINEAR-1-AC01,REQ-HEAD-LINEAR-1-AC02,REQ-HEAD-LINEAR-1-AC03] -->
<!-- @trace REQ-PACK-RESOLVE-2 [criterion:REQ-PACK-RESOLVE-2-AC01,REQ-PACK-RESOLVE-2-AC02] -->
<!-- @trace REQ-CASCADE-POLICY-2 [criterion:REQ-CASCADE-POLICY-2-AC01,REQ-CASCADE-POLICY-2-AC02] -->
<!-- @trace REQ-RISK-MODEL-2 [criterion:REQ-RISK-MODEL-2-AC01,REQ-RISK-MODEL-2-AC02] -->
<!-- @trace REQ-CONF-CERT-1 [criterion:REQ-CONF-CERT-1-AC01,REQ-CONF-CERT-1-AC03] -->
<!-- @trace REQ-BENEFIT-POLICY-1 [criterion:REQ-BENEFIT-POLICY-1-AC01,REQ-BENEFIT-POLICY-1-AC02] -->
<!-- @trace REQ-STORE-AUDIT-3 [criterion:REQ-STORE-AUDIT-3-AC01,REQ-STORE-AUDIT-3-AC03] -->

## ADDED Requirements

### Requirement: 类型化决策结果与概率校验

`core::schema` SHALL 输出 NoulResult/ChoiceResult/ScoreResult（字段与参考实现 dataclass 逐字一致），概率键集等于选项/等级集合、非负、和为 1±1e-6；choice 取最大概率首个；score=Σ i·p_i；confidence 为概率而非 logit；`schema_version` 恒 `"1"`。

#### Scenario: 三型结果 JSON 形状

- WHEN 决策结果为 noul/choice/score
- THEN 序列化字段分别为 {type,noul,confidence} / {type,choice,probabilities,confidence} / {type,score,probabilities,confidence,legend}，且 null 可选字段不输出

### Requirement: prompt 模板与问题签名逐字节复刻

`core::question` SHALL 按固定模板拼 prompt，并用 Python `json.dumps` 默认分隔符（`", "` / `": "`、`sort_keys=True`、`ensure_ascii=False`）计算 `questions_signature` 与 `template_signature`；`build_option_prompt` 不含 state。

#### Scenario: signature 与 Python 一致

- WHEN 对同一问题集计算 signature
- THEN 输出与参考实现 16 hex 完全一致；template_signature 对 choice 去掉 options/criteria、保留 score levels

### Requirement: 头前向与温度缩放

`core::heads` SHALL 实现 Noul/Choice/Score 线性头与 OptionScoring 双线性头，温度 T>0 仅作用于 logits；option_scoring logits=<state_proj(f),option_proj(e)>/√dim 且两个投影无 bias；未训练头按 seed 确定性初始化。

#### Scenario: 温度缩放与双线性打分

- WHEN 设置 T≠1 或 choice_head=option_scoring
- THEN 概率与参考实现在 1e-5 内一致；option embeddings 由编码器现算且不持久化

### Requirement: 级联策略与 usage

`core::backend` SHALL 按优先级 benefit > conformal > risk budget > confidence threshold 判定升级；仅不确定子集调用 fallback；usage 清洗外部 server 字段并计算 route/escalated/reason/cost/latency；4xx 不重试且超时预算覆盖重试。

#### Scenario: 四种策略与整单回退

- WHEN 策略为 threshold/risk/conformal/benefit 或模态缺失/primary 未训练
- THEN 升级集合、reason、escalated、usage 与参考实现一致；fallback 结果覆盖子集

### Requirement: 审计日志与 state 加密

`core::store` SHALL 写审计 JSONL（0600/0700），state 仅显式 opt-in；有 key file 时只写 AES-256-GCM `state_enc`，AAD 绑定 decision_id；按 id 删除后不可再读；TTL/容量裁剪原子重写。

#### Scenario: state_enc 与删除

- WHEN 启用 DECISION_DECISION_LOG_STATE=1 与 KEY_FILE
- THEN 记录含 state_enc 而非明文；错密钥/篡改返回不含 state 的记录并告警；删除后读取返回 DECISION_NOT_FOUND
