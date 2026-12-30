//! 决策审计日志（M10）。
//!
//! 契约锚：REQ-STORE-AUDIT-3。行为真源：`api/server/decision_log.py`。
//!
//! 与参考实现逐字对齐的要点：
//! - JSONL，每行一条决策；`state` 默认不写，`state_enabled`（对应
//!   `DECISION_DECISION_LOG_STATE`）开启后才写；
//! - 提供密钥文件时 `state` 只写 `state_enc`（AES-256-GCM），其余字段保持明文可读；
//!   无密钥时明文 `state`；旧明文记录继续可读；
//! - 密钥文件每行一个 32 字节 hex/base64 密钥（`#` 注释、空行跳过），首行当前密钥，
//!   其余为轮换前的旧密钥；文件不得 group/world 可读；`key_id = hex(sha256(key)[..8])`；
//! - `state_enc = {v: 1, alg: "AES-256-GCM", key_id, nonce: base64(12B), ct: base64}`，
//!   AAD = `decision-cascade:audit:state:v1:` + `decision_id`；解密按 `key_id` 选密钥，
//!   失败/无密钥返回不含 `state` 的记录（不报错）；
//! - 记录字段：`v, decision_id, ts(YYYY-MM-DDTHH:MM:SSZ), questions{name:type},
//!   decisions{name:result}, usage, trained, backend, state|state_enc?, policy?`；
//! - 文件 0600、目录 0700；`get`/`get_many` 透明解密；`delete(id) -> bool`；
//!   `is_expired` 按 `ts` 与 TTL（默认 168h）判定，不可解析视为过期；
//! - 每 1000 次追加或超过 `max_bytes` 触发 `compact`（按 TTL 与
//!   `max_events`/`max_bytes` 裁剪，原子重写：tmp + rename）；
//! - `record` 返回错误供调用方决定；`try_record` 永不 panic（仅返回 bool）。

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use indexmap::IndexMap;
use parking_lot::Mutex;
use rand::RngCore as _;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::python_json_dumps;
use crate::schema::DecisionResult;
use crate::store::feedback::decision_to_record;

/// 审计记录 TTL 默认小时数（对应 `DEFAULT_TTL_HOURS`）。
pub const AUDIT_TTL_HOURS_DEFAULT: i64 = 168;

/// 审计日志最多保留事件数默认值（对应 `DEFAULT_MAX_EVENTS`）。
pub const AUDIT_MAX_EVENTS_DEFAULT: usize = 100_000;

/// 审计日志字节上限默认值（对应 `DEFAULT_MAX_BYTES`）。
pub const AUDIT_MAX_BYTES_DEFAULT: u64 = 50_000_000;

/// 密钥字节数（AES-256）。
pub const KEY_BYTES: usize = 32;

/// GCM nonce 字节数。
pub const NONCE_BYTES: usize = 12;

/// `state_enc` 的 AAD 前缀（完整 AAD = 前缀 + `decision_id`）。
pub const STATE_AAD: &[u8] = b"decision-cascade:audit:state:v1:";

/// `state_enc` 信封版本。
pub const ENVELOPE_VERSION: i64 = 1;

/// `state_enc` 信封算法名。
pub const ENCRYPTION_ALG: &str = "AES-256-GCM";

/// 每多少次追加触发一次自动 `compact`（对应参考实现 `_appends % 1000 == 0`）。
pub const COMPACT_EVERY: u64 = 1000;

/// 审计记录版本。
pub const ENTRY_VERSION: i64 = 1;

fn invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn internal(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::Internal, message)
}

fn io_error(action: &str, path: &Path, error: &std::io::Error) -> GscDecisionError {
    internal(format!(
        "decision log {action} failed for {}: {error}",
        path.display()
    ))
}

fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|v| v != 0.0).unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

#[cfg(unix)]
fn restrict_permissions(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt as _;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

#[cfg(not(unix))]
fn restrict_permissions(_path: &Path, _mode: u32) {}

#[cfg(unix)]
fn create_file_0600(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt as _;
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map(|_| ())
}

#[cfg(not(unix))]
fn create_file_0600(path: &Path) -> std::io::Result<()> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map(|_| ())
}

#[cfg(unix)]
fn is_group_or_world_accessible(metadata: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    metadata.permissions().mode() & 0o077 != 0
}

#[cfg(not(unix))]
fn is_group_or_world_accessible(_metadata: &fs::Metadata) -> bool {
    false
}

/// `state_enc` 的 AAD 字节（`STATE_AAD + decision_id`）。
pub fn state_aad(decision_id: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(STATE_AAD.len() + decision_id.len());
    aad.extend_from_slice(STATE_AAD);
    aad.extend_from_slice(decision_id.as_bytes());
    aad
}

fn format_ts(now: DateTime<Utc>) -> String {
    now.format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

fn parse_ts(value: Option<&Value>) -> Option<DateTime<Utc>> {
    let text = value?.as_str()?;
    DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|parsed| parsed.with_timezone(&Utc))
}

fn entry_ts(entry: &Value) -> Option<DateTime<Utc>> {
    parse_ts(entry.get("ts"))
}

/// 审计 `state` 加密密钥：32 字节原始密钥 + `key_id = hex(sha256(key)[..8])`。
///
/// `key_id` 让解密按标识直接选密钥（轮换后旧记录用旧密钥读回），无需逐个试解。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditKey {
    key_id: String,
    key: [u8; KEY_BYTES],
}

impl AuditKey {
    /// 由 32 字节原始密钥派生（自动计算 `key_id`）。
    pub fn new(key: [u8; KEY_BYTES]) -> Self {
        let digest = Sha256::digest(key);
        let key_id = hex::encode(&digest[..8]);
        Self { key_id, key }
    }

    /// 由字节切片构造：长度必须为 32 字节。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GscDecisionError> {
        if bytes.len() != KEY_BYTES {
            return Err(invalid(format!(
                "audit key must be {KEY_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let mut key = [0u8; KEY_BYTES];
        key.copy_from_slice(bytes);
        Ok(Self::new(key))
    }

    /// 解析密钥文件中的一行：32 字节 hex（64 字符）或标准 base64。
    ///
    /// 与参考实现 `_decode_key` 一致：先尝试 hex，再尝试严格 base64；
    /// 其它形态一律拒绝（错误消息带来源标签，不回显密钥内容）。
    pub fn parse_line(line: &str, source: &str) -> Result<Self, GscDecisionError> {
        let text = line.trim();
        if text.len() == KEY_BYTES * 2 {
            if let Ok(decoded) = hex::decode(text) {
                if decoded.len() == KEY_BYTES {
                    return Self::from_bytes(&decoded);
                }
            }
        }
        if let Ok(decoded) = STANDARD.decode(text) {
            if decoded.len() == KEY_BYTES {
                return Self::from_bytes(&decoded);
            }
        }
        Err(invalid(format!(
            "{source}: each key line must be 32 bytes in hex or base64"
        )))
    }

    /// `hex(sha256(key)[..8])`：解密时按此标识选择密钥。
    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    fn encrypt(&self, decision_id: &str, state: &str) -> Result<Value, GscDecisionError> {
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&self.key));
        let mut nonce_bytes = [0u8; NONCE_BYTES];
        rand::thread_rng().fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let aad = state_aad(decision_id);
        let ciphertext = cipher
            .encrypt(
                nonce,
                Payload {
                    msg: state.as_bytes(),
                    aad: &aad,
                },
            )
            .map_err(|_| internal("decision log state encryption failed"))?;
        let mut envelope = Map::new();
        envelope.insert("v".to_string(), Value::from(ENVELOPE_VERSION));
        envelope.insert("alg".to_string(), Value::String(ENCRYPTION_ALG.to_string()));
        envelope.insert("key_id".to_string(), Value::String(self.key_id.clone()));
        envelope.insert(
            "nonce".to_string(),
            Value::String(STANDARD.encode(nonce_bytes)),
        );
        envelope.insert("ct".to_string(), Value::String(STANDARD.encode(ciphertext)));
        Ok(Value::Object(envelope))
    }

    fn decrypt(&self, decision_id: &str, nonce_bytes: &[u8], ciphertext: &[u8]) -> Option<String> {
        let aad = state_aad(decision_id);
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&self.key));
        let nonce = Nonce::from_slice(nonce_bytes);
        let plaintext = cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad: &aad,
                },
            )
            .ok()?;
        String::from_utf8(plaintext).ok()
    }
}

/// 解析密钥文本（每行一个密钥，`#` 注释与空行跳过；首行当前密钥）。
///
/// 无任何密钥时报错（对应参考实现 `decision log key file has no keys`）。
pub fn parse_key_text(text: &str, source: &str) -> Result<Vec<AuditKey>, GscDecisionError> {
    let mut keys = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        keys.push(AuditKey::parse_line(trimmed, source)?);
    }
    if keys.is_empty() {
        return Err(invalid("decision log key file has no keys"));
    }
    Ok(keys)
}

/// 读取并解析密钥文件（`DECISION_DECISION_LOG_KEY_FILE`）。
///
/// 校验：文件存在且可读、必须是普通文件、不得 group/world 可读（权限掩码
/// `& 0o077 != 0` 即启动错误）。返回密钥列表，首项为当前加密密钥。
pub fn parse_key_file(path: &Path) -> Result<Vec<AuditKey>, GscDecisionError> {
    let display = path.display();
    let metadata = fs::metadata(path)
        .map_err(|_| invalid(format!("decision log key file is unreadable: {display}")))?;
    if !metadata.file_type().is_file() {
        return Err(invalid(format!(
            "decision log key file is not a regular file: {display}"
        )));
    }
    if is_group_or_world_accessible(&metadata) {
        return Err(invalid(format!(
            "decision log key file must not be group/world accessible: {display}"
        )));
    }
    let text = fs::read_to_string(path)
        .map_err(|_| invalid(format!("decision log key file is unreadable: {display}")))?;
    parse_key_text(&text, &display.to_string())
}

/// 用 `key` 加密 `state`，返回 `state_enc` 信封。
///
/// 信封字段：`{v: 1, alg: "AES-256-GCM", key_id, nonce: base64(12B), ct: base64}`；
/// AAD 绑定 `decision_id`（[`state_aad`]），nonce 每次新鲜随机。
pub fn encrypt_state(
    key: &AuditKey,
    decision_id: &str,
    state: &str,
) -> Result<Value, GscDecisionError> {
    key.encrypt(decision_id, state)
}

/// 解密 `state_enc` 信封：按 `key_id` 选密钥（缺失或未知标识时逐个尝试）。
///
/// 信封非法、密钥不匹配或认证失败返回 `None`（调用方保留不含 `state` 的记录）。
pub fn decrypt_state(keys: &[AuditKey], decision_id: &str, envelope: &Value) -> Option<String> {
    let map = envelope.as_object()?;
    let nonce_b64 = map.get("nonce")?.as_str()?;
    let ct_b64 = map.get("ct")?.as_str()?;
    let nonce_bytes = STANDARD.decode(nonce_b64).ok()?;
    if nonce_bytes.len() != NONCE_BYTES {
        return None;
    }
    let ciphertext = STANDARD.decode(ct_b64).ok()?;
    let wanted = map.get("key_id").and_then(Value::as_str);
    for key in keys {
        if let Some(key_id) = wanted {
            if key.key_id() != key_id {
                continue;
            }
        }
        if let Some(state) = key.decrypt(decision_id, &nonce_bytes, &ciphertext) {
            return Some(state);
        }
    }
    None
}

/// 一条待写入审计日志的记录（对应参考实现 `DecisionLog.record` 的关键字参数）。
#[derive(Clone, Debug, Default)]
pub struct AuditRecord {
    /// 决策 id（`decision_id`）。
    pub decision_id: String,
    /// 问题名 -> 类型（`"noul"` / `"choice"` / `"score"`）。
    pub questions: IndexMap<String, String>,
    /// 问题名 -> 决策结果。
    pub decisions: IndexMap<String, DecisionResult>,
    /// usage 字典（`route`/`escalated` 等）。
    pub usage: Map<String, Value>,
    /// 训练状态（`trained`，可为空，写入时序列化为 `null`）。
    pub trained: Option<bool>,
    /// 后端名（`backend`）。
    pub backend: String,
    /// `state` 原文（仅 `state_enabled` 时写入，有密钥则加密为 `state_enc`）。
    pub state: Option<String>,
    /// 可选策略回显（非空真值时写入 `policy`）。
    pub policy: Option<Value>,
}

impl AuditRecord {
    /// 构造基础记录（不含 `state`/`policy`）。
    pub fn new(
        decision_id: impl Into<String>,
        questions: IndexMap<String, String>,
        decisions: IndexMap<String, DecisionResult>,
        usage: Map<String, Value>,
        trained: Option<bool>,
        backend: impl Into<String>,
    ) -> Self {
        Self {
            decision_id: decision_id.into(),
            questions,
            decisions,
            usage,
            trained,
            backend: backend.into(),
            state: None,
            policy: None,
        }
    }

    /// 设置 `state` 原文。
    pub fn with_state(mut self, state: impl Into<String>) -> Self {
        self.state = Some(state.into());
        self
    }

    /// 设置 `policy` 回显（空对象/`null` 不写入）。
    pub fn with_policy(mut self, policy: Value) -> Self {
        self.policy = Some(policy);
        self
    }
}

#[derive(Debug, Default)]
struct Inner {
    appends: u64,
}

/// 线程安全决策审计日志（JSONL；`path=None` 由调用方以 `Option` 表达）。
///
/// 进程内并发由 `Mutex` 串行化；追加失败返回错误供调用方决定（`try_record`
/// 仅返回 bool，对应“追加失败仅告警不破坏响应”）。
#[derive(Debug)]
pub struct DecisionAuditLog {
    path: PathBuf,
    state_enabled: bool,
    keys: Vec<AuditKey>,
    ttl_hours: i64,
    max_events: usize,
    max_bytes: u64,
    inner: Mutex<Inner>,
}

impl DecisionAuditLog {
    /// 打开审计日志：创建父目录（0700）与文件（0600），按需加载密钥文件。
    ///
    /// `ttl_hours` / `max_events` / `max_bytes` 均至少为 1（与参考实现
    /// `max(1, ...)` 对齐）；`key_file` 非法（缺失/权限过宽/格式错）直接报错。
    pub fn new(
        path: impl AsRef<Path>,
        state_enabled: bool,
        key_file: Option<&Path>,
        ttl_hours: i64,
        max_events: usize,
        max_bytes: u64,
    ) -> Result<Self, GscDecisionError> {
        let keys = match key_file {
            Some(key_path) => parse_key_file(key_path)?,
            None => Vec::new(),
        };
        Self::build(
            path.as_ref().to_path_buf(),
            state_enabled,
            keys,
            ttl_hours,
            max_events,
            max_bytes,
        )
    }

    /// 用默认 TTL/上限（168h / 100000 事件 / 50MB）打开审计日志。
    pub fn with_defaults(
        path: impl AsRef<Path>,
        state_enabled: bool,
        key_file: Option<&Path>,
    ) -> Result<Self, GscDecisionError> {
        Self::new(
            path,
            state_enabled,
            key_file,
            AUDIT_TTL_HOURS_DEFAULT,
            AUDIT_MAX_EVENTS_DEFAULT,
            AUDIT_MAX_BYTES_DEFAULT,
        )
    }

    /// 直接以内存密钥列表打开审计日志（嵌入式调用，免密钥文件）。
    pub fn new_with_keys(
        path: impl AsRef<Path>,
        state_enabled: bool,
        keys: Vec<AuditKey>,
        ttl_hours: i64,
        max_events: usize,
        max_bytes: u64,
    ) -> Result<Self, GscDecisionError> {
        Self::build(
            path.as_ref().to_path_buf(),
            state_enabled,
            keys,
            ttl_hours,
            max_events,
            max_bytes,
        )
    }

    fn build(
        path: PathBuf,
        state_enabled: bool,
        keys: Vec<AuditKey>,
        ttl_hours: i64,
        max_events: usize,
        max_bytes: u64,
    ) -> Result<Self, GscDecisionError> {
        let log = Self {
            path,
            state_enabled,
            keys,
            ttl_hours: ttl_hours.max(1),
            max_events: max_events.max(1),
            max_bytes: max_bytes.max(1),
            inner: Mutex::new(Inner::default()),
        };
        log.ensure_path()?;
        Ok(log)
    }

    /// 日志文件路径。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 是否允许写 `state`（`DECISION_DECISION_LOG_STATE`）。
    pub fn state_enabled(&self) -> bool {
        self.state_enabled
    }

    /// 是否具备加密密钥（对应参考实现 `encrypts_state`）。
    pub fn encrypts_state(&self) -> bool {
        !self.keys.is_empty()
    }

    /// 当前密钥列表（首项为当前加密密钥）。
    pub fn keys(&self) -> &[AuditKey] {
        &self.keys
    }

    /// 当前密钥的 `key_id` 列表（首项为当前密钥）。
    pub fn key_ids(&self) -> Vec<String> {
        self.keys
            .iter()
            .map(|key| key.key_id().to_string())
            .collect()
    }

    /// TTL 小时数。
    pub fn ttl_hours(&self) -> i64 {
        self.ttl_hours
    }

    /// 最多保留事件数。
    pub fn max_events(&self) -> usize {
        self.max_events
    }

    /// 字节上限。
    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// 追加一条审计记录。
    ///
    /// 返回 `Ok(true)` 表示已写入；IO 失败返回错误（不吞错）。每
    /// [`COMPACT_EVERY`] 次追加或文件超过 `max_bytes` 时自动 `compact`。
    pub fn record(&self, record: &AuditRecord) -> Result<bool, GscDecisionError> {
        let entry = self.build_entry(record)?;
        self.append_entry(&entry)?;
        Ok(true)
    }

    /// “仅告警”封装：永不 panic，失败返回 `false`（不破坏调用方响应）。
    pub fn try_record(&self, record: &AuditRecord) -> bool {
        self.record(record).unwrap_or(false)
    }

    /// 读取单条记录（透明解密 `state_enc`；无密钥/解密失败则不含 `state`）。
    pub fn get(&self, decision_id: &str) -> Option<Value> {
        let _guard = self.inner.lock();
        for entry in self.read_entries() {
            if entry.get("decision_id").and_then(Value::as_str) == Some(decision_id) {
                return Some(self.decrypted(&entry));
            }
        }
        None
    }

    /// 单趟读取多条记录（反馈批量场景），按日志顺序返回已命中的 id。
    pub fn get_many<S: AsRef<str>>(&self, decision_ids: &[S]) -> IndexMap<String, Value> {
        let wanted: Vec<&str> = decision_ids.iter().map(AsRef::as_ref).collect();
        let mut out = IndexMap::new();
        let _guard = self.inner.lock();
        for entry in self.read_entries() {
            let Some(id) = entry.get("decision_id").and_then(Value::as_str) else {
                continue;
            };
            if wanted.contains(&id) {
                out.insert(id.to_string(), self.decrypted(&entry));
            }
        }
        out
    }

    /// 按 `decision_id` 删除记录并原子重写文件；未找到返回 `Ok(false)`。
    pub fn delete(&self, decision_id: &str) -> Result<bool, GscDecisionError> {
        let _guard = self.inner.lock();
        let entries = self.read_entries();
        let kept: Vec<Value> = entries
            .iter()
            .filter(|entry| entry.get("decision_id").and_then(Value::as_str) != Some(decision_id))
            .cloned()
            .collect();
        if kept.len() == entries.len() {
            return Ok(false);
        }
        self.rewrite(&kept)?;
        Ok(true)
    }

    /// 记录是否过期：`ts` 不可解析 / 缺失 / 早于 `now - ttl_hours` 均视为过期。
    pub fn is_expired(&self, entry: &Value) -> bool {
        let Some(ts) = entry_ts(entry) else {
            return true;
        };
        let cutoff = Utc::now() - ChronoDuration::hours(self.ttl_hours);
        ts < cutoff
    }

    /// 删除 TTL 之外的旧记录并裁剪到上限，返回删除的条数。
    pub fn prune(&self) -> Result<usize, GscDecisionError> {
        let _guard = self.inner.lock();
        let entries = self.read_entries();
        let cutoff = Utc::now() - ChronoDuration::hours(self.ttl_hours);
        let fresh: Vec<Value> = entries
            .iter()
            .filter(|entry| entry_ts(entry).map(|ts| ts >= cutoff).unwrap_or(false))
            .cloned()
            .collect();
        let kept = self.bounded(&fresh, self.max_bytes);
        if kept.len() != entries.len() {
            self.rewrite(&kept)?;
        }
        Ok(entries.len().saturating_sub(kept.len()))
    }

    /// 立即压缩：按 TTL 裁剪并把字节数收紧到 `max_bytes / 2`（滞回，避免下一次
    /// 追加立刻再次触发重写），同时应用 `max_events` 上限；原子重写。
    pub fn compact(&self) -> Result<(), GscDecisionError> {
        let _guard = self.inner.lock();
        self.compact_locked()
    }

    fn compact_locked(&self) -> Result<(), GscDecisionError> {
        let entries = self.read_entries();
        let cutoff = Utc::now() - ChronoDuration::hours(self.ttl_hours);
        let fresh: Vec<Value> = entries
            .iter()
            .filter(|entry| entry_ts(entry).map(|ts| ts >= cutoff).unwrap_or(false))
            .cloned()
            .collect();
        let cap = (self.max_bytes / 2).max(1);
        let kept = self.bounded(&fresh, cap);
        self.rewrite(&kept)
    }

    fn build_entry(&self, record: &AuditRecord) -> Result<Value, GscDecisionError> {
        let mut entry = Map::new();
        entry.insert("v".to_string(), Value::from(ENTRY_VERSION));
        entry.insert(
            "decision_id".to_string(),
            Value::String(record.decision_id.clone()),
        );
        entry.insert("ts".to_string(), Value::String(format_ts(Utc::now())));
        let mut questions = Map::new();
        for (name, kind) in &record.questions {
            questions.insert(name.clone(), Value::String(kind.clone()));
        }
        entry.insert("questions".to_string(), Value::Object(questions));
        let mut decisions = Map::new();
        for (name, decision) in &record.decisions {
            decisions.insert(name.clone(), decision_to_record(decision));
        }
        entry.insert("decisions".to_string(), Value::Object(decisions));
        entry.insert("usage".to_string(), Value::Object(record.usage.clone()));
        entry.insert(
            "trained".to_string(),
            record.trained.map(Value::Bool).unwrap_or(Value::Null),
        );
        entry.insert("backend".to_string(), Value::String(record.backend.clone()));
        if self.state_enabled {
            if let Some(state) = &record.state {
                if self.keys.is_empty() {
                    entry.insert("state".to_string(), Value::String(state.clone()));
                } else {
                    let envelope = encrypt_state(&self.keys[0], &record.decision_id, state)?;
                    entry.insert("state_enc".to_string(), envelope);
                }
            }
        }
        if let Some(policy) = &record.policy {
            if python_truthy(policy) {
                entry.insert("policy".to_string(), policy.clone());
            }
        }
        Ok(Value::Object(entry))
    }

    fn append_entry(&self, entry: &Value) -> Result<(), GscDecisionError> {
        let line = format!("{}\n", python_json_dumps(entry));
        let mut inner = self.inner.lock();
        self.ensure_path()?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|error| io_error("append", &self.path, &error))?;
        file.write_all(line.as_bytes())
            .map_err(|error| io_error("append", &self.path, &error))?;
        drop(file);
        inner.appends += 1;
        let too_big = fs::metadata(&self.path)
            .map(|metadata| metadata.len() > self.max_bytes)
            .unwrap_or(false);
        if inner.appends.is_multiple_of(COMPACT_EVERY) || too_big {
            self.compact_locked()?;
        }
        Ok(())
    }

    fn ensure_path(&self) -> Result<(), GscDecisionError> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).map_err(|error| io_error("mkdir", parent, &error))?;
                restrict_permissions(parent, 0o700);
            }
        }
        if !self.path.exists() {
            create_file_0600(&self.path).map_err(|error| io_error("create", &self.path, &error))?;
        }
        if fs::metadata(&self.path)
            .map(|meta| meta.is_file())
            .unwrap_or(false)
        {
            restrict_permissions(&self.path, 0o600);
        }
        Ok(())
    }

    fn read_entries(&self) -> Vec<Value> {
        if !self.path.exists() {
            return Vec::new();
        }
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(_) => return Vec::new(),
        };
        let mut entries = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Ok(entry) = serde_json::from_str::<Value>(line) {
                if entry.is_object() {
                    entries.push(entry);
                }
            }
        }
        entries
    }

    fn decrypted(&self, entry: &Value) -> Value {
        let Some(mut map) = entry.as_object().cloned() else {
            return entry.clone();
        };
        let Some(envelope) = map.remove("state_enc") else {
            return Value::Object(map);
        };
        if self.keys.is_empty() {
            return Value::Object(map);
        }
        let decision_id = map
            .get("decision_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if let Some(state) = decrypt_state(&self.keys, &decision_id, &envelope) {
            map.insert("state".to_string(), Value::String(state));
        }
        Value::Object(map)
    }

    fn bounded(&self, entries: &[Value], cap_bytes: u64) -> Vec<Value> {
        let start = entries.len().saturating_sub(self.max_events);
        let window = &entries[start..];
        let cap = cap_bytes.max(1);
        let mut kept_reversed: Vec<Value> = Vec::new();
        let mut total: u64 = 0;
        for entry in window.iter().rev() {
            let size = python_json_dumps(entry).len() as u64 + 1;
            if total + size > cap {
                break;
            }
            kept_reversed.push(entry.clone());
            total += size;
        }
        kept_reversed.reverse();
        kept_reversed
    }

    fn rewrite(&self, entries: &[Value]) -> Result<(), GscDecisionError> {
        let file_name = self
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("decision-log.jsonl")
            .to_string();
        let tmp = self
            .path
            .with_file_name(format!("{file_name}.{}.tmp", Uuid::new_v4()));
        let write_result = (|| -> std::io::Result<()> {
            let mut content = String::new();
            for entry in entries {
                content.push_str(&python_json_dumps(entry));
                content.push('\n');
            }
            #[cfg(unix)]
            let file = {
                use std::os::unix::fs::OpenOptionsExt as _;
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&tmp)?
            };
            #[cfg(not(unix))]
            let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            let mut file = file;
            file.write_all(content.as_bytes())?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&tmp);
            return Err(io_error("rewrite", &self.path, &error));
        }
        if let Err(error) = fs::rename(&tmp, &self.path) {
            let _ = fs::remove_file(&tmp);
            return Err(io_error("rewrite", &self.path, &error));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::NoulResult;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let unique = COUNTER.fetch_add(1, AtomicOrdering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "gsc-decision-store2-{tag}-{}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_key_file(path: &Path, lines: &[String]) {
        let mut content = String::new();
        for line in lines {
            content.push_str(line);
            content.push('\n');
        }
        std::fs::write(path, content).expect("write key file");
        restrict_permissions(path, 0o600);
    }

    fn key(byte: u8) -> AuditKey {
        AuditKey::new([byte; KEY_BYTES])
    }

    fn sample_record(id: &str, state: Option<&str>) -> AuditRecord {
        let mut questions = IndexMap::new();
        questions.insert("q".to_string(), "noul".to_string());
        let mut decisions = IndexMap::new();
        decisions.insert(
            "q".to_string(),
            DecisionResult::Noul(NoulResult::new(0.8).expect("valid noul")),
        );
        let mut usage = Map::new();
        usage.insert("route".to_string(), Value::String("local".to_string()));
        let mut record = AuditRecord::new(id, questions, decisions, usage, Some(true), "local");
        if let Some(state) = state {
            record.state = Some(state.to_string());
        }
        record
    }

    fn line_count(path: &Path) -> usize {
        std::fs::read_to_string(path)
            .expect("read log")
            .lines()
            .filter(|line| !line.trim().is_empty())
            .count()
    }

    #[test]
    fn key_id_is_sha256_prefix_and_parse_line_supports_hex_and_base64() {
        let raw = [0xabu8; KEY_BYTES];
        let expected = hex::encode(&Sha256::digest(raw)[..8]);
        let parsed = AuditKey::new(raw);
        assert_eq!(parsed.key_id(), expected);
        assert_eq!(parsed.key_id().len(), 16);
        let from_hex = AuditKey::parse_line(&hex::encode(raw), "test").expect("hex key parses");
        assert_eq!(from_hex, parsed);
        let from_b64 = AuditKey::parse_line(&STANDARD.encode(raw), "test").expect("b64 key");
        assert_eq!(from_b64, parsed);
        let error = AuditKey::parse_line("too-short", "test").expect_err("short rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert!(error
            .message
            .contains("test: each key line must be 32 bytes"));
    }

    #[test]
    fn encrypt_decrypt_roundtrip() {
        let audit_key = key(7);
        let envelope = encrypt_state(&audit_key, "dec-1", "secret state").expect("encrypt");
        assert_eq!(envelope["v"], 1);
        assert_eq!(envelope["alg"], "AES-256-GCM");
        assert_eq!(envelope["key_id"], audit_key.key_id());
        let nonce = STANDARD
            .decode(envelope["nonce"].as_str().expect("nonce"))
            .expect("nonce b64");
        assert_eq!(nonce.len(), NONCE_BYTES);
        assert!(envelope["ct"].as_str().is_some());
        let keys = vec![audit_key];
        assert_eq!(
            decrypt_state(&keys, "dec-1", &envelope).as_deref(),
            Some("secret state")
        );
    }

    #[test]
    fn encrypt_uses_fresh_nonce_each_time() {
        let audit_key = key(9);
        let first = encrypt_state(&audit_key, "dec-1", "same").expect("encrypt");
        let second = encrypt_state(&audit_key, "dec-1", "same").expect("encrypt");
        assert_ne!(first["nonce"], second["nonce"]);
        assert_ne!(first["ct"], second["ct"]);
        let keys = vec![audit_key];
        assert_eq!(
            decrypt_state(&keys, "dec-1", &first).as_deref(),
            Some("same")
        );
        assert_eq!(
            decrypt_state(&keys, "dec-1", &second).as_deref(),
            Some("same")
        );
    }

    #[test]
    fn decrypt_rejects_wrong_decision_id_and_tampering() {
        let audit_key = key(11);
        let envelope = encrypt_state(&audit_key, "dec-1", "bound state").expect("encrypt");
        let keys = vec![audit_key];
        assert!(decrypt_state(&keys, "dec-2", &envelope).is_none());
        let mut tampered = envelope.clone();
        let ct = tampered["ct"].as_str().expect("ct").to_string();
        let mut raw = STANDARD.decode(ct).expect("decode ct");
        raw[0] ^= 0x01;
        tampered["ct"] = Value::String(STANDARD.encode(raw));
        assert!(decrypt_state(&keys, "dec-1", &tampered).is_none());
        assert!(decrypt_state(&keys, "dec-1", &json!({"nonce": "bad", "ct": "x"})).is_none());
        assert!(decrypt_state(&keys, "dec-1", &json!([1, 2, 3])).is_none());
    }

    #[test]
    fn rotated_keys_choose_by_key_id() {
        let old_key = key(1);
        let new_key = key(2);
        let envelope_old = encrypt_state(&old_key, "dec-1", "old state").expect("encrypt old");
        let envelope_new = encrypt_state(&new_key, "dec-2", "new state").expect("encrypt new");
        let ring = vec![new_key.clone(), old_key.clone()];
        assert_eq!(
            decrypt_state(&ring, "dec-1", &envelope_old).as_deref(),
            Some("old state")
        );
        assert_eq!(
            decrypt_state(&ring, "dec-2", &envelope_new).as_deref(),
            Some("new state")
        );
        // 只带新密钥读旧密文：key_id 不匹配，不尝试。
        assert!(decrypt_state(std::slice::from_ref(&new_key), "dec-1", &envelope_old).is_none());
        // 未知 key_id：任何密钥都不解。
        let mut unknown = envelope_old.clone();
        unknown["key_id"] = Value::String("deadbeefdeadbeef".to_string());
        assert!(decrypt_state(&ring, "dec-1", &unknown).is_none());
        assert_ne!(old_key.key_id(), new_key.key_id());
    }

    #[test]
    fn decrypt_without_key_id_tries_every_key() {
        let old_key = key(3);
        let new_key = key(4);
        let envelope = encrypt_state(&old_key, "dec-1", "state").expect("encrypt");
        let mut stripped = envelope.clone();
        stripped
            .as_object_mut()
            .expect("envelope object")
            .remove("key_id");
        let ring = vec![new_key, old_key];
        assert_eq!(
            decrypt_state(&ring, "dec-1", &stripped).as_deref(),
            Some("state")
        );
        assert!(decrypt_state(&[key(5)], "dec-1", &stripped).is_none());
    }

    #[test]
    fn parse_key_file_reads_hex_base64_comments_in_order() {
        let dir = TempDir::new("audit-keyfile");
        let path = dir.path().join("keys.txt");
        let first = key(0x11);
        let second = key(0x22);
        write_key_file(
            &path,
            &[
                "# current key".to_string(),
                String::new(),
                hex::encode([0x11u8; KEY_BYTES]),
                format!("  {}  ", STANDARD.encode([0x22u8; KEY_BYTES])),
                "# rotated".to_string(),
            ],
        );
        let keys = parse_key_file(&path).expect("parse key file");
        assert_eq!(keys, vec![first, second]);
    }

    #[cfg(unix)]
    #[test]
    fn parse_key_file_rejects_group_readable_file() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = TempDir::new("audit-keyfile-perm");
        let path = dir.path().join("keys.txt");
        write_key_file(&path, &[hex::encode([0x33u8; KEY_BYTES])]);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).expect("chmod 644");
        let error = parse_key_file(&path).expect_err("group readable rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert!(error.message.contains("group/world accessible"));
    }

    #[test]
    fn parse_key_file_rejects_invalid_lines_and_missing_file() {
        let dir = TempDir::new("audit-keyfile-bad");
        let missing = dir.path().join("missing.txt");
        let error = parse_key_file(&missing).expect_err("missing rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        let bad = dir.path().join("bad.txt");
        write_key_file(&bad, &["not-a-key".to_string()]);
        let error = parse_key_file(&bad).expect_err("bad line rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        let empty = dir.path().join("empty.txt");
        write_key_file(&empty, &["# only comments".to_string(), String::new()]);
        let error = parse_key_file(&empty).expect_err("no keys rejected");
        assert!(error.message.contains("has no keys"));
    }

    #[test]
    fn record_omits_state_when_disabled_and_plaintext_when_enabled() {
        let dir = TempDir::new("audit-state-flag");
        let disabled_path = dir.path().join("disabled.jsonl");
        let disabled = DecisionAuditLog::new(&disabled_path, false, None, 168, 100, 1_000_000)
            .expect("disabled log");
        assert!(disabled
            .record(&sample_record("dec-1", Some("secret-state")))
            .expect("record"));
        let raw = std::fs::read_to_string(&disabled_path).expect("read log");
        assert!(!raw.contains("secret-state"));
        assert!(!raw.contains("\"state\""));
        let entry = disabled.get("dec-1").expect("entry");
        assert!(entry.get("state").is_none());

        let plain_path = dir.path().join("plain.jsonl");
        let plain =
            DecisionAuditLog::new(&plain_path, true, None, 168, 100, 1_000_000).expect("plain log");
        assert!(!plain.encrypts_state());
        assert!(plain
            .record(&sample_record("dec-2", Some("secret-state")))
            .expect("record"));
        let raw = std::fs::read_to_string(&plain_path).expect("read log");
        assert!(raw.contains("secret-state"));
        let entry = plain.get("dec-2").expect("entry");
        assert_eq!(entry["state"], "secret-state");
        assert!(entry.get("state_enc").is_none());
    }

    #[test]
    fn record_encrypts_state_when_keys_given() {
        let dir = TempDir::new("audit-encrypt");
        let key_path = dir.path().join("keys.txt");
        write_key_file(
            &key_path,
            &[
                hex::encode([0x44u8; KEY_BYTES]),
                hex::encode([0x55u8; KEY_BYTES]),
            ],
        );
        let log_path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&log_path, true, Some(&key_path), 168, 100, 1_000_000)
            .expect("log");
        assert!(log.encrypts_state());
        assert_eq!(log.keys().len(), 2);
        assert_eq!(log.key_ids()[0], key(0x44).key_id());
        assert!(log
            .record(&sample_record("dec-1", Some("very-secret-state")))
            .expect("record"));
        let raw = std::fs::read_to_string(&log_path).expect("read log");
        assert!(!raw.contains("very-secret-state"));
        assert!(raw.contains("\"state_enc\""));
        assert!(raw.contains(key(0x44).key_id()));
        let entry = log.get("dec-1").expect("entry");
        assert_eq!(entry["state"], "very-secret-state");
        assert!(entry.get("state_enc").is_none());
    }

    #[test]
    fn state_enc_with_unknown_key_is_omitted_on_read() {
        let dir = TempDir::new("audit-unknown-key");
        let log_path = dir.path().join("audit.jsonl");
        {
            let log = DecisionAuditLog::new_with_keys(
                &log_path,
                true,
                vec![key(0x66)],
                168,
                100,
                1_000_000,
            )
            .expect("log");
            assert!(log
                .record(&sample_record("dec-1", Some("hidden")))
                .expect("record"));
        }
        let other =
            DecisionAuditLog::new_with_keys(&log_path, true, vec![key(0x77)], 168, 100, 1_000_000)
                .expect("other log");
        let entry = other.get("dec-1").expect("entry");
        assert!(entry.get("state").is_none());
        assert!(entry.get("state_enc").is_none());
        assert_eq!(entry["decision_id"], "dec-1");
        assert_eq!(entry["backend"], "local");
        // 无密钥日志读加密记录同样返回不含 state 的记录。
        let keyless =
            DecisionAuditLog::new(&log_path, true, None, 168, 100, 1_000_000).expect("keyless");
        let entry = keyless.get("dec-1").expect("entry");
        assert!(entry.get("state").is_none());
        assert!(entry.get("state_enc").is_none());
    }

    #[test]
    fn record_entry_fields_ts_and_policy() {
        let dir = TempDir::new("audit-fields");
        let path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000).expect("log");
        assert!(log.record(&sample_record("dec-1", None)).expect("record"));
        let entry = log.get("dec-1").expect("entry");
        assert_eq!(entry["v"], 1);
        assert_eq!(entry["decision_id"], "dec-1");
        let ts = entry["ts"].as_str().expect("ts string");
        assert_eq!(ts.len(), 20);
        assert!(ts.ends_with('Z'));
        assert!(DateTime::parse_from_rfc3339(ts).is_ok());
        assert_eq!(entry["questions"], json!({"q": "noul"}));
        assert_eq!(entry["decisions"]["q"]["type"], "noul");
        assert_eq!(entry["decisions"]["q"]["noul"], 0.8);
        assert_eq!(entry["usage"], json!({"route": "local"}));
        assert_eq!(entry["trained"], true);
        assert_eq!(entry["backend"], "local");
        assert!(entry.get("policy").is_none());

        let mut record = sample_record("dec-2", None);
        record.trained = None;
        record.policy = Some(json!({}));
        assert!(log.record(&record).expect("record without trained"));
        let entry = log.get("dec-2").expect("entry");
        assert!(entry.get("trained").is_some());
        assert!(entry["trained"].is_null());
        assert!(entry.get("policy").is_none());

        let mut record = sample_record("dec-3", None);
        record.policy = Some(json!({"mode": "abstain"}));
        assert!(log.record(&record).expect("record with policy"));
        let entry = log.get("dec-3").expect("entry");
        assert_eq!(entry["policy"]["mode"], "abstain");
    }

    #[test]
    fn get_and_get_many_return_matching_entries() {
        let dir = TempDir::new("audit-get");
        let path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000).expect("log");
        for id in ["dec-1", "dec-2", "dec-3"] {
            assert!(log.record(&sample_record(id, None)).expect("record"));
        }
        assert!(log.get("missing").is_none());
        let many = log.get_many(&["dec-1", "dec-3", "missing"]);
        assert_eq!(many.len(), 2);
        assert!(many.contains_key("dec-1"));
        assert!(many.contains_key("dec-3"));
        assert!(!many.contains_key("missing"));
        let ids: Vec<&String> = many.keys().collect();
        assert_eq!(ids, vec!["dec-1", "dec-3"]);
        let none = log.get_many::<String>(&[]);
        assert!(none.is_empty());
    }

    #[test]
    fn delete_removes_entry_and_returns_bool() {
        let dir = TempDir::new("audit-delete");
        let path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000).expect("log");
        assert!(log.record(&sample_record("dec-1", None)).expect("record"));
        assert!(log.record(&sample_record("dec-2", None)).expect("record"));
        assert!(log.delete("dec-1").expect("delete existing"));
        assert!(log.get("dec-1").is_none());
        assert!(log.get("dec-2").is_some());
        assert!(!log.delete("dec-1").expect("delete missing"));
        assert!(!log.delete("never").expect("delete never"));
        assert_eq!(line_count(&path), 1);
    }

    #[test]
    fn is_expired_uses_ttl_and_unparseable_is_expired() {
        let dir = TempDir::new("audit-expire");
        let path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000).expect("log");
        let now = format_ts(Utc::now());
        let old = format_ts(Utc::now() - ChronoDuration::hours(200));
        let fresh = format_ts(Utc::now() - ChronoDuration::hours(100));
        assert!(!log.is_expired(&json!({"ts": now})));
        assert!(!log.is_expired(&json!({"ts": fresh})));
        assert!(log.is_expired(&json!({"ts": old})));
        assert!(log.is_expired(&json!({"ts": "not-a-timestamp"})));
        assert!(log.is_expired(&json!({"ts": 123})));
        assert!(log.is_expired(&json!({})));
        let short =
            DecisionAuditLog::new(&path, false, None, 1, 100, 1_000_000).expect("short ttl");
        let two_hours_ago = format_ts(Utc::now() - ChronoDuration::hours(2));
        assert!(short.is_expired(&json!({"ts": two_hours_ago})));
    }

    #[test]
    fn prune_removes_expired_entries() {
        let dir = TempDir::new("audit-prune");
        let path = dir.path().join("audit.jsonl");
        let old_ts = format_ts(Utc::now() - ChronoDuration::hours(200));
        let fresh_ts = format_ts(Utc::now());
        let old_line = python_json_dumps(&json!({
            "v": 1,
            "decision_id": "old",
            "ts": old_ts,
        }));
        let fresh_a = python_json_dumps(&json!({
            "v": 1,
            "decision_id": "fresh-a",
            "ts": fresh_ts,
        }));
        let fresh_b = python_json_dumps(&json!({
            "v": 1,
            "decision_id": "fresh-b",
            "ts": fresh_ts,
        }));
        std::fs::write(&path, format!("{old_line}\n{fresh_a}\n{fresh_b}\n")).expect("write");
        restrict_permissions(&path, 0o600);
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000).expect("log");
        let removed = log.prune().expect("prune");
        assert_eq!(removed, 1);
        assert!(log.get("old").is_none());
        assert!(log.get("fresh-a").is_some());
        assert!(log.get("fresh-b").is_some());
        assert_eq!(line_count(&path), 2);
        assert_eq!(log.prune().expect("second prune"), 0);
    }

    #[test]
    fn compact_enforces_max_events() {
        let dir = TempDir::new("audit-compact-events");
        let path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 2, 1_000_000).expect("log");
        for id in ["d1", "d2", "d3", "d4"] {
            assert!(log.record(&sample_record(id, None)).expect("record"));
        }
        assert_eq!(line_count(&path), 4);
        log.compact().expect("compact");
        assert_eq!(line_count(&path), 2);
        assert!(log.get("d1").is_none());
        assert!(log.get("d2").is_none());
        assert!(log.get("d3").is_some());
        assert!(log.get("d4").is_some());
    }

    #[test]
    fn compact_after_1000_appends_trims_to_max_events() {
        let dir = TempDir::new("audit-compact-auto");
        let path = dir.path().join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 5, 100_000_000).expect("log");
        for index in 0..COMPACT_EVERY {
            let record = sample_record(&format!("d{index}"), None);
            assert!(log.record(&record).expect("record"));
        }
        assert_eq!(line_count(&path), 5);
        assert!(log.get("d994").is_none());
        assert!(log.get("d995").is_some());
        assert!(log.get("d999").is_some());
    }

    #[test]
    fn size_overflow_triggers_compact_below_max_bytes() {
        let dir = TempDir::new("audit-compact-size");
        let path = dir.path().join("audit.jsonl");
        let max_bytes = 600u64;
        let log = DecisionAuditLog::new(&path, true, None, 168, 100, max_bytes).expect("log");
        let state = "s".repeat(260);
        // 对齐参考实现 `test_max_bytes_compacts`：每次追加后文件大小恒 ≤ max_bytes。
        for index in 0..10 {
            let record = sample_record(&format!("d{index}"), Some(&state));
            assert!(log.record(&record).expect("record"));
            let size = std::fs::metadata(&path).expect("metadata").len();
            assert!(size <= max_bytes, "size {size} should be <= {max_bytes}");
        }
        // 参考实现 `_compact_locked` 以 `max_bytes/2` 为上限，单条记录超过上限时
        // 裁剪结果为空；这里只断言大小上限与追加不失败（对齐参考测试断言）。
    }

    #[cfg(unix)]
    #[test]
    fn directory_0700_and_file_0600_permissions() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = TempDir::new("audit-perms");
        let nested = dir.path().join("audit");
        let path = nested.join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000).expect("log");
        let dir_mode = std::fs::metadata(&nested)
            .expect("dir meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);
        let file_mode = std::fs::metadata(&path)
            .expect("file meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);
        assert!(log.record(&sample_record("d1", None)).expect("record"));
        let file_mode = std::fs::metadata(&path)
            .expect("file meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);
    }

    #[test]
    fn try_record_returns_false_when_append_fails() {
        let dir = TempDir::new("audit-try");
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, "file, not a directory").expect("write blocker");
        let path = blocker.join("audit.jsonl");
        let log = DecisionAuditLog::new(&path, false, None, 168, 100, 1_000_000)
            .expect_err("dir below a file rejected");
        assert!(matches!(
            log.code,
            ErrorCode::RequestInvalid | ErrorCode::Internal
        ));
        // 构造成功后路径被占用时的追加失败：用已存在的普通文件路径作为日志文件。
        let valid_path = dir.path().join("audit.jsonl");
        let log =
            DecisionAuditLog::new(&valid_path, false, None, 168, 100, 1_000_000).expect("log");
        log.ensure_path().expect("writable");
        assert!(log.try_record(&sample_record("d1", None)));
        // 删除日志文件并替换为目录，后续追加失败且 try_record 返回 false。
        std::fs::remove_file(&valid_path).expect("remove");
        std::fs::create_dir(&valid_path).expect("replace with dir");
        let failing =
            DecisionAuditLog::new_with_keys(&valid_path, false, Vec::new(), 168, 100, 1_000_000);
        // 目录存在但非普通文件时不能再被当作 JSONL 文件写入；应显式报错或追加失败。
        if let Ok(failing) = failing {
            assert!(!failing.try_record(&sample_record("d2", None)));
        }
    }

    #[test]
    fn truncated_record_defaults_and_builder_helpers() {
        let record = AuditRecord::default();
        assert!(record.state.is_none());
        assert!(record.policy.is_none());
        let record = sample_record("d1", None)
            .with_state("s")
            .with_policy(json!({"a": 1}));
        assert_eq!(record.state.as_deref(), Some("s"));
        assert_eq!(record.policy, Some(json!({"a": 1})));
    }
}
