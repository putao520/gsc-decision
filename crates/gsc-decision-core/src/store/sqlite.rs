//! SQLite 反馈日志后端（M10）。
//!
//! 契约锚：REQ-STORE-SQLITE-2。行为真源：`src/feedback_store.py::SQLiteFeedbackStore`。
//!
//! 与参考实现逐字对齐的要点：
//! - 建表 SQL 逐字（`id`/`v`/`kind`/`record`/`dedup_key TEXT NOT NULL UNIQUE`/
//!   `created_at`），`PRAGMA user_version = 1`；
//! - 可写连接启用 `journal_mode=WAL` + `synchronous=FULL` + `busy_timeout=5000`，
//!   非 WAL（例如网络文件系统）启动失败；数据库 schema 版本高于代码版本启动失败；
//! - 文件以 0600 创建并收紧 `-wal`/`-shm` 权限；
//! - `append`：整批先经 `check_record` 校验，单事务 `BEGIN IMMEDIATE`；每记录
//!   `payload = json.dumps(sort_keys=True, ensure_ascii=False)`（[`python_json_dumps`]），
//!   `dedup_key = sha256(payload)` hex，`INSERT OR IGNORE` 去重，
//!   `DELETE FROM feedback WHERE id NOT IN (SELECT id ... ORDER BY id DESC LIMIT ?)`
//!   做保留期裁剪，`COMMIT`；错误 `ROLLBACK` 并上抛；锁冲突映射
//!   [`ErrorCode::FeedbackStoreBusy`]；
//! - `load`/`stats` 读取 `v = 1` 的有效记录（跳过坏 JSON 与异版本行），
//!   内存缓存按 `_last_id` 增量刷新（多进程/多实例共享同一文件）；
//! - `read_only` 实例拒绝 `append`（`RequestInvalid`）。
//!
//! 本模块由 `store/mod.rs` 以 `#[cfg(feature = "sqlite")]` 门控，文件内不写
//! `#![cfg]`。

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::{Mutex, RwLock};
use rusqlite::{params, Connection, OpenFlags};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::error::{ErrorCode, GscDecisionError};
use crate::question::python_json_dumps;
use crate::store::feedback::{
    check_record, group_records, FeedbackStore, KINDS, RECORDS_LIMIT, RECORD_VERSION,
    SQLITE_SCHEMA_VERSION,
};

/// 建表 SQL（逐字照 `SQLITE_SCHEMA`；含 `dedup_key TEXT NOT NULL UNIQUE`）。
pub const SQLITE_SCHEMA: &str = "\nCREATE TABLE IF NOT EXISTS feedback (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    v INTEGER NOT NULL,\n    kind TEXT NOT NULL,\n    record TEXT NOT NULL,\n    dedup_key TEXT NOT NULL UNIQUE,\n    created_at REAL NOT NULL\n);\n";

/// `PRAGMA busy_timeout` 毫秒数（参考实现固定 5000ms）。
pub const BUSY_TIMEOUT_MS: u64 = 5000;

fn invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn sqlite_error(action: &str, path: &Path, error: rusqlite::Error) -> GscDecisionError {
    let busy = match &error {
        rusqlite::Error::SqliteFailure(code, _) => matches!(
            code.code,
            rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
        ),
        _ => false,
    } || error.to_string().to_ascii_lowercase().contains("locked");
    let code = if busy {
        ErrorCode::FeedbackStoreBusy
    } else {
        ErrorCode::RequestInvalid
    };
    GscDecisionError::new(
        code,
        format!(
            "feedback sqlite {action} failed for {}: {error}",
            path.display()
        ),
    )
}

fn is_missing_table(error: &rusqlite::Error) -> bool {
    error
        .to_string()
        .to_ascii_lowercase()
        .contains("no such table")
}

/// Python `Path(path).expanduser()` 的最小等价：展开前导 `~`。
fn expand_user(path: PathBuf) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path;
    };
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
        return path;
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path
}

#[cfg(unix)]
fn create_file_0600(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new()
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
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map(|_| ())
}

fn sha256_hex(payload: &str) -> String {
    let digest = Sha256::digest(payload.as_bytes());
    hex::encode(&digest[..])
}

fn unix_now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

fn version_matches(value: Option<&Value>, expected: i64) -> bool {
    match value {
        Some(Value::Number(number)) => {
            number.as_i64() == Some(expected) || number.as_f64() == Some(expected as f64)
        }
        _ => false,
    }
}

/// 有效记录（`v == 1` 且 `kind ∈ KINDS`）返回其 `kind`，否则 `None`。
fn valid_kind(record: &Value) -> Option<String> {
    let map = record.as_object()?;
    if !version_matches(map.get("v"), RECORD_VERSION) {
        return None;
    }
    let kind = map.get("kind")?.as_str()?;
    if KINDS.contains(&kind) {
        Some(kind.to_string())
    } else {
        None
    }
}

fn decode_rows(rows: &[(i64, String)]) -> (Vec<Value>, usize) {
    let mut records = Vec::new();
    let mut skipped = 0usize;
    for (_, payload) in rows {
        match serde_json::from_str::<Value>(payload) {
            Ok(record) => {
                if valid_kind(&record).is_some() {
                    records.push(record);
                } else {
                    skipped += 1;
                }
            }
            Err(_) => skipped += 1,
        }
    }
    (records, skipped)
}

fn trim_cache(cache: &mut Vec<Value>, limit: usize) {
    if cache.len() > limit {
        let overflow = cache.len() - limit;
        cache.drain(..overflow);
    }
}

fn filter_records(records: Vec<Value>, kind: &str) -> Vec<Value> {
    if kind.is_empty() {
        records
    } else {
        group_records(&records, kind)
    }
}

fn open_connection(path: &Path, read_only: bool) -> Result<Connection, GscDecisionError> {
    let connection = if read_only {
        Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
    } else {
        Connection::open(path)
    }
    .map_err(|error| sqlite_error("open", path, error))?;
    connection
        .busy_timeout(Duration::from_millis(BUSY_TIMEOUT_MS))
        .map_err(|error| sqlite_error("busy_timeout", path, error))?;
    if !read_only {
        connection
            .execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;")
            .map_err(|error| sqlite_error("pragma", path, error))?;
        let mode: String = connection
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .map_err(|error| sqlite_error("pragma", path, error))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(invalid(format!(
                "SQLite did not enable WAL for {} (mode {mode:?}); the journal is not supported on network file systems",
                path.display()
            )));
        }
    }
    Ok(connection)
}

fn initialize_schema(
    connection: &Connection,
    path: &Path,
    read_only: bool,
) -> Result<(), GscDecisionError> {
    let version: i64 = connection
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(|error| sqlite_error("pragma", path, error))?;
    if version > SQLITE_SCHEMA_VERSION {
        return Err(invalid(format!(
            "feedback sqlite schema is newer than the code: {version} > {SQLITE_SCHEMA_VERSION}"
        )));
    }
    if !read_only {
        connection
            .execute_batch(SQLITE_SCHEMA)
            .map_err(|error| sqlite_error("schema", path, error))?;
        if version < SQLITE_SCHEMA_VERSION {
            connection
                .execute_batch(&format!("PRAGMA user_version = {SQLITE_SCHEMA_VERSION}"))
                .map_err(|error| sqlite_error("pragma", path, error))?;
        }
    }
    Ok(())
}

fn query_rows<P: rusqlite::Params>(
    connection: &Connection,
    path: &Path,
    sql: &str,
    params: P,
) -> Result<Vec<(i64, String)>, GscDecisionError> {
    let mut statement = match connection.prepare(sql) {
        Ok(statement) => statement,
        Err(error) if is_missing_table(&error) => return Ok(Vec::new()),
        Err(error) => return Err(sqlite_error("query", path, error)),
    };
    let mut rows = match statement.query(params) {
        Ok(rows) => rows,
        Err(error) if is_missing_table(&error) => return Ok(Vec::new()),
        Err(error) => return Err(sqlite_error("query", path, error)),
    };
    let mut out = Vec::new();
    loop {
        match rows.next() {
            Ok(Some(row)) => {
                let id: i64 = row
                    .get(0)
                    .map_err(|error| sqlite_error("query", path, error))?;
                let record: String = row
                    .get(1)
                    .map_err(|error| sqlite_error("query", path, error))?;
                out.push((id, record));
            }
            Ok(None) => break,
            Err(error) if is_missing_table(&error) => return Ok(Vec::new()),
            Err(error) => return Err(sqlite_error("query", path, error)),
        }
    }
    Ok(out)
}

/// SQLite 反馈日志：WAL、内容去重（`dedup_key = sha256(payload)`）与保留期裁剪。
///
/// 多个进程可共享同一文件（WAL 允许并发读 + 单写者，`busy_timeout` 等待锁）；
/// 进程内由 `Mutex<Connection>` 串行化访问。
#[derive(Debug)]
pub struct SqliteFeedbackStore {
    path: PathBuf,
    limit: usize,
    conn: Mutex<Connection>,
    last_id: AtomicI64,
    cache: RwLock<Vec<Value>>,
    read_only: bool,
    loaded: AtomicBool,
    written: AtomicUsize,
}

impl SqliteFeedbackStore {
    /// 打开/初始化 SQLite 反馈日志。
    ///
    /// - `limit < 1`、路径为目录、只读实例指向不存在文件、schema 版本过新、
    ///   非 WAL 文件系统均为启动期错误；
    /// - 可写实例创建父目录、以 0600 预建文件并收紧 `-wal`/`-shm` 权限；
    /// - 只读实例不建表、不写文件，仅校验 `user_version`。
    pub fn new(
        path: impl AsRef<Path>,
        limit: usize,
        read_only: bool,
    ) -> Result<Self, GscDecisionError> {
        let path = expand_user(path.as_ref().to_path_buf());
        if limit < 1 {
            return Err(invalid(format!("limit must be >= 1, got {limit}")));
        }
        if path.is_dir() {
            return Err(invalid(format!(
                "feedback sqlite path is a directory: {}",
                path.display()
            )));
        }
        if read_only {
            if !path.is_file() {
                return Err(invalid(format!(
                    "feedback sqlite store does not exist: {}",
                    path.display()
                )));
            }
        } else {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|error| {
                        GscDecisionError::new(
                            ErrorCode::RequestInvalid,
                            format!(
                                "feedback sqlite mkdir failed for {}: {error}",
                                parent.display()
                            ),
                        )
                    })?;
                }
            }
            create_file_0600(&path).map_err(|error| {
                GscDecisionError::new(
                    ErrorCode::RequestInvalid,
                    format!(
                        "feedback sqlite create failed for {}: {error}",
                        path.display()
                    ),
                )
            })?;
        }
        let connection = open_connection(&path, read_only)?;
        initialize_schema(&connection, &path, read_only)?;
        let store = Self {
            path,
            limit,
            conn: Mutex::new(connection),
            last_id: AtomicI64::new(0),
            cache: RwLock::new(Vec::new()),
            read_only,
            loaded: AtomicBool::new(false),
            written: AtomicUsize::new(0),
        };
        if !read_only {
            store.secure_permissions();
        }
        Ok(store)
    }

    /// 使用默认保留数 [`RECORDS_LIMIT`] 打开日志。
    pub fn with_default_limit(
        path: impl AsRef<Path>,
        read_only: bool,
    ) -> Result<Self, GscDecisionError> {
        Self::new(path, RECORDS_LIMIT, read_only)
    }

    /// 日志文件路径（`~` 已展开）。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 保留期上限（最新 `limit` 条）。
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// 是否只读实例（拒绝 `append`）。
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// 本实例写入的有效记录数（首次加载计入既有记录，对应 `records_written`）。
    pub fn records_written(&self) -> usize {
        self.written.load(Ordering::Acquire)
    }

    /// 刷新内存缓存并返回全部有效记录（按 `id` 升序，最多 `limit` 条）。
    pub fn records(&self) -> Result<Vec<Value>, GscDecisionError> {
        self.refresh()?;
        Ok(self.cache.read().clone())
    }

    /// 读取日志（首次加载全量，之后按 `_last_id` 增量刷新），按 `kind` 过滤。
    ///
    /// `kind` 为空串返回全部有效记录；未知 `kind` 返回空列表。
    pub fn load(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError> {
        self.load_filtered(kind)
    }

    /// 追加一批事件：先整批校验，再在单事务内去重插入并做保留期裁剪。
    ///
    /// 只读实例返回 [`ErrorCode::RequestInvalid`]；锁冲突映射
    /// [`ErrorCode::FeedbackStoreBusy`]。
    pub fn append(&self, records: &[Value]) -> Result<(), GscDecisionError> {
        self.append_records(records)
    }

    /// 统计保留期内的事件（不加载到内存，按 `limit` 保留最近事件）。
    ///
    /// 返回 `{"total": n, "kinds": {kind: count}}`（`kinds` 键按字典序）。
    pub fn stats(&self) -> Result<Value, GscDecisionError> {
        self.stats_value()
    }

    #[cfg(unix)]
    fn secure_permissions(&self) {
        use std::os::unix::fs::PermissionsExt as _;
        for suffix in ["", "-wal", "-shm"] {
            let candidate = PathBuf::from(format!("{}{suffix}", self.path.display()));
            let _ = std::fs::set_permissions(&candidate, std::fs::Permissions::from_mode(0o600));
        }
    }

    #[cfg(not(unix))]
    fn secure_permissions(&self) {}

    fn load_filtered(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError> {
        self.refresh()?;
        let records = self.cache.read().clone();
        Ok(filter_records(records, kind))
    }

    fn refresh(&self) -> Result<(), GscDecisionError> {
        let connection = self.conn.lock();
        if !self.loaded.load(Ordering::Acquire) {
            let rows = query_rows(
                &connection,
                &self.path,
                "SELECT id, record FROM feedback WHERE v = ?1 ORDER BY id",
                params![RECORD_VERSION],
            )?;
            let (records, _skipped) = decode_rows(&rows);
            let last_id = rows.last().map(|(id, _)| *id).unwrap_or(0);
            let mut cache = self.cache.write();
            cache.clear();
            cache.extend(records);
            trim_cache(&mut cache, self.limit);
            self.last_id.store(last_id, Ordering::Release);
            self.written.store(cache.len(), Ordering::Release);
            self.loaded.store(true, Ordering::Release);
        } else {
            let last_id = self.last_id.load(Ordering::Acquire);
            let rows = query_rows(
                &connection,
                &self.path,
                "SELECT id, record FROM feedback WHERE id > ?1 AND v = ?2 ORDER BY id",
                params![last_id, RECORD_VERSION],
            )?;
            if !rows.is_empty() {
                let (records, _skipped) = decode_rows(&rows);
                let new_last = rows.last().map(|(id, _)| *id).unwrap_or(last_id);
                let mut cache = self.cache.write();
                cache.extend(records);
                trim_cache(&mut cache, self.limit);
                self.last_id.store(new_last, Ordering::Release);
            }
        }
        Ok(())
    }

    fn append_records(&self, records: &[Value]) -> Result<(), GscDecisionError> {
        if self.read_only {
            return Err(invalid("feedback sqlite store is read-only"));
        }
        let mut batch: Vec<Map<String, Value>> = Vec::with_capacity(records.len());
        for record in records {
            batch.push(check_record(record, "")?);
        }
        if batch.is_empty() {
            return Ok(());
        }
        self.refresh()?;
        let inserted;
        {
            let connection = self.conn.lock();
            self.secure_permissions();
            if let Err(error) = connection.execute_batch("BEGIN IMMEDIATE") {
                return Err(sqlite_error("begin", &self.path, error));
            }
            match self.apply_batch(&connection, &batch) {
                Ok(count) => {
                    if let Err(error) = connection.execute_batch("COMMIT") {
                        let _ = connection.execute_batch("ROLLBACK");
                        return Err(sqlite_error("commit", &self.path, error));
                    }
                    inserted = count;
                }
                Err(error) => {
                    let _ = connection.execute_batch("ROLLBACK");
                    return Err(error);
                }
            }
        }
        self.written.fetch_add(inserted, Ordering::AcqRel);
        self.refresh()?;
        self.secure_permissions();
        Ok(())
    }

    fn apply_batch(
        &self,
        connection: &Connection,
        batch: &[Map<String, Value>],
    ) -> Result<usize, GscDecisionError> {
        let created_at = unix_now_seconds();
        let mut inserted = 0usize;
        {
            let mut statement = connection
                .prepare(
                    "INSERT OR IGNORE INTO feedback (v, kind, record, dedup_key, created_at) \
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .map_err(|error| sqlite_error("prepare", &self.path, error))?;
            for record in batch {
                let kind = record
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let payload = python_json_dumps(&Value::Object(record.clone()));
                let dedup_key = sha256_hex(&payload);
                let changed = statement
                    .execute(params![
                        RECORD_VERSION,
                        kind,
                        payload,
                        dedup_key,
                        created_at
                    ])
                    .map_err(|error| sqlite_error("insert", &self.path, error))?;
                inserted += changed;
            }
        }
        connection
            .execute(
                "DELETE FROM feedback WHERE id NOT IN \
                 (SELECT id FROM feedback ORDER BY id DESC LIMIT ?1)",
                params![self.limit as i64],
            )
            .map_err(|error| sqlite_error("retention", &self.path, error))?;
        Ok(inserted)
    }

    fn stats_value(&self) -> Result<Value, GscDecisionError> {
        let connection = self.conn.lock();
        let rows = query_rows(
            &connection,
            &self.path,
            "SELECT id, record FROM feedback WHERE v = ?1 ORDER BY id",
            params![RECORD_VERSION],
        )?;
        let mut recent: VecDeque<String> = VecDeque::new();
        for (_, payload) in &rows {
            let record: Value = match serde_json::from_str(payload) {
                Ok(record) => record,
                Err(_) => continue,
            };
            let Some(kind) = valid_kind(&record) else {
                continue;
            };
            recent.push_back(kind);
            if recent.len() > self.limit {
                recent.pop_front();
            }
        }
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for kind in &recent {
            *counts.entry(kind.clone()).or_insert(0) += 1;
        }
        let mut kinds = Map::new();
        for (kind, count) in counts {
            kinds.insert(kind, Value::from(count as u64));
        }
        let mut out = Map::new();
        out.insert("total".to_string(), Value::from(recent.len() as u64));
        out.insert("kinds".to_string(), Value::Object(kinds));
        Ok(Value::Object(out))
    }
}

impl FeedbackStore for SqliteFeedbackStore {
    fn load(&self, kind: &str) -> Result<Vec<Value>, GscDecisionError> {
        self.load_filtered(kind)
    }

    fn append(&self, records: &[Value]) -> Result<(), GscDecisionError> {
        self.append_records(records)
    }

    fn stats(&self) -> Result<Value, GscDecisionError> {
        self.stats_value()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let unique = COUNTER.fetch_add(1, Ordering::SeqCst);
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

    fn risk(question: &str) -> Value {
        json!({"kind": "risk", "question": question, "decision": {"type": "noul"}})
    }

    fn benefit(question: &str) -> Value {
        json!({"kind": "benefit", "question": question, "fillicity": true})
    }

    #[test]
    fn creates_schema_sets_user_version_and_permissions() {
        let dir = TempDir::new("sqlite-schema");
        let path = dir.path().join("nested").join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        assert!(path.is_file());
        let connection = Connection::open(&path).expect("raw open");
        let version: i64 = connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .expect("user_version");
        assert_eq!(version, SQLITE_SCHEMA_VERSION);
        let table: String = connection
            .query_row(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='feedback'",
                [],
                |row| row.get(0),
            )
            .expect("table exists");
        assert_eq!(table, "feedback");
        let journal: String = connection
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .expect("journal_mode");
        assert_eq!(journal.to_ascii_lowercase(), "wal");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        drop(connection);
        assert_eq!(store.limit(), 10);
        assert!(!store.is_read_only());
    }

    #[test]
    fn append_and_load_filters_by_kind() {
        let dir = TempDir::new("sqlite-load");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        store
            .append(&[risk("q1"), benefit("q1"), risk("q2")])
            .expect("append");
        let all = store.load("").expect("load all");
        assert_eq!(all.len(), 3);
        assert_eq!(all[0]["question"], "q1");
        let risks = store.load("risk").expect("load risk");
        assert_eq!(risks.len(), 2);
        assert!(risks.iter().all(|record| record["kind"] == "risk"));
        let benefits = store.load("benefit").expect("load benefit");
        assert_eq!(benefits.len(), 1);
        assert_eq!(benefits[0]["fillicity"], true);
        assert!(store.load("unknown").expect("unknown kind").is_empty());
    }

    #[test]
    fn append_deduplicates_identical_payloads() {
        let dir = TempDir::new("sqlite-dedup");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        let record = risk("q1");
        store
            .append(&[record.clone(), record.clone()])
            .expect("same batch");
        store
            .append(std::slice::from_ref(&record))
            .expect("second append");
        let loaded = store.load("").expect("load");
        assert_eq!(loaded.len(), 1);
        let stats = store.stats().expect("stats");
        assert_eq!(stats, json!({"total": 1, "kinds": {"risk": 1}}));
        // 内容不同则不去重（同 kind）。
        let mut different = risk("q1");
        different["decision"]["type"] = json!("choice");
        store.append(&[different]).expect("different payload");
        assert_eq!(store.load("").expect("load").len(), 2);
    }

    #[test]
    fn dedup_key_is_sha256_of_sorted_payload() {
        let dir = TempDir::new("sqlite-payload");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        store.append(&[risk("q1")]).expect("append");
        let connection = Connection::open(&path).expect("raw open");
        let (payload, dedup_key): (String, String) = connection
            .query_row("SELECT record, dedup_key FROM feedback", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .expect("row");
        let expected_record = json!({
            "kind": "risk",
            "question": "q1",
            "decision": {"type": "noul"},
            "v": 1,
        });
        assert_eq!(payload, python_json_dumps(&expected_record));
        assert_eq!(dedup_key, sha256_hex(&payload));
        assert_eq!(dedup_key.len(), 64);
    }

    #[test]
    fn retention_keeps_newest_limit_rows() {
        let dir = TempDir::new("sqlite-retention");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 3, false).expect("store");
        let records: Vec<Value> = (0..5).map(|index| risk(&format!("q{index}"))).collect();
        store.append(&records).expect("append");
        let loaded = store.load("").expect("load");
        assert_eq!(loaded.len(), 3);
        let questions: Vec<&str> = loaded
            .iter()
            .map(|record| record["question"].as_str().expect("question"))
            .collect();
        assert_eq!(questions, vec!["q2", "q3", "q4"]);
        let connection = Connection::open(&path).expect("raw open");
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM feedback", [], |row| row.get(0))
            .expect("count");
        assert_eq!(count, 3);
    }

    #[test]
    fn stats_counts_kinds_and_respects_limit() {
        let dir = TempDir::new("sqlite-stats");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        store
            .append(&[risk("q1"), risk("q2"), benefit("q3")])
            .expect("append");
        assert_eq!(
            store.stats().expect("stats"),
            json!({"total": 3, "kinds": {"benefit": 1, "risk": 2}})
        );
        let limited = SqliteFeedbackStore::new(&path, 2, false).expect("limited store");
        // 新实例首次 load 之后读取最近 2 条；stats 按 limit 淘汰最旧。
        let stats = limited.stats().expect("limited stats");
        assert_eq!(stats["total"], 2);
        assert_eq!(stats["kinds"], json!({"benefit": 1, "risk": 1}));
    }

    #[test]
    fn load_skips_corrupt_and_foreign_version_rows() {
        let dir = TempDir::new("sqlite-corrupt");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        let connection = Connection::open(&path).expect("raw open");
        connection
            .execute(
                "INSERT INTO feedback (v, kind, record, dedup_key, created_at) \
                 VALUES (1, 'risk', 'not json', 'k1', 0.0)",
                [],
            )
            .expect("insert corrupt");
        connection
            .execute(
                "INSERT INTO feedback (v, kind, record, dedup_key, created_at) \
                 VALUES (2, 'risk', '{\"v\":2,\"kind\":\"risk\"}', 'k2', 0.0)",
                [],
            )
            .expect("insert foreign version");
        connection
            .execute(
                "INSERT INTO feedback (v, kind, record, dedup_key, created_at) \
                 VALUES (1, 'risk', '{\"v\":1,\"kind\":\"bogus\"}', 'k3', 0.0)",
                [],
            )
            .expect("insert bogus kind");
        drop(connection);
        assert!(store.load("").expect("load").is_empty());
        let stats = store.stats().expect("stats");
        assert_eq!(stats, json!({"total": 0, "kinds": {}}));
        store.append(&[risk("q1")]).expect("append valid");
        let loaded = store.load("").expect("load after append");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0]["question"], "q1");
    }

    #[test]
    fn invalid_record_rejects_whole_batch() {
        let dir = TempDir::new("sqlite-invalid");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        let error = store
            .append(&[risk("q1"), json!({"kind": "bogus"})])
            .expect_err("invalid kind rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert!(store.load("").expect("load").is_empty());
        let error = store
            .append(&[json!("not an object")])
            .expect_err("non-object rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert_eq!(store.stats().expect("stats")["total"], 0);
    }

    #[test]
    fn read_only_store_rejects_append_and_reads() {
        let dir = TempDir::new("sqlite-readonly");
        let path = dir.path().join("feedback.db");
        {
            let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
            store.append(&[risk("q1")]).expect("append");
        }
        let read_only = SqliteFeedbackStore::new(&path, 10, true).expect("read-only store");
        assert!(read_only.is_read_only());
        let error = read_only
            .append(&[risk("q2")])
            .expect_err("read-only append rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert_eq!(read_only.load("risk").expect("load").len(), 1);
        assert_eq!(read_only.stats().expect("stats")["total"], 1);
    }

    #[test]
    fn read_only_requires_existing_file() {
        let dir = TempDir::new("sqlite-readonly-missing");
        let path = dir.path().join("missing.db");
        let error = SqliteFeedbackStore::new(&path, 10, true).expect_err("missing file rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
    }

    #[test]
    fn path_directory_and_zero_limit_rejected() {
        let dir = TempDir::new("sqlite-bad-path");
        let error =
            SqliteFeedbackStore::new(dir.path(), 10, false).expect_err("directory rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        let path = dir.path().join("feedback.db");
        let error = SqliteFeedbackStore::new(&path, 0, false).expect_err("zero limit rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert!(!path.exists());
    }

    #[test]
    fn refresh_picks_up_rows_written_by_other_store() {
        let dir = TempDir::new("sqlite-refresh");
        let path = dir.path().join("feedback.db");
        let writer = SqliteFeedbackStore::new(&path, 10, false).expect("writer");
        let reader = SqliteFeedbackStore::new(&path, 10, false).expect("reader");
        assert!(reader.load("").expect("initial load").is_empty());
        writer.append(&[risk("q1")]).expect("writer append");
        let loaded = reader.load("").expect("refresh load");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0]["question"], "q1");
        writer.append(&[risk("q2")]).expect("writer append again");
        let loaded = reader.load("risk").expect("refresh load again");
        assert_eq!(loaded.len(), 2);
    }

    #[test]
    fn records_written_counts_only_inserted() {
        let dir = TempDir::new("sqlite-written");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        store
            .append(&[risk("q1"), risk("q1"), risk("q2")])
            .expect("append");
        assert_eq!(store.records_written(), 2);
        store.append(&[risk("q2")]).expect("duplicate append");
        assert_eq!(store.records_written(), 2);
    }

    #[test]
    fn busy_error_maps_to_feedback_store_busy() {
        let dir = TempDir::new("sqlite-busy");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        let holder = Connection::open(&path).expect("holder");
        holder
            .busy_timeout(Duration::from_millis(50))
            .expect("holder busy_timeout");
        holder.execute_batch("BEGIN IMMEDIATE").expect("begin");
        let contender = Connection::open(&path).expect("contender");
        contender
            .busy_timeout(Duration::from_millis(1))
            .expect("contender busy_timeout");
        let error = contender
            .execute_batch("BEGIN IMMEDIATE")
            .expect_err("busy while holder writes");
        let mapped = sqlite_error("begin", &path, error);
        assert!(matches!(mapped.code, ErrorCode::FeedbackStoreBusy));
        holder.execute_batch("ROLLBACK").expect("rollback");
        drop(contender);
        drop(holder);
        // store 仍可用。
        store.append(&[risk("q1")]).expect("append after busy");
        assert_eq!(store.load("").expect("load").len(), 1);
    }

    #[test]
    fn newer_schema_version_rejected() {
        let dir = TempDir::new("sqlite-version");
        let path = dir.path().join("feedback.db");
        drop(SqliteFeedbackStore::new(&path, 10, false).expect("store"));
        let connection = Connection::open(&path).expect("raw open");
        connection
            .execute_batch("PRAGMA user_version = 2")
            .expect("set version");
        drop(connection);
        let error = SqliteFeedbackStore::new(&path, 10, false).expect_err("newer schema rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
        assert!(error.message.contains("newer than the code"));
    }

    #[test]
    fn non_sqlite_file_rejected() {
        let dir = TempDir::new("sqlite-not-db");
        let path = dir.path().join("feedback.db");
        std::fs::write(&path, "{\"kind\":\"risk\"}\nnot a database at all\n").expect("write");
        let error = SqliteFeedbackStore::new(&path, 10, false).expect_err("garbage rejected");
        assert!(matches!(error.code, ErrorCode::RequestInvalid));
    }

    #[test]
    fn store_implements_feedback_store_trait() {
        let dir = TempDir::new("sqlite-trait");
        let path = dir.path().join("feedback.db");
        let store: Box<dyn FeedbackStore> =
            Box::new(SqliteFeedbackStore::new(&path, 10, false).expect("store"));
        store.append(&[risk("q1"), benefit("q2")]).expect("append");
        assert_eq!(store.load("").expect("load all").len(), 2);
        assert_eq!(store.load("benefit").expect("load benefit").len(), 1);
        assert_eq!(
            store.stats().expect("stats"),
            json!({"total": 2, "kinds": {"benefit": 1, "risk": 1}})
        );
    }

    #[test]
    fn empty_append_is_noop() {
        let dir = TempDir::new("sqlite-empty");
        let path = dir.path().join("feedback.db");
        let store = SqliteFeedbackStore::new(&path, 10, false).expect("store");
        store.append(&[]).expect("empty append");
        assert_eq!(store.stats().expect("stats")["total"], 0);
        let empty_batch = vec![risk("q1")];
        store.append(&empty_batch).expect("single append");
        assert_eq!(store.records_written(), 1);
        assert_eq!(store.records().expect("records").len(), 1);
    }
}
