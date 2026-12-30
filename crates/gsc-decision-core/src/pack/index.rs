//! 多 worker 共享的 checkpoint 选择索引。
//!
//! 文件索引只缓存「签名 + 维度 + 头模式 + 编码器 → 选中的 checkpoint」及其
//! 新鲜度标记（`mtime_ns`/`size`/`sha256`），不缓存张量。首次 worker 付目录
//! 遍历与 metadata 解析成本，其余 worker 读取结果。索引目录 `0700`、文件
//! `0600`；写入走 `flock`（等待上限 1s）+ 临时文件原子 rename。
//!
//! 对齐参考实现 `src/heads_index.py`（v1.16.4）。
//! 契约锚：REQ-PACK-INDEX-4。

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fs2::FileExt;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::error::GscDecisionError;
use crate::pack::signing::canonical_json;
use crate::pack::{err_internal, err_request, resolve_path};

/// 索引文件版本号。
pub const INDEX_VERSION: u64 = 1;
/// 索引文件名。
pub const INDEX_FILENAME: &str = "heads-index.json";
/// 锁文件名。
pub const LOCK_FILENAME: &str = "heads-index.lock";
/// 默认最大条目数（LRU 按 `updated_at` 裁剪）。
pub const DEFAULT_MAX_ENTRIES: usize = 512;
/// 超过该大小的 checkpoint 不计算 sha256。
pub const SHA_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
/// 等待进程间锁的上限（秒）。
pub const LOCK_TIMEOUT_SECONDS: f64 = 1.0;
/// 锁重试间隔。
const LOCK_POLL: Duration = Duration::from_millis(10);
/// sha256 分块读取大小。
const SHA_CHUNK: usize = 1024 * 1024;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// 文件级共享 checkpoint 索引；线程安全且跨进程（flock）。
///
/// 契约锚：REQ-PACK-INDEX-4。
#[derive(Debug)]
pub struct SharedHeadsIndex {
    directory: PathBuf,
    path: PathBuf,
    lock_path: PathBuf,
    max_entries: usize,
    verify_sha: bool,
    hits: AtomicU64,
    misses: AtomicU64,
    stale: AtomicU64,
    writes: AtomicU64,
    errors: AtomicU64,
}

impl SharedHeadsIndex {
    /// 打开/创建索引目录（权限 `0700`，已存在但过宽时告警）。
    ///
    /// 契约锚：REQ-PACK-INDEX-4-AC01。
    pub fn new(
        directory: &Path,
        max_entries: usize,
        verify_sha: bool,
    ) -> Result<Self, GscDecisionError> {
        if max_entries < 1 {
            return Err(err_request(format!(
                "max_entries must be >= 1, got {max_entries}"
            )));
        }
        if directory.exists() && !directory.is_dir() {
            return Err(err_request(format!(
                "DECISION_HEADS_INDEX_DIR is not a directory: {}",
                directory.display()
            )));
        }
        if !directory.exists() {
            fs::create_dir_all(directory).map_err(|error| {
                err_internal(format!(
                    "cannot create heads index directory {}: {error}",
                    directory.display()
                ))
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(directory, fs::Permissions::from_mode(0o700)).map_err(
                    |error| {
                        err_internal(format!(
                            "cannot set permissions on heads index directory {}: {error}",
                            directory.display()
                        ))
                    },
                )?;
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(metadata) = fs::metadata(directory) {
                let mode = metadata.permissions().mode() & 0o777;
                if mode & 0o077 != 0 {
                    eprintln!(
                        "heads index directory {} has permissions {mode:o}; expected 0700",
                        directory.display()
                    );
                }
            }
        }
        Ok(Self {
            directory: directory.to_path_buf(),
            path: directory.join(INDEX_FILENAME),
            lock_path: directory.join(LOCK_FILENAME),
            max_entries,
            verify_sha,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        })
    }

    /// 索引目录。
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// 索引文件路径。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 锁文件路径。
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// 最大条目数。
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// 是否在每次 lookup 命中时校验 sha256。
    pub fn verify_sha(&self) -> bool {
        self.verify_sha
    }

    /// 索引键：`root|dim|choice_head|encoder|signature`（`dim=None` 对应 `"None"`）。
    ///
    /// 契约锚：REQ-PACK-INDEX-4-AC02。
    pub fn make_key(
        checkpoint_dir: &Path,
        signature: &str,
        dim: Option<usize>,
        choice_head: &str,
        encoder: Option<&str>,
    ) -> String {
        let root = resolve_path(checkpoint_dir);
        let dim_text = match dim {
            Some(value) => value.to_string(),
            None => "None".to_string(),
        };
        format!(
            "{}|{}|{}|{}|{}",
            root.display(),
            dim_text,
            choice_head,
            encoder.unwrap_or(""),
            signature
        )
    }

    fn bump(&self, counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::SeqCst);
    }

    fn read_entries(&self, count_errors: bool) -> BTreeMap<String, Value> {
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return BTreeMap::new(),
            Err(_) => {
                if count_errors {
                    self.bump(&self.errors);
                }
                eprintln!("cannot read heads index {}; ignoring", self.path.display());
                return BTreeMap::new();
            }
        };
        let payload: Value = match serde_json::from_str(&text) {
            Ok(value) => value,
            Err(_) => {
                if count_errors {
                    self.bump(&self.errors);
                }
                eprintln!("cannot read heads index {}; ignoring", self.path.display());
                return BTreeMap::new();
            }
        };
        let Some(object) = payload.as_object() else {
            if count_errors {
                self.bump(&self.errors);
            }
            return BTreeMap::new();
        };
        if object.get("version").and_then(Value::as_u64) != Some(INDEX_VERSION) {
            if count_errors {
                self.bump(&self.errors);
            }
            return BTreeMap::new();
        }
        let Some(entries) = object.get("entries").and_then(Value::as_object) else {
            return BTreeMap::new();
        };
        entries
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    /// 查询缓存：文件与 metadata 未变时返回缓存的 checkpoint 路径。
    ///
    /// 契约锚：REQ-PACK-INDEX-4-AC03。
    pub fn lookup(&self, key: &str, checkpoint_dir: &Path) -> Option<PathBuf> {
        let root = match fs::canonicalize(checkpoint_dir) {
            Ok(root) => root,
            Err(_) => {
                self.bump(&self.misses);
                return None;
            }
        };
        if let Ok(index_root) = fs::canonicalize(&self.directory) {
            if index_root == root {
                self.bump(&self.misses);
                return None;
            }
        }
        let entries = self.read_entries(true);
        let Some(entry) = entries.get(key).and_then(Value::as_object) else {
            self.bump(&self.misses);
            return None;
        };
        let root_text = root.to_string_lossy().to_string();
        if entry.get("checkpoint_dir").and_then(Value::as_str) != Some(root_text.as_str()) {
            self.bump(&self.stale);
            return None;
        }
        let root_stat = match fs::metadata(&root) {
            Ok(stat) => stat,
            Err(_) => {
                self.bump(&self.stale);
                return None;
            }
        };
        if entry.get("dir_mtime_ns").and_then(Value::as_i64) != Some(mtime_ns(&root_stat)) {
            self.bump(&self.stale);
            return None;
        }
        let candidate = match safe_path(&root, entry.get("path")) {
            Some(path) if path.is_file() => path,
            _ => {
                self.bump(&self.stale);
                return None;
            }
        };
        let stat = match fs::metadata(&candidate) {
            Ok(stat) => stat,
            Err(_) => {
                self.bump(&self.stale);
                return None;
            }
        };
        if entry.get("mtime_ns").and_then(Value::as_i64) != Some(mtime_ns(&stat))
            || entry.get("size").and_then(Value::as_u64) != Some(stat.len())
        {
            self.bump(&self.stale);
            return None;
        }
        if self.verify_sha {
            if let Some(expected) = entry.get("sha256").and_then(Value::as_str) {
                if let Some(actual) = file_sha256(&candidate) {
                    if actual != expected {
                        self.bump(&self.stale);
                        return None;
                    }
                }
            }
        }
        if !entry.get("metadata").map(Value::is_null).unwrap_or(true) {
            let metadata_path = match safe_path(&root, entry.get("metadata")) {
                Some(path) if path.is_file() => path,
                _ => {
                    self.bump(&self.stale);
                    return None;
                }
            };
            let meta_stat = match fs::metadata(&metadata_path) {
                Ok(stat) => stat,
                Err(_) => {
                    self.bump(&self.stale);
                    return None;
                }
            };
            if entry.get("metadata_mtime_ns").and_then(Value::as_i64) != Some(mtime_ns(&meta_stat))
                || entry.get("metadata_size").and_then(Value::as_u64) != Some(meta_stat.len())
            {
                self.bump(&self.stale);
                return None;
            }
        }
        self.bump(&self.hits);
        Some(candidate)
    }

    /// 原子写入一条选择记录（`dir_mtime_ns` 缺省取根目录当前 mtime）。
    ///
    /// 契约锚：REQ-PACK-INDEX-4-AC04。
    pub fn store(
        &self,
        key: &str,
        checkpoint_dir: &Path,
        chosen: &Path,
        dir_mtime_ns: Option<i64>,
    ) -> Result<(), GscDecisionError> {
        let root = fs::canonicalize(checkpoint_dir).map_err(|error| {
            err_internal(format!(
                "cannot resolve checkpoint dir {}: {error}",
                checkpoint_dir.display()
            ))
        })?;
        if let Ok(index_root) = fs::canonicalize(&self.directory) {
            if index_root == root {
                return Err(err_request(format!(
                    "heads index directory must not equal checkpoint root: {}",
                    root.display()
                )));
            }
        }
        let path = fs::canonicalize(chosen).map_err(|error| {
            err_internal(format!(
                "cannot resolve checkpoint {}: {error}",
                chosen.display()
            ))
        })?;
        let relative = match path.strip_prefix(&root) {
            Ok(relative) => relative.to_path_buf(),
            Err(_) => {
                return Err(err_request(format!(
                    "checkpoint {} is outside {}; not indexed",
                    path.display(),
                    root.display()
                )));
            }
        };
        let stat = fs::metadata(&path).map_err(|error| {
            err_internal(format!(
                "cannot stat checkpoint {}: {error}",
                path.display()
            ))
        })?;
        let root_stat = fs::metadata(&root).map_err(|error| {
            err_internal(format!(
                "cannot stat checkpoint dir {}: {error}",
                root.display()
            ))
        })?;
        let metadata_path = path
            .parent()
            .map(|parent| parent.join("metadata.json"))
            .unwrap_or_else(|| root.join("metadata.json"));
        let mut metadata_entry: Option<String> = None;
        let mut metadata_stat: Option<fs::Metadata> = None;
        if metadata_path.is_file() {
            if let Ok(stat) = fs::metadata(&metadata_path) {
                if let Ok(rel) = metadata_path.strip_prefix(&root) {
                    metadata_entry = Some(rel.to_string_lossy().to_string());
                    metadata_stat = Some(stat);
                }
            }
        }
        let mut entry = Map::new();
        entry.insert(
            "checkpoint_dir".to_string(),
            Value::String(root.to_string_lossy().to_string()),
        );
        entry.insert(
            "path".to_string(),
            Value::String(relative.to_string_lossy().to_string()),
        );
        entry.insert("mtime_ns".to_string(), Value::from(mtime_ns(&stat)));
        entry.insert("size".to_string(), Value::from(stat.len()));
        entry.insert(
            "dir_mtime_ns".to_string(),
            Value::from(match dir_mtime_ns {
                Some(value) => value,
                None => mtime_ns(&root_stat),
            }),
        );
        entry.insert(
            "metadata".to_string(),
            match &metadata_entry {
                Some(text) => Value::String(text.clone()),
                None => Value::Null,
            },
        );
        entry.insert(
            "metadata_mtime_ns".to_string(),
            match &metadata_stat {
                Some(stat) => Value::from(mtime_ns(stat)),
                None => Value::Null,
            },
        );
        entry.insert(
            "metadata_size".to_string(),
            match &metadata_stat {
                Some(stat) => Value::from(stat.len()),
                None => Value::Null,
            },
        );
        entry.insert(
            "sha256".to_string(),
            match file_sha256(&path) {
                Some(text) => Value::String(text),
                None => Value::Null,
            },
        );
        entry.insert("updated_at".to_string(), Value::from(now_seconds()));
        let result = self.write_entry(key, Value::Object(entry));
        match result {
            Ok(()) => {
                self.bump(&self.writes);
                Ok(())
            }
            Err(error) => {
                self.bump(&self.errors);
                Err(error)
            }
        }
    }

    fn write_entry(&self, key: &str, entry: Value) -> Result<(), GscDecisionError> {
        let _guard = self.acquire_lock()?;
        let mut entries = self.read_entries(false);
        entries.insert(key.to_string(), entry);
        if entries.len() > self.max_entries {
            let mut ordered: Vec<(String, Value)> = entries.into_iter().collect();
            ordered.sort_by(|a, b| {
                updated_at(&a.1)
                    .partial_cmp(&updated_at(&b.1))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let keep_from = ordered.len().saturating_sub(self.max_entries);
            entries = ordered.into_iter().skip(keep_from).collect();
        }
        let mut entries_map = Map::new();
        for (key, value) in entries {
            entries_map.insert(key, value);
        }
        let mut payload = Map::new();
        payload.insert("version".to_string(), Value::from(INDEX_VERSION));
        payload.insert("entries".to_string(), Value::Object(entries_map));
        let mut text = canonical_json(&Value::Object(payload));
        text.push('\n');

        let tmp_path = self.tmp_path();
        let mut options = OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp_path).map_err(|error| {
            err_internal(format!(
                "cannot create heads index temp file {}: {error}",
                tmp_path.display()
            ))
        })?;
        let write_result = (|| -> Result<(), std::io::Error> {
            file.write_all(text.as_bytes())?;
            file.flush()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(fs::Permissions::from_mode(0o600))?;
            }
            drop(file);
            #[cfg(windows)]
            {
                // `os.replace` 语义：Windows 下 rename 不覆盖已存在目标。
                if self.path.exists() {
                    let _ = fs::remove_file(&self.path);
                }
            }
            fs::rename(&tmp_path, &self.path)?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err_internal(format!(
                "cannot write heads index {}: {error}",
                self.path.display()
            )));
        }
        Ok(())
    }

    fn tmp_path(&self) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        self.directory
            .join(format!(".heads-index-{}-{id}.json", std::process::id()))
    }

    fn acquire_lock(&self) -> Result<LockGuard, GscDecisionError> {
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&self.lock_path).map_err(|error| {
            err_internal(format!(
                "cannot open heads index lock {}: {error}",
                self.lock_path.display()
            ))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
        }
        let contended = fs2::lock_contended_error().raw_os_error();
        let deadline = Instant::now() + Duration::from_secs_f64(LOCK_TIMEOUT_SECONDS);
        loop {
            match FileExt::try_lock_exclusive(&file) {
                Ok(()) => return Ok(LockGuard { file }),
                Err(error) => {
                    let is_contended = error.kind() == std::io::ErrorKind::WouldBlock
                        || (contended.is_some() && error.raw_os_error() == contended);
                    if !is_contended {
                        return Err(err_internal(format!(
                            "cannot lock heads index {}: {error}",
                            self.lock_path.display()
                        )));
                    }
                    if Instant::now() >= deadline {
                        return Err(err_internal(format!(
                            "heads index lock is busy: {}",
                            self.lock_path.display()
                        )));
                    }
                    std::thread::sleep(LOCK_POLL);
                }
            }
        }
    }

    /// 索引中的条目数（信息快照用）。
    pub fn entries(&self) -> usize {
        self.read_entries(false).len()
    }

    /// 删除索引文件并清零计数器。
    pub fn clear(&self) -> Result<(), GscDecisionError> {
        match fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(err_internal(format!(
                    "cannot remove heads index {}: {error}",
                    self.path.display()
                )));
            }
        }
        self.hits.store(0, Ordering::SeqCst);
        self.misses.store(0, Ordering::SeqCst);
        self.stale.store(0, Ordering::SeqCst);
        self.writes.store(0, Ordering::SeqCst);
        self.errors.store(0, Ordering::SeqCst);
        Ok(())
    }

    /// 计数器快照（对齐 `heads_index.py::stats`）。
    pub fn stats(&self) -> Value {
        let mut map = Map::new();
        map.insert("enabled".to_string(), Value::Bool(true));
        map.insert(
            "path".to_string(),
            Value::String(self.path.to_string_lossy().to_string()),
        );
        map.insert("entries".to_string(), Value::from(self.entries() as u64));
        map.insert(
            "hits".to_string(),
            Value::from(self.hits.load(Ordering::SeqCst)),
        );
        map.insert(
            "misses".to_string(),
            Value::from(self.misses.load(Ordering::SeqCst)),
        );
        map.insert(
            "stale".to_string(),
            Value::from(self.stale.load(Ordering::SeqCst)),
        );
        map.insert(
            "writes".to_string(),
            Value::from(self.writes.load(Ordering::SeqCst)),
        );
        map.insert(
            "errors".to_string(),
            Value::from(self.errors.load(Ordering::SeqCst)),
        );
        map.insert(
            "max_entries".to_string(),
            Value::from(self.max_entries as u64),
        );
        map.insert("verify_sha".to_string(), Value::Bool(self.verify_sha));
        Value::Object(map)
    }
}

/// 持有独占 flock 的守卫；析构时解锁（关闭文件也会释放）。
struct LockGuard {
    file: File,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
    }
}

fn safe_path(root: &Path, relative: Option<&Value>) -> Option<PathBuf> {
    let text = relative?.as_str()?;
    if text.is_empty() {
        return None;
    }
    let candidate = Path::new(text);
    if candidate.is_absolute() {
        return None;
    }
    let resolved = fs::canonicalize(root.join(candidate)).ok()?;
    if !resolved.starts_with(root) {
        return None;
    }
    Some(resolved)
}

fn updated_at(entry: &Value) -> f64 {
    entry
        .as_object()
        .and_then(|object| object.get("updated_at"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

fn mtime_ns(metadata: &fs::Metadata) -> i64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos() as i64)
        .unwrap_or(0)
}

fn now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn file_sha256(path: &Path) -> Option<String> {
    let metadata = fs::metadata(path).ok()?;
    if metadata.len() > SHA_LIMIT_BYTES {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; SHA_CHUNK];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Some(hex::encode(digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64 as TestAtomic;

    static TEST_COUNTER: TestAtomic = TestAtomic::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "gsc-pack-index-{}-{}-{}",
            tag,
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn make_pack(root: &Path, name: &str, payload: &[u8]) -> PathBuf {
        let pack = root.join(name);
        fs::create_dir_all(&pack).unwrap();
        let checkpoint = pack.join("heads.pt");
        fs::write(&checkpoint, payload).unwrap();
        fs::write(pack.join("metadata.json"), b"{}").unwrap();
        checkpoint
    }

    #[test]
    fn store_lookup_roundtrip_and_stats() {
        let base = temp_dir("roundtrip");
        let checkpoints = base.join("checkpoints");
        let pack = make_pack(&checkpoints, "demo", b"weights-v1");
        let index = SharedHeadsIndex::new(&base.join("index"), DEFAULT_MAX_ENTRIES, false).unwrap();
        let key = SharedHeadsIndex::make_key(&checkpoints, "sig123", Some(8), "linear", None);
        assert!(key.starts_with(&checkpoints.canonicalize().unwrap().display().to_string()));
        assert!(key.ends_with("|8|linear||sig123"));
        assert_eq!(index.lookup(&key, &checkpoints), None);
        index.store(&key, &checkpoints, &pack, None).unwrap();
        let found = index.lookup(&key, &checkpoints).unwrap();
        assert_eq!(found, pack.canonicalize().unwrap());
        let stats = index.stats();
        assert_eq!(stats["hits"], 1);
        assert_eq!(stats["misses"], 1);
        assert_eq!(stats["writes"], 1);
        assert_eq!(stats["entries"], 1);
        assert_eq!(stats["enabled"], true);
        index.clear().unwrap();
        assert_eq!(index.entries(), 0);
        assert_eq!(index.lookup(&key, &checkpoints), None);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn lookup_detects_stale_checkpoint_and_metadata() {
        let base = temp_dir("stale");
        let checkpoints = base.join("checkpoints");
        let pack = make_pack(&checkpoints, "demo", b"weights-v1");
        let index = SharedHeadsIndex::new(&base.join("index"), DEFAULT_MAX_ENTRIES, false).unwrap();
        let key = SharedHeadsIndex::make_key(&checkpoints, "sig", Some(8), "linear", None);
        index.store(&key, &checkpoints, &pack, None).unwrap();
        assert!(index.lookup(&key, &checkpoints).is_some());

        // Different checkpoint bytes/size/root dir change → stale.
        fs::write(&pack, b"weights-v2-longer").unwrap();
        assert_eq!(index.lookup(&key, &checkpoints), None);
        assert!(index.stats()["stale"].as_u64().unwrap() >= 1);

        // Re-store then metadata disappears → stale.
        index.store(&key, &checkpoints, &pack, None).unwrap();
        assert!(index.lookup(&key, &checkpoints).is_some());
        fs::remove_file(pack.parent().unwrap().join("metadata.json")).unwrap();
        assert_eq!(index.lookup(&key, &checkpoints), None);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn lookup_verify_sha_detects_content_swap_with_same_mtime() {
        let base = temp_dir("sha");
        let checkpoints = base.join("checkpoints");
        let pack = make_pack(&checkpoints, "demo", b"aaaa");
        let index = SharedHeadsIndex::new(&base.join("index"), DEFAULT_MAX_ENTRIES, true).unwrap();
        let key = SharedHeadsIndex::make_key(&checkpoints, "sig", Some(8), "linear", None);
        index.store(&key, &checkpoints, &pack, None).unwrap();
        assert!(index.lookup(&key, &checkpoints).is_some());

        // Replace with same-size bytes and restore mtime to keep mtime/size match.
        let before = fs::metadata(&pack).unwrap();
        fs::write(&pack, b"bbbb").unwrap();
        let file = OpenOptions::new().write(true).open(&pack).unwrap();
        file.set_modified(before.modified().unwrap()).unwrap();
        drop(file);
        assert_eq!(index.lookup(&key, &checkpoints), None);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn store_trims_entries_to_max_entries() {
        let base = temp_dir("trim");
        let checkpoints = base.join("checkpoints");
        let pack = make_pack(&checkpoints, "demo", b"weights");
        let index = SharedHeadsIndex::new(&base.join("index"), 2, false).unwrap();
        for signature in ["a", "b", "c"] {
            let key = SharedHeadsIndex::make_key(&checkpoints, signature, Some(8), "linear", None);
            index.store(&key, &checkpoints, &pack, None).unwrap();
        }
        assert_eq!(index.entries(), 2);
        let entries = index.read_entries(false);
        assert!(!entries.contains_key(&SharedHeadsIndex::make_key(
            &checkpoints,
            "a",
            Some(8),
            "linear",
            None
        )));
        assert!(entries.contains_key(&SharedHeadsIndex::make_key(
            &checkpoints,
            "c",
            Some(8),
            "linear",
            None
        )));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn index_dir_rejects_equal_checkpoint_root_and_bad_max_entries() {
        let base = temp_dir("conflict");
        assert!(SharedHeadsIndex::new(&base, 0, false).is_err());
        let pack = make_pack(&base, "demo", b"weights");
        let index = SharedHeadsIndex::new(&base, DEFAULT_MAX_ENTRIES, false).unwrap();
        let key = SharedHeadsIndex::make_key(&base, "sig", Some(8), "linear", None);
        let error = index.store(&key, &base, &pack, None).unwrap_err();
        assert!(error.message.contains("must not equal checkpoint root"));
        assert_eq!(index.lookup(&key, &base), None);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn corrupt_index_file_is_ignored() {
        let base = temp_dir("corrupt");
        let index = SharedHeadsIndex::new(&base.join("index"), DEFAULT_MAX_ENTRIES, false).unwrap();
        fs::write(index.path(), b"not json").unwrap();
        assert_eq!(index.entries(), 0);
        assert_eq!(index.lookup("missing-key", &base), None);
        assert_eq!(index.stats()["errors"].as_u64().unwrap(), 1);
        fs::write(index.path(), b"{\"version\":2,\"entries\":{}}").unwrap();
        assert_eq!(index.entries(), 0);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn make_key_handles_none_dim_and_encoder() {
        let key = SharedHeadsIndex::make_key(Path::new("/tmp/root"), "sig", None, "linear", None);
        assert!(key.ends_with("|None|linear||sig"));
        let key = SharedHeadsIndex::make_key(
            Path::new("/tmp/root"),
            "sig",
            Some(768),
            "option_scoring",
            Some("gpt2"),
        );
        assert!(key.ends_with("|768|option_scoring|gpt2|sig"));
    }
}
