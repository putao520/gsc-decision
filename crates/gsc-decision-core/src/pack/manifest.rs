//! 包清单（`manifest.json`）校验与缓存解析。
//!
//! 对齐参考实现 `src/packs_hub.py`（v1.16.4）：`owner/name[@revision]` 解析、
//! `manifest.json` 的 schema/名称/文件/sha256/路径逃逸/签名逐项校验，以及
//! `<cache>/<owner--name>/<revision>/` 缓存目录的命中校验与损坏重下。
//!
//! 下载器通过 [`Downloader`] 注入：core 不依赖 hf-hub，CLI 层提供实际下载
//! 实现；缺省返回 `BACKEND_UNAVAILABLE`。
//!
//! 契约锚：REQ-PACK-RESOLVE-2、REQ-PACK-SIGN-3。

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::GscDecisionError;
use crate::pack::signing::require_signatures;
use crate::pack::signing::verify_manifest_signature;
use crate::pack::{err_backend_unavailable, err_internal, err_request, expand_user_path};

/// 清单 schema 版本（REQ-PACK-LAYOUT-1-AC01）。
pub const SCHEMA_VERSION: &str = "1";
/// 默认缓存目录：`~/.cache/decision-cascade/packs`。
pub const DEFAULT_CACHE_SUBDIR: [&str; 3] = [".cache", "decision-cascade", "packs"];
/// 下载时允许的模式（`allow_patterns`）。
pub const ALLOW_PATTERNS: [&str; 2] = ["manifest.json", "packs/*/*"];
/// 服务文件：当前修订指针。
pub const CURRENT_FILE: &str = ".current";
/// 服务文件：回滚历史。
pub const HISTORY_FILE: &str = ".history";
/// 服务文件：原始 `owner/name` 标记。
pub const REPO_FILE: &str = ".repo";
/// 修订名最大长度。
const MAX_REVISION: usize = 128;
/// MANIFEST 文件名。
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// 缓存下载器类型：`(source, local_dir, allow_patterns) -> Result<()>`。
///
/// 契约锚：REQ-PACK-RESOLVE-2-AC02。
pub type Downloader =
    Box<dyn Fn(&PackSource, &Path, &[String]) -> Result<(), GscDecisionError> + Send + Sync>;

/// 仓库规格：`owner/name` 与修订（默认 `main`）。
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PackSource {
    /// `owner/name`。
    pub repo: String,
    /// 分支/标签/commit。
    pub revision: String,
}

/// 清单里的单文件条目。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    /// 文件内容的 SHA-256（64 位小写 hex）。
    pub sha256: String,
}

/// 清单里的单个包。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestPack {
    /// 包名（安全目录名）。
    pub name: String,
    /// 文件名 → sha256 条目。
    pub files: std::collections::BTreeMap<String, ManifestFile>,
}

/// 校验通过的清单。
///
/// 契约锚：REQ-PACK-LAYOUT-1-AC02。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// schema 版本（恒为 `"1"`）。
    pub schema_version: String,
    /// 包列表（非空）。
    pub packs: Vec<ManifestPack>,
    /// 原始签名对象（未签名时 `None`）。
    #[serde(default)]
    pub signature: Option<Value>,
    /// 完整原始清单 JSON（保留未声明的扩展字段）。
    #[serde(default)]
    pub raw: Value,
}

impl Manifest {
    /// 包名列表（顺序与清单一致）。
    pub fn pack_names(&self) -> Vec<String> {
        self.packs.iter().map(|pack| pack.name.clone()).collect()
    }

    /// 签名 key_id（未签名返回 `None`）。
    pub fn signing_key(&self) -> Option<&str> {
        self.signature
            .as_ref()
            .and_then(|value| value.as_object())
            .and_then(|object| object.get("key_id"))
            .and_then(Value::as_str)
    }
}

fn is_safe_part(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

fn is_safe_sha256(value: &str) -> bool {
    value.len() == 64 && value.chars().all(|ch| matches!(ch, '0'..='9' | 'a'..='f'))
}

fn safe_revision(value: &str) -> bool {
    if value.is_empty()
        || value.len() > MAX_REVISION
        || value.starts_with('/')
        || value.ends_with('/')
    {
        return false;
    }
    value
        .split('/')
        .all(|part| part != "." && part != ".." && is_safe_part(part))
}

/// 解析 `owner/name[@revision]`；非法输入报错而非猜测。
///
/// 契约锚：REQ-PACK-RESOLVE-2-AC01。
pub fn parse_source(value: &str) -> Result<PackSource, GscDecisionError> {
    let trimmed = value.trim();
    let (repo, revision) = match trimmed.split_once('@') {
        Some((repo, revision)) => (repo, revision),
        None => (trimmed, ""),
    };
    let (owner, name) = match repo.split_once('/') {
        Some(parts) => parts,
        None => (repo, ""),
    };
    if repo.matches('/').count() != 1
        || !is_safe_part(owner)
        || !is_safe_part(name)
        || owner == "."
        || owner == ".."
        || name == "."
        || name == ".."
    {
        return Err(err_request(format!(
            "DECISION_PACK_REPO must look like owner/name[@revision], got '{value}'"
        )));
    }
    let revision = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    if !safe_revision(revision) {
        return Err(err_request(format!("unsafe pack revision: '{revision}'")));
    }
    Ok(PackSource {
        repo: repo.to_string(),
        revision: revision.to_string(),
    })
}

/// 包缓存根目录：`DECISION_PACK_CACHE` 或 `~/.cache/decision-cascade/packs`。
pub fn cache_dir() -> PathBuf {
    match std::env::var("DECISION_PACK_CACHE") {
        Ok(value) if !value.trim().is_empty() => expand_user_path(value.trim()),
        _ => home_dir().join(DEFAULT_CACHE_SUBDIR.iter().collect::<PathBuf>()),
    }
}

fn home_dir() -> PathBuf {
    match std::env::var("HOME") {
        Ok(value) if !value.is_empty() => PathBuf::from(value),
        _ => PathBuf::from("."),
    }
}

/// 文件 SHA-256（小写 hex）。
pub fn file_sha256(path: &Path) -> Result<String, GscDecisionError> {
    let mut file = File::open(path)
        .map_err(|error| err_request(format!("cannot read {}: {error}", path.display())))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| err_request(format!("cannot read {}: {error}", path.display())))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(hex::encode(digest.finalize()))
}

fn resolve_existing(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// 校验 `manifest.json`、每个包的 sha256 与（可选）Ed25519 签名。
///
/// `require_signature=true` 时未签名清单报错；未知 key_id 与验签失败恒报错。
/// 契约锚：REQ-PACK-LAYOUT-1-AC03、REQ-PACK-SIGN-3-AC09。
pub fn verify_manifest(root: &Path, require_signature: bool) -> Result<Manifest, GscDecisionError> {
    let manifest_path = root.join(MANIFEST_FILENAME);
    let text = match fs::read_to_string(&manifest_path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(err_request(format!(
                "manifest.json is missing in {}",
                root.display()
            )));
        }
        Err(_error) => {
            return Err(err_request(format!(
                "manifest.json is missing in {}",
                root.display()
            )));
        }
    };
    let manifest: Value = serde_json::from_str(&text)
        .map_err(|error| err_request(format!("manifest.json is not valid JSON: {error}")))?;
    let object = manifest
        .as_object()
        .ok_or_else(|| err_request("manifest.json must be an object"))?;
    let schema_version = object.get("schema_version");
    if schema_version.and_then(Value::as_str) != Some(SCHEMA_VERSION) {
        return Err(err_request(format!(
            "unsupported manifest schema_version: {}",
            py_repr(schema_version)
        )));
    }
    let packs_value = object.get("packs");
    let packs_list = match packs_value.and_then(Value::as_array) {
        Some(list) if !list.is_empty() => list,
        _ => return Err(err_request("manifest has no packs")),
    };
    let mut packs: Vec<ManifestPack> = Vec::with_capacity(packs_list.len());
    for pack in packs_list {
        let pack_object = pack.as_object().ok_or_else(|| {
            err_request(format!(
                "pack entry must be an object: {}",
                py_repr(Some(pack))
            ))
        })?;
        let name = pack_object.get("name");
        let name_text = match name {
            Some(Value::String(text))
                if !text.is_empty()
                    && !text.contains('/')
                    && !text.contains('\\')
                    && text != "."
                    && text != ".." =>
            {
                text.clone()
            }
            _ => {
                return Err(err_request(format!(
                    "unsafe pack name in manifest: {}",
                    py_repr(name)
                )));
            }
        };
        let files_object = pack_object
            .get("files")
            .and_then(Value::as_object)
            .filter(|files| !files.is_empty())
            .ok_or_else(|| err_request(format!("pack '{name_text}' has no files in manifest")))?;
        let pack_root = resolve_existing(&root.join("packs").join(&name_text));
        let mut files: std::collections::BTreeMap<String, ManifestFile> =
            std::collections::BTreeMap::new();
        for (file_name, info) in files_object {
            if file_name == "." || file_name == ".." || !is_safe_part(file_name) {
                return Err(err_request(format!(
                    "unsafe pack file name in manifest: '{file_name}'"
                )));
            }
            let info_object = info.as_object().ok_or_else(|| {
                err_request(format!("pack file metadata must be an object: {file_name}"))
            })?;
            let expected = info_object.get("sha256").and_then(Value::as_str);
            let expected = match expected {
                Some(text) if is_safe_sha256(text) => text.to_string(),
                _ => {
                    return Err(err_request(format!(
                        "invalid sha256 in manifest: {file_name}"
                    )));
                }
            };
            let path = resolve_existing(&pack_root.join(file_name));
            if !path.starts_with(&pack_root) || path == pack_root {
                return Err(err_request(format!(
                    "pack file escapes its directory: {file_name}"
                )));
            }
            if !path.is_file() {
                return Err(err_request(format!("pack file is missing: {file_name}")));
            }
            let actual = file_sha256(&path)?;
            if actual != expected {
                return Err(err_request(format!("sha256 mismatch: {file_name}")));
            }
            files.insert(file_name.clone(), ManifestFile { sha256: expected });
        }
        packs.push(ManifestPack {
            name: name_text,
            files,
        });
    }
    if let Err(error) = verify_manifest_signature(&manifest, None, require_signature) {
        return Err(err_request(format!("pack signature: {}", error.message)));
    }
    Ok(Manifest {
        schema_version: SCHEMA_VERSION.to_string(),
        packs,
        signature: object
            .get("signature")
            .cloned()
            .filter(|value| !value.is_null()),
        raw: manifest,
    })
}

fn py_repr(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(Value::String(text)) => format!("'{text}'"),
        Some(other) => other.to_string(),
    }
}

fn repo_dir(base: &Path, repo: &str) -> PathBuf {
    base.join(repo.replace('/', "--"))
}

fn raw_target(base: &Path, source: &PackSource) -> PathBuf {
    repo_dir(base, &source.repo).join(&source.revision)
}

fn target(base: &Path, source: &PackSource) -> Result<PathBuf, GscDecisionError> {
    let base_resolved = resolve_existing(base);
    let raw = raw_target(base, source);
    let resolved = resolve_existing(&raw);
    if resolved == base_resolved || !resolved.starts_with(&base_resolved) {
        return Err(err_request(format!(
            "pack target escapes cache: {}",
            resolved.display()
        )));
    }
    Ok(resolved)
}

fn assert_destructive_safe(base: &Path, source: &PackSource) -> Result<(), GscDecisionError> {
    let raw = raw_target(base, source);
    let repo = repo_dir(base, &source.repo);
    if raw
        .symlink_metadata()
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
        || repo
            .symlink_metadata()
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
    {
        return Err(err_request(format!(
            "refusing to modify symlinked cache: {}",
            raw.display()
        )));
    }
    Ok(())
}

/// 默认下载器：core 不引入 hf-hub，调用方必须注入真实实现。
pub fn unavailable_downloader() -> Downloader {
    Box::new(|source, local_dir, _patterns| {
        Err(err_backend_unavailable(
            "pack-downloader",
            format!(
                "no pack downloader configured for {}@{} (target {})",
                source.repo,
                source.revision,
                local_dir.display()
            ),
        ))
    })
}

/// 解析包规格到本地 `packs` 目录（命中缓存且校验通过时不联网）。
///
/// 缓存目录 `<cache>/<owner--name>/<revision>/`；缓存损坏时拒绝 symlink 后
/// 删除重下；下载后仍校验失败直接报错。
/// 契约锚：REQ-PACK-RESOLVE-2-AC03、REQ-PACK-RESOLVE-2-AC04。
pub fn resolve_pack(
    value: &str,
    root: Option<&Path>,
    download: Option<&Downloader>,
) -> Result<PathBuf, GscDecisionError> {
    let source = parse_source(value)?;
    let base = resolve_existing(&root.map(Path::to_path_buf).unwrap_or_else(cache_dir));
    let target = target(&base, &source)?;
    let require = require_signatures();
    let default_downloader;
    let downloader = match download {
        Some(downloader) => downloader,
        None => {
            default_downloader = unavailable_downloader();
            &default_downloader
        }
    };
    if target.join(MANIFEST_FILENAME).is_file() {
        match verify_manifest(&target, require) {
            Ok(_) => return Ok(target.join("packs")),
            Err(error) => {
                eprintln!(
                    "packs: cache {} is invalid ({}); re-downloading",
                    target.display(),
                    error.message
                );
                assert_destructive_safe(&base, &source)?;
                fs::remove_dir_all(&target).map_err(|error| {
                    err_internal(format!(
                        "cannot remove invalid pack cache {}: {error}",
                        target.display()
                    ))
                })?;
            }
        }
    }
    fs::create_dir_all(&target).map_err(|error| {
        err_internal(format!(
            "cannot create pack target {}: {error}",
            target.display()
        ))
    })?;
    let patterns: Vec<String> = ALLOW_PATTERNS.iter().map(|text| text.to_string()).collect();
    downloader(&source, &target, &patterns)?;
    verify_manifest(&target, require)?;
    Ok(target.join("packs"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::signing::{generate_signing_key, sign_manifest, SIGNATURE_ALG};
    use serde_json::json;
    use serde_json::Map;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "gsc-pack-manifest-{}-{}-{}",
            tag,
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn write_pack(root: &Path, name: &str, files: &[(&str, &[u8])]) -> Value {
        let pack_dir = root.join("packs").join(name);
        fs::create_dir_all(&pack_dir).unwrap();
        let mut file_map = Map::new();
        for (file_name, bytes) in files {
            fs::write(pack_dir.join(file_name), bytes).unwrap();
            file_map.insert(file_name.to_string(), json!({"sha256": sha256_hex(bytes)}));
        }
        json!({"name": name, "files": Value::Object(file_map)})
    }

    fn write_manifest(root: &Path, manifest: &Value) {
        fs::create_dir_all(root).unwrap();
        fs::write(
            root.join(MANIFEST_FILENAME),
            serde_json::to_vec_pretty(manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn parse_source_accepts_repo_and_revision() {
        let source = parse_source(" owner/name ").unwrap();
        assert_eq!(source.repo, "owner/name");
        assert_eq!(source.revision, "main");
        let source = parse_source("owner/name@v1.2.3").unwrap();
        assert_eq!(source.revision, "v1.2.3");
        let source = parse_source("owner/name@feature/x-y").unwrap();
        assert_eq!(source.revision, "feature/x-y");
        let error = parse_source("bad").unwrap_err();
        assert!(error
            .message
            .contains("must look like owner/name[@revision]"));
        let error = parse_source("owner/name/sub").unwrap_err();
        assert!(error
            .message
            .contains("must look like owner/name[@revision]"));
        let error = parse_source("owner/name@..").unwrap_err();
        assert_eq!(error.message, "unsafe pack revision: '..'");
        let error = parse_source("owner/name@/abs").unwrap_err();
        assert!(error.message.starts_with("unsafe pack revision:"));
        let source = parse_source("owner/name@").unwrap();
        assert_eq!(source.revision, "main");
    }

    fn make_valid_manifest(root: &Path) -> Value {
        let pack = write_pack(
            root,
            "demo",
            &[("heads.pt", b"weights"), ("metadata.json", b"{}")],
        );
        json!({"schema_version": "1", "packs": [pack]})
    }

    #[test]
    fn verify_manifest_accepts_valid_unsigned() {
        let root = temp_dir("valid");
        let manifest = make_valid_manifest(&root);
        write_manifest(&root, &manifest);
        let verified = verify_manifest(&root, false).unwrap();
        assert_eq!(verified.schema_version, "1");
        assert_eq!(verified.pack_names(), vec!["demo".to_string()]);
        assert!(verified.signature.is_none());
        // With require_signature=true, unsigned fails.
        let error = verify_manifest(&root, true).unwrap_err();
        assert_eq!(error.message, "pack signature: pack manifest is unsigned");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verify_manifest_rejects_missing_and_invalid_json() {
        let root = temp_dir("missing");
        let error = verify_manifest(&root, false).unwrap_err();
        assert!(error.message.contains("manifest.json is missing in"));
        fs::write(root.join(MANIFEST_FILENAME), b"{not json").unwrap();
        let error = verify_manifest(&root, false).unwrap_err();
        assert!(error.message.starts_with("manifest.json is not valid JSON"));
        fs::write(root.join(MANIFEST_FILENAME), b"[]").unwrap();
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "manifest.json must be an object");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verify_manifest_rejects_bad_schema_and_empty_packs() {
        let root = temp_dir("schema");
        write_manifest(&root, &json!({"schema_version": "2", "packs": []}));
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "unsupported manifest schema_version: '2'");
        write_manifest(&root, &json!({"schema_version": "1", "packs": []}));
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "manifest has no packs");
        write_manifest(&root, &json!({"schema_version": 1, "packs": []}));
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "unsupported manifest schema_version: 1");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verify_manifest_rejects_unsafe_names_and_files() {
        let root = temp_dir("unsafe");
        write_manifest(&root, &json!({"schema_version": "1", "packs": ["demo"]}));
        let error = verify_manifest(&root, false).unwrap_err();
        assert!(error.message.starts_with("pack entry must be an object"));

        write_manifest(
            &root,
            &json!({"schema_version": "1", "packs": [{"name": "../evil", "files": {"a": {"sha256": sha256_hex(b"x")}}}]}),
        );
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "unsafe pack name in manifest: '../evil'");

        write_manifest(
            &root,
            &json!({"schema_version": "1", "packs": [{"name": "demo", "files": {}}]}),
        );
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "pack 'demo' has no files in manifest");

        write_manifest(
            &root,
            &json!({"schema_version": "1", "packs": [{"name": "demo", "files": {"../evil": {"sha256": sha256_hex(b"x")}}}]}),
        );
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(
            error.message,
            "unsafe pack file name in manifest: '../evil'"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verify_manifest_rejects_bad_sha_missing_file_and_mismatch() {
        let root = temp_dir("sha");
        write_manifest(
            &root,
            &json!({"schema_version": "1", "packs": [{"name": "demo", "files": {"heads.pt": {"sha256": "XYZ"}}}]}),
        );
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "invalid sha256 in manifest: heads.pt");

        write_manifest(
            &root,
            &json!({"schema_version": "1", "packs": [{"name": "demo", "files": {"heads.pt": {"sha256": sha256_hex(b"x")}}}]}),
        );
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "pack file is missing: heads.pt");

        let pack = write_pack(&root, "demo", &[("heads.pt", b"actual")]);
        let manifest = json!({"schema_version": "1", "packs": [pack]});
        let mut tampered = manifest.clone();
        tampered["packs"][0]["files"]["heads.pt"]["sha256"] = json!(sha256_hex(b"other"));
        write_manifest(&root, &tampered);
        let error = verify_manifest(&root, false).unwrap_err();
        assert_eq!(error.message, "sha256 mismatch: heads.pt");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verify_manifest_checks_signature() {
        let root = temp_dir("signed");
        let manifest = make_valid_manifest(&root);
        let signing = generate_signing_key();
        let signed = sign_manifest(&manifest, &signing).unwrap();
        write_manifest(&root, &signed);
        // Default keyring does not include this fresh key → unknown key error.
        let error = verify_manifest(&root, false).unwrap_err();
        assert!(error
            .message
            .starts_with("pack signature: unknown pack signing key: "));
        // Signature alg remains Ed25519.
        assert_eq!(signed["signature"]["alg"], SIGNATURE_ALG);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_pack_downloads_on_miss_and_uses_cache() {
        let base = temp_dir("resolve-cache");
        let downloads = std::sync::Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let downloads_clone = downloads.clone();
        let downloader: Downloader = Box::new(move |source, local_dir, patterns| {
            downloads_clone
                .lock()
                .unwrap()
                .push((source.repo.clone(), source.revision.clone()));
            assert_eq!(
                patterns,
                vec!["manifest.json".to_string(), "packs/*/*".to_string()]
            );
            let manifest = make_valid_manifest(local_dir);
            write_manifest(local_dir, &manifest);
            Ok(())
        });
        let packs = resolve_pack("owner/name@main", Some(&base), Some(&downloader)).unwrap();
        assert!(packs.ends_with("packs"));
        assert!(base
            .join("owner--name")
            .join("main")
            .join("manifest.json")
            .is_file());
        assert_eq!(downloads.lock().unwrap().len(), 1);

        // Second call hits cache; downloader not invoked again.
        let packs_again = resolve_pack("owner/name@main", Some(&base), Some(&downloader)).unwrap();
        assert_eq!(packs, packs_again);
        assert_eq!(downloads.lock().unwrap().len(), 1);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_pack_redownloads_corrupted_cache_and_refuses_symlink() {
        let base = temp_dir("resolve-corrupt");
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let calls_clone = calls.clone();
        let downloader: Downloader = Box::new(move |_source, local_dir, _patterns| {
            calls_clone.fetch_add(1, Ordering::SeqCst);
            let manifest = make_valid_manifest(local_dir);
            write_manifest(local_dir, &manifest);
            Ok(())
        });
        let packs = resolve_pack("owner/name", Some(&base), Some(&downloader)).unwrap();
        assert!(packs.is_dir());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Corrupt the cached pack file; next resolve re-downloads once.
        let pack_file = base
            .join("owner--name")
            .join("main")
            .join("packs")
            .join("demo")
            .join("heads.pt");
        fs::write(&pack_file, b"corrupted").unwrap();
        let packs = resolve_pack("owner/name", Some(&base), Some(&downloader)).unwrap();
        assert!(packs.is_dir());
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Symlinked cache repo dir pointing outside the cache is rejected by target().
        let outside = temp_dir("resolve-outside");
        let repo_link = base.join("owner--name");
        fs::remove_dir_all(&repo_link).unwrap();
        #[cfg(unix)]
        {
            fs::create_dir_all(outside.join("main")).unwrap();
            std::os::unix::fs::symlink(&outside, &repo_link).unwrap();
            let error = resolve_pack("owner/name", Some(&base), Some(&downloader)).unwrap_err();
            assert!(error.message.starts_with("pack target escapes cache"));
            fs::remove_file(&repo_link).unwrap();

            // Symlinked revision inside the cache is refused when destructive re-download runs.
            fs::create_dir_all(
                base.join("owner--name")
                    .join("v1")
                    .join("packs")
                    .join("demo"),
            )
            .unwrap();
            write_manifest(
                &base.join("owner--name").join("v1"),
                &make_valid_manifest(&base.join("owner--name").join("v1")),
            );
            fs::write(
                base.join("owner--name")
                    .join("v1")
                    .join("packs")
                    .join("demo")
                    .join("heads.pt"),
                b"corrupted",
            )
            .unwrap();
            std::os::unix::fs::symlink(
                base.join("owner--name").join("v1"),
                base.join("owner--name").join("main"),
            )
            .unwrap();
            let error = resolve_pack("owner/name", Some(&base), Some(&downloader)).unwrap_err();
            assert!(error
                .message
                .starts_with("refusing to modify symlinked cache"));
        }
        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn default_downloader_reports_backend_unavailable() {
        let base = temp_dir("resolve-default");
        let error = resolve_pack("owner/name", Some(&base), None).unwrap_err();
        assert_eq!(error.code, crate::error::ErrorCode::BackendUnavailable);
        assert!(error.message.contains("no pack downloader configured"));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_pack_rejects_escaping_target() {
        let base = temp_dir("escape");
        let source = parse_source("owner/name@..").unwrap_err();
        assert!(source.message.starts_with("unsafe pack revision"));
        let error = resolve_pack("a/b/c", Some(&base), None).unwrap_err();
        assert!(error.message.contains("must look like owner/name"));
        let _ = fs::remove_dir_all(&base);
    }
}
