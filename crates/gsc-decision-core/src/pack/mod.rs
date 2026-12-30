//! Pack 层：checkpoint 查找、清单校验、Ed25519 签名与共享索引。
//!
//! 行为真源：参考实现 `~/code/tools/decision-cascade`（v1.16.4）的
//! `src/packs_hub.py`、`src/pack_signing.py`、`src/heads_index.py` 与
//! `api/server/service.py` 的 `_find_checkpoint`/`warmup` 段。
//!
//! 模块：
//! - [`signing`]：Ed25519 清单签名/验签、内置公钥、紧凑排序 JSON；
//! - [`manifest`]：`manifest.json` 校验、`owner/name[@revision]` 缓存解析；
//! - [`index`]：多 worker 共享 checkpoint 选择索引（flock + 原子写）；
//! - [`metadata`]：本地 checkpoint 查找顺序、`warmup`、`UntrainedPolicy`。
//!
//! 契约锚：REQ-PACK-LAYOUT-1、REQ-PACK-RESOLVE-2、REQ-PACK-SIGN-3、
//! REQ-PACK-INDEX-4、REQ-LIB-EMBED-1。

pub mod index;
pub mod manifest;
pub mod metadata;
pub mod signing;

use std::path::{Path, PathBuf};

use crate::error::{ErrorCode, GscDecisionError};

pub use index::{
    SharedHeadsIndex, DEFAULT_MAX_ENTRIES as HEADS_INDEX_DEFAULT_MAX_ENTRIES,
    INDEX_FILENAME as HEADS_INDEX_FILENAME, INDEX_VERSION as HEADS_INDEX_VERSION,
    LOCK_FILENAME as HEADS_INDEX_LOCK_FILENAME, LOCK_TIMEOUT_SECONDS as HEADS_INDEX_LOCK_TIMEOUT,
    SHA_LIMIT_BYTES as HEADS_INDEX_SHA_LIMIT_BYTES,
};
pub use manifest::{
    cache_dir as pack_cache_dir, parse_source, resolve_pack, verify_manifest, Downloader, Manifest,
    ManifestFile, ManifestPack, PackSource, ALLOW_PATTERNS as PACK_ALLOW_PATTERNS,
    CURRENT_FILE as PACK_CURRENT_FILE, DEFAULT_CACHE_SUBDIR as PACK_DEFAULT_CACHE_SUBDIR,
    HISTORY_FILE as PACK_HISTORY_FILE, MANIFEST_FILENAME, REPO_FILE as PACK_REPO_FILE,
    SCHEMA_VERSION as MANIFEST_SCHEMA_VERSION,
};
pub use metadata::{
    checkpoint_paths, find_checkpoint, metadata_signature, pack_dirs, pack_require_signature,
    template_matches, validate_choice_head, warmup, UntrainedPolicy, WarmupReport,
};
pub use signing::{
    canonical_json, canonical_payload, generate_signing_key, key_id, load_private_key,
    load_public_keys, load_public_keys_from_env, parse_private_key, parse_public_key,
    private_key_pem, public_key_pem, public_key_text, require_signatures, require_signatures_from,
    sign_manifest, verify_manifest_signature, KEY_ID_BYTES, PINNED_PUBKEYS, SIGNATURE_ALG,
    SIGNATURE_FIELD,
};

/// 构造 422 `REQUEST_INVALID` 错误（pack 层参数/文件校验失败）。
pub(crate) fn err_request(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

/// 构造 500 `INTERNAL` 错误（pack 层 IO/编码失败）。
pub(crate) fn err_internal(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::Internal, message)
}

/// 构造 502 `BACKEND_UNAVAILABLE` 错误（缺省下载器/外部依赖不可用）。
pub(crate) fn err_backend_unavailable(
    backend: &str,
    message: impl Into<String>,
) -> GscDecisionError {
    GscDecisionError::new(
        ErrorCode::BackendUnavailable,
        format!("{backend}: {}", message.into()),
    )
    .with_extra("backend", serde_json::Value::String(backend.to_string()))
}

/// 展开路径开头的 `~`（`~/x` / 单独的 `~`）；不访问文件系统。
pub(crate) fn expand_user_path(value: &str) -> PathBuf {
    let trimmed = value.trim();
    if trimmed == "~" {
        if let Some(home) = home_dir() {
            return home;
        }
        return PathBuf::from(trimmed);
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(trimmed)
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return Some(PathBuf::from(home));
            }
        }
        None
    }
    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.is_empty() {
                return Some(PathBuf::from(profile));
            }
        }
        None
    }
    #[cfg(not(any(unix, windows)))]
    {
        std::env::var("HOME").ok().map(PathBuf::from)
    }
}

/// 解析为绝对路径：存在时 canonicalize，否则拼接当前目录后返回原路径。
pub(crate) fn resolve_path(path: &Path) -> PathBuf {
    if let Ok(resolved) = std::fs::canonicalize(path) {
        return resolved;
    }
    if path.is_absolute() {
        return path.to_path_buf();
    }
    match std::env::current_dir() {
        Ok(cwd) => cwd.join(path),
        Err(_) => path.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "gsc-pack-mod-{}-{}-{}",
            tag,
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn expand_user_path_handles_tilde_and_plain() {
        let expanded = expand_user_path("~/a/b");
        if let Some(home) = home_dir() {
            assert_eq!(expanded, home.join("a/b"));
            assert_eq!(expand_user_path("~"), home);
        }
        assert_eq!(
            expand_user_path("relative/path"),
            PathBuf::from("relative/path")
        );
        assert_eq!(expand_user_path("/abs/path"), PathBuf::from("/abs/path"));
    }

    #[test]
    fn error_constructors_map_codes_and_envelope() {
        let request = err_request("bad");
        assert_eq!(request.code, ErrorCode::RequestInvalid);
        let internal = err_internal("boom");
        assert_eq!(internal.code, ErrorCode::Internal);
        let unavailable = err_backend_unavailable("pack-downloader", "missing");
        assert_eq!(unavailable.code, ErrorCode::BackendUnavailable);
        assert!(unavailable.message.starts_with("pack-downloader: missing"));
    }

    #[test]
    fn resolve_path_uses_cwd_for_relative_missing_path() {
        let dir = temp_dir("resolve");
        let resolved = resolve_path(&dir);
        assert!(resolved.is_absolute());
        assert_eq!(resolved, fs::canonicalize(&dir).unwrap());
        let missing = dir.join("missing");
        let resolved_missing = resolve_path(&missing);
        assert!(resolved_missing.is_absolute());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reexports_expose_pack_api() {
        // Compile-time check the public surface is reachable from the module root.
        let _: fn(&str) -> Result<PackSource, GscDecisionError> = parse_source;
        let _: fn(&Path, bool) -> Result<Manifest, GscDecisionError> = verify_manifest;
        let _: fn(&Path, usize, bool) -> Result<SharedHeadsIndex, GscDecisionError> =
            SharedHeadsIndex::new;
        let _ = SIGNATURE_ALG;
        let _ = PINNED_PUBKEYS;
        let _ = MANIFEST_SCHEMA_VERSION;
    }
}
