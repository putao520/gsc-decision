//! 本地 checkpoint 查找：`<dir>/*/metadata.json`、`<dir>/*.pt` 与 `warmup`。
//!
//! 逐字对齐参考实现 `api/server/service.py` 的 `_pack_dirs`、`_checkpoint_paths`、
//! `_find_checkpoint`、`_template_matches`、`_encoder_matches`、`warmup` 与
//! `resolve_untrained_policy`（v1.16.4）。
//!
//! 契约锚：REQ-PACK-RESOLVE-2、REQ-PACK-LAYOUT-1。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use serde_json::Value;

use crate::error::{ErrorCode, GscDecisionError};
use crate::pack::index::SharedHeadsIndex;
use crate::pack::{err_request, resolve_path, signing::require_signatures};
use crate::question::{questions_signature, spec_from_dict, template_signature, QuestionSpec};

/// 未训练头策略（`DECISION_UNTRAINED`）。
///
/// `auto` 由 [`UntrainedPolicy::parse_with_checkpoint_dir`] 解析：显式
/// `DECISION_CHECKPOINT_DIR` 时取 `Refuse`，否则 `Allow`（与参考实现
/// `resolve_untrained_policy` 一致，不依赖文件系统）。
///
/// 契约锚：REQ-PACK-RESOLVE-2-AC05。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UntrainedPolicy {
    /// 允许未训练头（响应带 `trained: false`）。
    Allow,
    /// 拒绝请求（`UNTRAINED_HEADS`）。
    Refuse,
    /// 交由级联升级到外部模型；无级联时等同 `refuse`。
    Fallback,
}

impl UntrainedPolicy {
    /// 解析策略值；`auto` 检查当前进程是否设置 `DECISION_CHECKPOINT_DIR`。
    pub fn parse(value: &str) -> Result<Self, GscDecisionError> {
        let explicit = std::env::var_os("DECISION_CHECKPOINT_DIR").is_some();
        Self::parse_with_checkpoint_dir(value, explicit)
    }

    /// 解析策略值；`checkpoint_dir_explicit` 表示 `DECISION_CHECKPOINT_DIR` 已显式设置。
    ///
    /// `value` 去除空白并转小写；`auto` 按显式 checkpoint 目录决定，其余非法值报错。
    pub fn parse_with_checkpoint_dir(
        value: &str,
        checkpoint_dir_explicit: bool,
    ) -> Result<Self, GscDecisionError> {
        let normalized = value.trim().to_lowercase();
        match normalized.as_str() {
            "auto" => Ok(if checkpoint_dir_explicit {
                UntrainedPolicy::Refuse
            } else {
                UntrainedPolicy::Allow
            }),
            "allow" => Ok(UntrainedPolicy::Allow),
            "refuse" => Ok(UntrainedPolicy::Refuse),
            "fallback" => Ok(UntrainedPolicy::Fallback),
            _ => Err(err_request(format!(
                "DECISION_UNTRAINED must be one of ('allow', 'refuse', 'fallback', 'auto'), got '{normalized}'"
            ))),
        }
    }

    /// 从环境变量 `DECISION_UNTRAINED` 解析（缺省 `auto`）。
    pub fn from_env() -> Result<Self, GscDecisionError> {
        let raw = std::env::var("DECISION_UNTRAINED").unwrap_or_else(|_| "auto".to_string());
        Self::parse(&raw)
    }

    /// 线缆/配置字符串。
    pub fn as_str(&self) -> &'static str {
        match self {
            UntrainedPolicy::Allow => "allow",
            UntrainedPolicy::Refuse => "refuse",
            UntrainedPolicy::Fallback => "fallback",
        }
    }
}

/// warmup 报告：加载数与跳过明细。
///
/// 契约锚：REQ-PACK-RESOLVE-2-AC06。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WarmupReport {
    /// 成功加载的 checkpoint 数（去重后）。
    pub loaded: usize,
    /// 检查的路径总数。
    pub checked: usize,
    /// 成功加载的 checkpoint 路径（按检查顺序）。
    pub loaded_paths: Vec<PathBuf>,
    /// 跳过项：`<path>: <reason>`。
    pub skipped: Vec<String>,
}

impl WarmupReport {
    /// 合并另一个报告（批量加载时使用）。
    pub fn merge(&mut self, other: WarmupReport) {
        self.loaded += other.loaded;
        self.checked += other.checked;
        self.loaded_paths.extend(other.loaded_paths);
        self.skipped.extend(other.skipped);
    }
}

fn encoder_matches(pack_encoder: Option<&str>, service_encoder: Option<&str>) -> bool {
    let current = match service_encoder {
        Some(value) if !value.trim().is_empty() => value,
        _ => return true,
    };
    let pack = match pack_encoder {
        Some(value) if !value.trim().is_empty() => value,
        _ => return true,
    };
    let normalize = |value: &str| -> String {
        value
            .trim()
            .to_lowercase()
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("")
            .to_string()
    };
    normalize(current) == normalize(pack)
}

fn read_metadata(pack: &Path) -> Option<Value> {
    let metadata_path = pack.join("metadata.json");
    let text = match fs::read_to_string(&metadata_path) {
        Ok(text) => text,
        Err(_) => return None,
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(value) if value.is_object() => Some(value),
        Ok(_) => {
            eprintln!(
                "cannot read pack metadata {}: not an object",
                metadata_path.display()
            );
            None
        }
        Err(_) => {
            eprintln!("cannot read pack metadata {}", metadata_path.display());
            None
        }
    }
}

/// 包目录：`<dir>/*/metadata.json`（且同目录有 `heads.pt`），根目录自身有
/// `metadata.json`+`heads.pt` 时插到最前。
///
/// 对应 `service.py::_pack_dirs`；隐藏目录同样参与匹配（与 pathlib.glob 一致）。
/// 契约锚：REQ-PACK-LAYOUT-1-AC04。
pub fn pack_dirs(checkpoint_dir: &Path) -> Vec<PathBuf> {
    if !checkpoint_dir.is_dir() {
        return Vec::new();
    }
    let mut packs: Vec<PathBuf> = Vec::new();
    let entries = match fs::read_dir(checkpoint_dir) {
        Ok(entries) => entries,
        Err(_) => return Vec::new(),
    };
    let mut metadata_paths: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let metadata = entry.path().join("metadata.json");
        if metadata.is_file() {
            metadata_paths.push(metadata);
        }
    }
    metadata_paths.sort();
    for metadata in metadata_paths {
        let Some(parent) = metadata.parent() else {
            continue;
        };
        if parent.join("heads.pt").is_file() {
            packs.push(parent.to_path_buf());
        }
    }
    if checkpoint_dir.join("heads.pt").is_file() && checkpoint_dir.join("metadata.json").is_file() {
        packs.insert(0, checkpoint_dir.to_path_buf());
    }
    packs
}

/// 全部候选 checkpoint：`<dir>/*.pt` + 包目录的 `heads.pt`，按解析路径去重保序。
///
/// 对应 `service.py::_checkpoint_paths`。
/// 契约锚：REQ-PACK-LAYOUT-1-AC05。
pub fn checkpoint_paths(checkpoint_dir: &Path) -> Vec<PathBuf> {
    if !checkpoint_dir.is_dir() {
        return Vec::new();
    }
    let mut paths: Vec<PathBuf> = Vec::new();
    let entries = match fs::read_dir(checkpoint_dir) {
        Ok(entries) => entries,
        Err(_) => return Vec::new(),
    };
    let mut root_pts: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name_matches = path
            .file_name()
            .map(|name| name.to_string_lossy().ends_with(".pt"))
            .unwrap_or(false);
        if name_matches {
            root_pts.push(path);
        }
    }
    root_pts.sort();
    paths.extend(root_pts);
    for pack in pack_dirs(checkpoint_dir) {
        paths.push(pack.join("heads.pt"));
    }
    let mut unique: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    for path in paths {
        let key = resolve_path(&path);
        if seen.insert(key) {
            unique.push(path);
        }
    }
    unique
}

/// 包 metadata 的模板签名是否与请求匹配（choice 忽略 options，score 保留 levels）。
///
/// 对应 `service.py::_template_matches`。
/// 契约锚：REQ-PACK-RESOLVE-2-AC07。
pub fn template_matches(metadata: &Value, template: &str) -> bool {
    let Some(stored) = metadata.get("questions").and_then(Value::as_object) else {
        return false;
    };
    if stored.is_empty() {
        return false;
    }
    let mut specs: IndexMap<String, QuestionSpec> = IndexMap::new();
    for (name, data) in stored {
        if !data.is_object() {
            continue;
        }
        match spec_from_dict(data) {
            Ok(spec) => {
                specs.insert(name.clone(), spec);
            }
            Err(_) => return false,
        }
    }
    !specs.is_empty() && template_signature(&specs) == template
}

fn metadata_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().map(|raw| raw as i64))
            .or_else(|| number.as_f64().map(|raw| raw as i64)),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn scanner_mtime_ns(root: &Path) -> Option<i64> {
    let metadata = fs::metadata(root).ok()?;
    let modified = metadata.modified().ok()?;
    let duration = modified.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some(duration.as_nanos() as i64)
}

/// 查找匹配问题签名的 checkpoint；顺序逐字对齐 `service.py::_find_checkpoint`。
///
/// 顺序：`<dir>/<signature>.pt` → 共享索引 → 遍历包（精确签名优先、模板匹配
/// 其次、编码器尾段匹配优先；dim 不符记录为 fallback）→ fallback 包 →
/// `<dir>/*/<signature>.pt` 兜底。命中索引时同步回写（失败仅告警）。
///
/// 契约锚：REQ-PACK-RESOLVE-2-AC08。
pub fn find_checkpoint(
    checkpoint_dir: &Path,
    questions: &IndexMap<String, QuestionSpec>,
    dim: usize,
    choice_head: &str,
    encoder_name: Option<&str>,
    index: Option<&SharedHeadsIndex>,
) -> Option<PathBuf> {
    if !checkpoint_dir.is_dir() {
        return None;
    }
    let signature = questions_signature(questions);
    let direct = checkpoint_dir.join(format!("{signature}.pt"));
    if direct.is_file() {
        return Some(direct);
    }
    let index_key = index.map(|_shared| {
        SharedHeadsIndex::make_key(
            checkpoint_dir,
            &signature,
            Some(dim),
            choice_head,
            encoder_name,
        )
    });
    if let (Some(shared), Some(key)) = (index, index_key.as_deref()) {
        if let Some(cached) = shared.lookup(key, checkpoint_dir) {
            return Some(cached);
        }
    }
    let scan_mtime = scanner_mtime_ns(checkpoint_dir);
    let template = if choice_head == "option_scoring" {
        Some(template_signature(questions))
    } else {
        None
    };
    let mut fallback: Option<PathBuf> = None;
    let mut compatible: Vec<(bool, PathBuf, Option<String>)> = Vec::new();
    let mut matched_by_template: Vec<PathBuf> = Vec::new();
    for pack in pack_dirs(checkpoint_dir) {
        let payload = match read_metadata(&pack) {
            Some(payload) => payload,
            None => continue,
        };
        let stored_signature = payload.get("questions_signature").and_then(Value::as_str);
        let by_template = stored_signature != Some(signature.as_str());
        if by_template {
            let template_payload = match template.as_deref() {
                Some(expected) if template_matches(&payload, expected) => expected,
                _ => continue,
            };
            let _ = template_payload;
            matched_by_template.push(pack.clone());
        }
        if let Some(pack_dim_value) = payload.get("feature_dim") {
            if !pack_dim_value.is_null() {
                let pack_dim = metadata_int(pack_dim_value);
                if pack_dim != Some(dim as i64) {
                    fallback.get_or_insert_with(|| pack.join("heads.pt"));
                    continue;
                }
            }
        }
        let encoder = payload
            .get("encoder")
            .and_then(Value::as_str)
            .map(str::to_string);
        compatible.push((by_template, pack, encoder));
    }
    let mut chosen: Option<PathBuf> = None;
    for group in [false, true] {
        for (by_template, pack, encoder) in &compatible {
            if *by_template == group && encoder_matches(encoder.as_deref(), encoder_name) {
                chosen = Some(pack.join("heads.pt"));
                break;
            }
        }
        if chosen.is_some() {
            break;
        }
    }
    if chosen.is_none() {
        for group in [false, true] {
            if let Some((_, pack, _)) = compatible.iter().find(|(flag, _, _)| *flag == group) {
                chosen = Some(pack.join("heads.pt"));
                break;
            }
        }
    }
    if chosen.is_none() && fallback.is_some() {
        chosen = fallback;
    }
    if chosen.is_none() {
        let mut nested: Vec<PathBuf> = Vec::new();
        if let Ok(entries) = fs::read_dir(checkpoint_dir) {
            for entry in entries.flatten() {
                let candidate = entry.path().join(format!("{signature}.pt"));
                if candidate.is_file() {
                    nested.push(candidate);
                }
            }
        }
        nested.sort();
        chosen = nested.into_iter().next();
    }
    if let Some(path) = &chosen {
        if let Some(parent) = path.parent() {
            if matched_by_template.iter().any(|pack| pack == parent) {
                eprintln!(
                    "checkpoint {} selected by question template {}",
                    path.display(),
                    template.as_deref().unwrap_or("")
                );
                if matched_by_template.len() > 1 {
                    let names: Vec<String> = matched_by_template
                        .iter()
                        .filter_map(|pack| {
                            pack.file_name()
                                .map(|name| name.to_string_lossy().to_string())
                        })
                        .collect();
                    eprintln!(
                        "multiple packs match template {}: {:?}",
                        template.as_deref().unwrap_or(""),
                        names
                    );
                }
            }
        }
    }
    if let (Some(path), Some(shared), Some(key)) = (&chosen, index, index_key.as_deref()) {
        if let Err(error) = shared.store(key, checkpoint_dir, path, scan_mtime) {
            eprintln!(
                "cannot update heads index {}: {}",
                shared.path().display(),
                error.message
            );
        }
    }
    chosen
}

/// 启动时预热 checkpoint：编码器不匹配、加载失败、dim/choice_head 不匹配跳过；
/// 同一问题签名只保留先加载者（对应 `service.py::warmup`）。
///
/// `load(path, expected_dim)` 返回实际加载的 dim（成功）或错误；warmup 不直接
/// 加载 heads，由调用方注入（共享缓存/去重由回调或调用方负责）。choice_head
/// 通过伴随 `metadata.json` 的 `choice_head` 字段（若存在）预检。
///
/// 契约锚：REQ-PACK-RESOLVE-2-AC06。
pub fn warmup(
    paths: &[PathBuf],
    expected_dim: usize,
    choice_head: &str,
    encoder_name: Option<&str>,
    load: &mut dyn FnMut(&Path, usize) -> Result<usize, GscDecisionError>,
) -> WarmupReport {
    let mut report = WarmupReport::default();
    let mut seen: HashSet<String> = HashSet::new();
    for path in paths {
        report.checked += 1;
        let mut metadata_payload: Option<Value> = None;
        if path
            .file_name()
            .map(|name| name == "heads.pt")
            .unwrap_or(false)
        {
            let metadata = path
                .parent()
                .map(|parent| parent.join("metadata.json"))
                .unwrap_or_else(|| PathBuf::from("metadata.json"));
            if metadata.is_file() {
                let payload = match fs::read_to_string(&metadata)
                    .ok()
                    .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                {
                    Some(value) if value.is_object() => value,
                    _ => Value::Object(serde_json::Map::new()),
                };
                let pack_encoder = payload.get("encoder").and_then(Value::as_str);
                if !encoder_matches(pack_encoder, encoder_name) {
                    report.skipped.push(format!(
                        "{}: encoder={}, service encoder={}",
                        path.display(),
                        payload
                            .get("encoder")
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "None".to_string()),
                        encoder_name.unwrap_or("None")
                    ));
                    eprintln!(
                        "skip checkpoint {}: encoder={}, service encoder={}",
                        path.display(),
                        payload
                            .get("encoder")
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "None".to_string()),
                        encoder_name.unwrap_or("None")
                    );
                    continue;
                }
                if let Some(stored_choice) = payload.get("choice_head").and_then(Value::as_str) {
                    if !stored_choice.is_empty() && stored_choice != choice_head {
                        report.skipped.push(format!(
                            "{}: choice_head={stored_choice}, service choice_head={choice_head}",
                            path.display()
                        ));
                        eprintln!(
                            "skip checkpoint {}: choice_head={}, service choice_head={}",
                            path.display(),
                            stored_choice,
                            choice_head
                        );
                        continue;
                    }
                }
                metadata_payload = Some(payload);
            }
        }
        let actual_dim = match load(path, expected_dim) {
            Ok(dim) => dim,
            Err(error) => {
                report.skipped.push(format!(
                    "{}: cannot load checkpoint ({})",
                    path.display(),
                    error.message
                ));
                eprintln!(
                    "cannot load checkpoint {}: {}",
                    path.display(),
                    error.message
                );
                continue;
            }
        };
        if actual_dim != expected_dim {
            report.skipped.push(format!(
                "{}: dim={actual_dim}, service dim={expected_dim}",
                path.display()
            ));
            eprintln!(
                "skip checkpoint {}: dim={}, service dim={}",
                path.display(),
                actual_dim,
                expected_dim
            );
            continue;
        }
        let signature = metadata_payload
            .as_ref()
            .and_then(|payload| payload.get("questions_signature"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                path.file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .filter(|stem| stem != "heads")
            })
            .unwrap_or_else(|| path.display().to_string());
        let key = format!("{actual_dim}:{signature}");
        if !seen.insert(key) {
            report.skipped.push(format!(
                "{}: questions signature {signature} is already served",
                path.display()
            ));
            eprintln!(
                "skip checkpoint {}: questions signature {} is already served",
                path.display(),
                signature
            );
            continue;
        }
        report.loaded += 1;
        report.loaded_paths.push(path.clone());
    }
    report
}

/// 解析问题签名（辅助：从 metadata JSON 取 `questions_signature`）。
pub fn metadata_signature(metadata: &Value) -> Option<String> {
    metadata
        .get("questions_signature")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// `DECISION_PACK_REQUIRE_SIGNATURE` 的布尔值（供 pack 层统一读取）。
pub fn pack_require_signature() -> bool {
    require_signatures()
}

/// 校验 `choice_head` 是否受支持（`"linear"` / `"option_scoring"`）。
pub fn validate_choice_head(choice_head: &str) -> Result<(), GscDecisionError> {
    if matches!(choice_head, "linear" | "option_scoring") {
        Ok(())
    } else {
        Err(GscDecisionError::new(
            ErrorCode::RequestInvalid,
            format!("choice_head must be one of ('linear', 'option_scoring'), got '{choice_head}'"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::QuestionSpec;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "gsc-pack-meta-{}-{}-{}",
            tag,
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn questions() -> IndexMap<String, QuestionSpec> {
        let mut map = IndexMap::new();
        map.insert(
            "sentiment".to_string(),
            QuestionSpec::Noul {
                instructions: "Is it positive?".to_string(),
                criteria: None,
            },
        );
        map
    }

    fn write_pack(root: &Path, name: &str, metadata: &Value) {
        let pack = root.join(name);
        fs::create_dir_all(&pack).unwrap();
        fs::write(pack.join("heads.pt"), b"weights").unwrap();
        fs::write(
            pack.join("metadata.json"),
            serde_json::to_vec_pretty(metadata).unwrap(),
        )
        .unwrap();
    }

    fn matching_metadata(signature: &str, dim: usize, encoder: Option<&str>) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("feature_dim".to_string(), json!(dim));
        map.insert("questions_signature".to_string(), json!(signature));
        map.insert(
            "questions".to_string(),
            json!({"sentiment": {"type": "noul", "instructions": "Is it positive?"}}),
        );
        if let Some(encoder) = encoder {
            map.insert("encoder".to_string(), json!(encoder));
        }
        Value::Object(map)
    }

    #[test]
    fn pack_dirs_and_checkpoint_paths_order_and_dedupe() {
        let root = temp_dir("dirs");
        let signature = questions_signature(&questions());
        write_pack(&root, "b", &matching_metadata(&signature, 8, None));
        write_pack(&root, "a", &matching_metadata(&signature, 8, None));
        // A directory without heads.pt is not a pack.
        fs::create_dir_all(root.join("no-heads")).unwrap();
        fs::write(root.join("no-heads").join("metadata.json"), b"{}").unwrap();
        // A root flat checkpoint.
        fs::write(root.join("flat.pt"), b"x").unwrap();
        let dirs = pack_dirs(&root);
        assert_eq!(dirs, vec![root.join("a"), root.join("b")]);

        // Root pack inserted first.
        fs::write(root.join("heads.pt"), b"root").unwrap();
        fs::write(root.join("metadata.json"), b"{}").unwrap();
        let dirs = pack_dirs(&root);
        assert_eq!(dirs[0], root);

        let paths = checkpoint_paths(&root);
        assert_eq!(paths[0], root.join("flat.pt"));
        assert_eq!(paths[1], root.join("heads.pt"));
        let resolved: Vec<PathBuf> = paths.iter().map(|p| resolve_path(p)).collect();
        let unique: HashSet<&PathBuf> = resolved.iter().collect();
        assert_eq!(unique.len(), paths.len());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn template_matches_ignores_choice_options() {
        let template_questions = {
            let mut map = IndexMap::new();
            map.insert(
                "route".to_string(),
                QuestionSpec::Choice {
                    instructions: "Pick one".to_string(),
                    options: Vec::new(),
                    criteria: None,
                },
            );
            map
        };
        let template = template_signature(&template_questions);
        let metadata = json!({
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "options": ["a", "b"]
                }
            }
        });
        assert!(template_matches(&metadata, &template));
        assert!(!template_matches(&json!({}), &template));
        assert!(!template_matches(&json!({"questions": {}}), &template));
        let invalid = json!({"questions": {"route": {"type": "bogus"}}});
        assert!(!template_matches(&invalid, &template));
        let different = json!({"questions": {"route": {"type": "choice", "instructions": "Other", "options": ["a"]}}});
        assert!(!template_matches(&different, &template));
    }

    #[test]
    fn find_checkpoint_direct_signature_wins() {
        let root = temp_dir("direct");
        let signature = questions_signature(&questions());
        fs::write(root.join(format!("{signature}.pt")), b"direct").unwrap();
        write_pack(&root, "a", &matching_metadata(&signature, 8, Some("gpt2")));
        let found = find_checkpoint(&root, &questions(), 8, "linear", Some("gpt2"), None).unwrap();
        assert_eq!(found, root.join(format!("{signature}.pt")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn find_checkpoint_prefers_encoder_match_and_exact_signature() {
        let root = temp_dir("encoder");
        let signature = questions_signature(&questions());
        write_pack(
            &root,
            "a-distil",
            &matching_metadata(&signature, 8, Some("public-distilgpt2")),
        );
        write_pack(
            &root,
            "b-gpt2",
            &matching_metadata(&signature, 8, Some("openai-community/gpt2")),
        );
        let found = find_checkpoint(&root, &questions(), 8, "linear", Some("gpt2"), None).unwrap();
        assert_eq!(found, root.join("b-gpt2").join("heads.pt"));
        // Alias forms match via last segment; without encoder, first compatible wins.
        let found = find_checkpoint(
            &root,
            &questions(),
            8,
            "linear",
            Some("public-distilgpt2"),
            None,
        )
        .unwrap();
        assert_eq!(found, root.join("a-distil").join("heads.pt"));
        let found = find_checkpoint(&root, &questions(), 8, "linear", None, None).unwrap();
        assert_eq!(found, root.join("a-distil").join("heads.pt"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn find_checkpoint_dim_mismatch_falls_back() {
        let root = temp_dir("dim");
        let signature = questions_signature(&questions());
        write_pack(
            &root,
            "a-wrong-dim",
            &matching_metadata(&signature, 768, None),
        );
        write_pack(
            &root,
            "b-right-dim",
            &matching_metadata(&signature, 8, None),
        );
        let found = find_checkpoint(&root, &questions(), 8, "linear", None, None).unwrap();
        assert_eq!(found, root.join("b-right-dim").join("heads.pt"));

        // Only mismatched pack remains → fallback returns it for loader to warn.
        fs::remove_dir_all(root.join("b-right-dim")).unwrap();
        let found = find_checkpoint(&root, &questions(), 8, "linear", None, None).unwrap();
        assert_eq!(found, root.join("a-wrong-dim").join("heads.pt"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn find_checkpoint_uses_template_for_option_scoring() {
        let root = temp_dir("template");
        let request = questions();
        let signature = questions_signature(&request);
        let template = template_signature(&request);
        let metadata = json!({
            "feature_dim": 8,
            "questions_signature": "different-signature",
            "questions": {"sentiment": {"type": "noul", "instructions": "Is it positive?"}}
        });
        write_pack(&root, "template-pack", &metadata);
        // linear does not consider template matches.
        assert!(find_checkpoint(&root, &request, 8, "linear", None, None).is_none());
        // option_scoring template match (noul spec equals full signature actually;
        // craft a choice question to exercise the template path).
        let mut choice_map = IndexMap::new();
        choice_map.insert(
            "route".to_string(),
            QuestionSpec::Choice {
                instructions: "Pick one".to_string(),
                options: vec!["a".to_string(), "b".to_string()],
                criteria: None,
            },
        );
        let choice_template_pack = json!({
            "feature_dim": 8,
            "questions_signature": questions_signature(&choice_map),
            "questions": {"route": {"type": "choice", "instructions": "Pick one", "options": ["a", "b"]}}
        });
        // The pack stores the exact choice signature; for a request with different
        // options, template matching (options stripped) still picks the pack.
        write_pack(&root, "choice-pack", &choice_template_pack);
        let mut other_options = choice_map.clone();
        if let Some(QuestionSpec::Choice { options, .. }) = other_options.get_mut("route") {
            *options = vec!["x".to_string(), "y".to_string()];
        }
        let found =
            find_checkpoint(&root, &other_options, 8, "option_scoring", None, None).unwrap();
        assert_eq!(found, root.join("choice-pack").join("heads.pt"));
        let _ = signature;
        let _ = template;
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn find_checkpoint_nested_fallback_and_index_roundtrip() {
        let root = temp_dir("nested-index");
        let signature = questions_signature(&questions());
        fs::create_dir_all(root.join("nested")).unwrap();
        fs::write(root.join("nested").join(format!("{signature}.pt")), b"n").unwrap();
        let found = find_checkpoint(&root, &questions(), 8, "linear", None, None).unwrap();
        assert_eq!(found, root.join("nested").join(format!("{signature}.pt")));

        let index = SharedHeadsIndex::new(
            &root.join("..").join(format!("idx-{}", std::process::id())),
            16,
            false,
        );
        let _ = index;
        let index_dir = temp_dir("index");
        let shared = SharedHeadsIndex::new(&index_dir, 16, false).unwrap();
        write_pack(&root, "pack", &matching_metadata(&signature, 8, None));
        fs::remove_dir_all(root.join("nested")).unwrap();
        let found = find_checkpoint(&root, &questions(), 8, "linear", None, Some(&shared)).unwrap();
        assert_eq!(found, root.join("pack").join("heads.pt"));
        let stats = shared.stats();
        assert_eq!(stats["writes"], 1);
        // Second lookup hits the index without scanning metadata.
        let found = find_checkpoint(&root, &questions(), 8, "linear", None, Some(&shared)).unwrap();
        assert_eq!(found, root.join("pack").join("heads.pt"));
        assert!(shared.stats()["hits"].as_u64().unwrap() >= 1);
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&index_dir);
    }

    #[test]
    fn warmup_loads_valid_and_skips_encoder_error_dim_and_duplicates() {
        let root = temp_dir("warmup");
        let signature = questions_signature(&questions());
        write_pack(
            &root,
            "good",
            &matching_metadata(&signature, 8, Some("gpt2")),
        );
        write_pack(
            &root,
            "other-encoder",
            &matching_metadata(&signature, 8, Some("bert")),
        );
        write_pack(
            &root,
            "bad-dim",
            &matching_metadata(&signature, 8, Some("gpt2")),
        );
        let mut duplicate_meta = matching_metadata(&signature, 8, Some("gpt2"));
        duplicate_meta["questions_signature"] = json!(signature.clone());
        write_pack(&root, "dup", &duplicate_meta);
        let paths = checkpoint_paths(&root);
        let mut loads: Vec<PathBuf> = Vec::new();
        let mut callback = |path: &Path, expected: usize| -> Result<usize, GscDecisionError> {
            loads.push(path.to_path_buf());
            if path
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n == "bad-dim")
                .unwrap_or(false)
            {
                return Ok(expected + 1);
            }
            if path
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n == "dup")
                .unwrap_or(false)
            {
                return Ok(expected);
            }
            Ok(expected)
        };
        let report = warmup(&paths, 8, "linear", Some("gpt2"), &mut callback);
        assert_eq!(report.checked, 4);
        assert_eq!(report.loaded, 1);
        assert_eq!(loads.len(), 3); // other-encoder skipped before load
        assert!(report.skipped.iter().any(|item| item.contains("encoder=")));
        assert!(report.skipped.iter().any(|item| item.contains("dim=9")));
        assert!(report
            .skipped
            .iter()
            .any(|item| item.contains("already served")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn warmup_records_load_errors() {
        let root = temp_dir("warmup-error");
        let signature = questions_signature(&questions());
        write_pack(&root, "broken", &matching_metadata(&signature, 8, None));
        let paths = checkpoint_paths(&root);
        let mut callback = |_path: &Path, _expected: usize| -> Result<usize, GscDecisionError> {
            Err(err_request("corrupted weights"))
        };
        let report = warmup(&paths, 8, "linear", None, &mut callback);
        assert_eq!(report.loaded, 0);
        assert_eq!(report.checked, 1);
        assert!(report.skipped[0].contains("cannot load checkpoint"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn untrained_policy_auto_and_validation() {
        assert_eq!(
            UntrainedPolicy::parse_with_checkpoint_dir("auto", true).unwrap(),
            UntrainedPolicy::Refuse
        );
        assert_eq!(
            UntrainedPolicy::parse_with_checkpoint_dir("auto", false).unwrap(),
            UntrainedPolicy::Allow
        );
        assert_eq!(
            UntrainedPolicy::parse_with_checkpoint_dir(" ALLOW ", false).unwrap(),
            UntrainedPolicy::Allow
        );
        assert_eq!(
            UntrainedPolicy::parse_with_checkpoint_dir("fallback", false).unwrap(),
            UntrainedPolicy::Fallback
        );
        let error = UntrainedPolicy::parse_with_checkpoint_dir("nope", false).unwrap_err();
        assert_eq!(error.code, ErrorCode::RequestInvalid);
        assert!(error.message.contains("DECISION_UNTRAINED must be one of"));
        assert_eq!(UntrainedPolicy::Refuse.as_str(), "refuse");
    }

    #[test]
    fn validate_choice_head_checks_known_modes() {
        assert!(validate_choice_head("linear").is_ok());
        assert!(validate_choice_head("option_scoring").is_ok());
        assert!(validate_choice_head("other").is_err());
    }
}
