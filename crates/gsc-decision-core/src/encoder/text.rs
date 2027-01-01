//! Transformer 文本状态编码器：HF `safetensors` 权重加载、tokenizer 配置、
//! 自研模型图执行 + masked mean pool + 固定投影（REQ-ENC-TEXT-2、REQ-KERNEL-STACK-5、
//! REQ-ENC-BACKENDS-4、PIPE-ENCODE、ALGO-MODEL-GRAPH、ALGO-POOL-PROJECT）。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/encoder/{transformer,gemma,pooling,factory}.py`。
//! 所有模型/配置/权重/tokenizer 不匹配均为启动错误（`RequestInvalid`），不静默回退；
//! 输出恒为 CPU f32 `[batch, feature_dim]`。

use std::collections::HashMap;
use std::fs;
#[cfg(feature = "hf-download")]
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use safetensors::tensor::TensorView;
use safetensors::{Dtype as SafeDtype, SafeTensors};
use serde_json::Value;
use tokenizers::tokenizer::{
    PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams,
    TruncationStrategy,
};

use crate::error::{ErrorCode, GscDecisionError};
use crate::kernels::cpu::CpuKernelBackend;
use crate::kernels::graph::{self, ModelConfig, WeightSource};
use crate::kernels::{DType, KernelBackend};

use super::{EncoderKind, StateEncoder};

/// 最大 `feature_dim`（SPEC/任务契约：`1..=8192`）。
pub const MAX_FEATURE_DIM: usize = 8192;
/// 最大 `batch_size`（`1..=4096`）。
pub const MAX_BATCH_SIZE: usize = 4096;

const PAD_OR_EOS_CANDIDATES: [&str; 6] = [
    "[PAD]",
    "<pad>",
    "</s>",
    "<eos>",
    "<|endoftext|>",
    "<|eot_id|>",
];

fn request_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

/// GPT-2 HF checkpoint 的 Conv1D 线性层在磁盘上以 `[in, out]` 存储，而
/// `graph::forward` 约定所有 Linear 权重为 `[out, in]`；其余架构 Linear 均为 `[out, in]`。
fn is_gpt2_conv1d_weight(name: &str) -> bool {
    let core = name.strip_prefix("transformer.").unwrap_or(name);
    if !core.starts_with("h.") {
        return false;
    }
    [
        ".attn.c_attn.weight",
        ".attn.c_proj.weight",
        ".mlp.c_fc.weight",
        ".mlp.c_proj.weight",
    ]
    .iter()
    .any(|suffix| core.ends_with(suffix))
}

fn transpose_2d_row_major(
    values: &[f32],
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<Vec<f32>, GscDecisionError> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        request_invalid(format!("tensor {name:?} shape overflow ({rows}x{cols})"))
    })?;
    if values.len() != expected {
        return Err(request_invalid(format!(
            "tensor {name:?}: transpose expected {expected} values ({rows}x{cols}), got {}",
            values.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = values[r * cols + c];
        }
    }
    Ok(out)
}

/// 内存中的 f32 权重表（名字 → f32 数据；Linear 权重统一为 `[out, in]` 行主序）。
///
/// 加载时把 F32/F16/BF16 全部转换为 f32；GPT-2 Conv1D 权重从 HF 的 `[in, out]` 转置为
/// `[out, in]`。名字前缀由 `graph::forward` 的前缀候选（`transformer.` / `model.` / `bert.` /
/// 裸名）匹配，本表按 HF 原名存取。
#[derive(Clone, Debug, Default)]
pub struct SafetensorsWeights {
    tensors: HashMap<String, Vec<f32>>,
}

impl SafetensorsWeights {
    /// 从 HF 模型目录读取权重：优先按 `model.safetensors.index.json` 的 `weight_map`
    /// 加载分片，否则按文件名排序加载目录下全部非递归 `*.safetensors`。
    pub fn from_model_dir(dir: &Path) -> Result<Self, GscDecisionError> {
        if !dir.is_dir() {
            return Err(request_invalid(format!(
                "model directory does not exist: {}",
                dir.display()
            )));
        }
        let index_path = dir.join("model.safetensors.index.json");
        let files = if index_path.is_file() {
            shard_files_from_index(&index_path)?
        } else {
            list_safetensors_files(dir)?
        };
        if files.is_empty() {
            return Err(request_invalid(format!(
                "model directory {} has no *.safetensors files (or model.safetensors.index.json)",
                dir.display()
            )));
        }

        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        for path in files {
            let bytes = fs::read(&path).map_err(|error| {
                request_invalid(format!(
                    "cannot read safetensors file {}: {error}",
                    path.display()
                ))
            })?;
            let safe = SafeTensors::deserialize(&bytes).map_err(|error| {
                request_invalid(format!(
                    "invalid safetensors file {}: {error}",
                    path.display()
                ))
            })?;
            let mut names = safe.names();
            names.sort_unstable();
            for name in names {
                let view = safe.tensor(name).map_err(|error| {
                    request_invalid(format!(
                        "safetensors tensor {name:?} in {}: {error}",
                        path.display()
                    ))
                })?;
                let shape = view.shape();
                let expected_elements = shape.iter().copied().try_fold(1usize, |acc, dim| {
                    acc.checked_mul(dim).ok_or_else(|| {
                        request_invalid(format!("tensor {name:?} shape overflows: {shape:?}"))
                    })
                })?;
                let (values, out_shape) = tensor_view_to_f32(&view)?;
                if values.len() != expected_elements {
                    return Err(request_invalid(format!(
                        "tensor {name:?} declares {expected_elements} elements in shape {shape:?}, decoded {}",
                        values.len()
                    )));
                }
                let values = if out_shape.len() == 2 && is_gpt2_conv1d_weight(name) {
                    transpose_2d_row_major(&values, out_shape[0], out_shape[1], name)?
                } else {
                    values
                };
                tensors.insert(name.to_string(), values);
            }
        }

        if tensors.is_empty() {
            return Err(request_invalid(format!(
                "model directory {} safetensors files contain no tensors",
                dir.display()
            )));
        }
        Ok(Self { tensors })
    }

    /// 已加载张量数。
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// 从已嵌入的 safetensors 字节读取权重（编译期嵌入离线路径，供 `cargo add` 后
    /// 无网络环境下使用；字节内容来自 `crates/gsc-decision-core/src/weights/model.safetensors`）。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GscDecisionError> {
        let safe = SafeTensors::deserialize(bytes)
            .map_err(|error| request_invalid(format!("invalid embedded safetensors: {error}")))?;
        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut names = safe.names();
        names.sort_unstable();
        for name in names {
            let view = safe.tensor(name).map_err(|error| {
                request_invalid(format!("embedded safetensors tensor {name:?}: {error}",))
            })?;
            let shape = view.shape();
            let expected_elements = shape.iter().copied().try_fold(1usize, |acc, dim| {
                acc.checked_mul(dim).ok_or_else(|| {
                    request_invalid(format!(
                        "embedded tensor {name:?} shape overflows: {shape:?}",
                    ))
                })
            })?;
            let (values, out_shape) = tensor_view_to_f32(&view)?;
            if values.len() != expected_elements {
                return Err(request_invalid(format!(
                    "embedded tensor {name:?} declares {expected_elements} elements in shape {shape:?}, decoded {}",
                    values.len(),
                )));
            }
            let values = if out_shape.len() == 2 && is_gpt2_conv1d_weight(name) {
                transpose_2d_row_major(&values, out_shape[0], out_shape[1], name)?
            } else {
                values
            };
            tensors.insert(name.to_string(), values);
        }
        if tensors.is_empty() {
            return Err(request_invalid(
                "embedded safetensors bytes contain no tensors",
            ));
        }
        Ok(Self { tensors })
    }

    /// 全部张量名（字典序）。
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensors.keys().cloned().collect();
        names.sort();
        names
    }
}

impl WeightSource for SafetensorsWeights {
    fn get(&self, name: &str) -> Option<&[f32]> {
        self.tensors.get(name).map(Vec::as_slice)
    }
}

fn shard_files_from_index(index_path: &Path) -> Result<Vec<PathBuf>, GscDecisionError> {
    let text = fs::read_to_string(index_path).map_err(|error| {
        request_invalid(format!(
            "cannot read model.safetensors.index.json {}: {error}",
            index_path.display()
        ))
    })?;
    let json: Value = serde_json::from_str(&text).map_err(|error| {
        request_invalid(format!(
            "cannot parse model.safetensors.index.json {}: {error}",
            index_path.display()
        ))
    })?;
    let weight_map = json
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            request_invalid(format!(
                "model.safetensors.index.json {} has no object field weight_map",
                index_path.display()
            ))
        })?;
    if weight_map.is_empty() {
        return Err(request_invalid(format!(
            "model.safetensors.index.json {} weight_map is empty",
            index_path.display()
        )));
    }
    let mut shard_names: Vec<String> = Vec::new();
    for (tensor_name, file_value) in weight_map {
        let file_name = file_value.as_str().ok_or_else(|| {
            request_invalid(format!(
                "weight_map entry for {tensor_name:?} must be a string filename"
            ))
        })?;
        let rel = Path::new(file_name);
        if file_name.is_empty()
            || rel.is_absolute()
            || rel.components().any(|c| matches!(c, Component::ParentDir))
        {
            return Err(request_invalid(format!(
                "weight_map references invalid shard filename {file_name:?}"
            )));
        }
        if !shard_names.iter().any(|s| s == file_name) {
            shard_names.push(file_name.to_string());
        }
    }
    shard_names.sort();
    let dir = index_path.parent().unwrap_or_else(|| Path::new("."));
    let files: Vec<PathBuf> = shard_names.iter().map(|name| dir.join(name)).collect();
    for file in &files {
        if !file.is_file() {
            return Err(request_invalid(format!(
                "model.safetensors.index.json lists missing shard file {}",
                file.display()
            )));
        }
    }
    Ok(files)
}

fn list_safetensors_files(dir: &Path) -> Result<Vec<PathBuf>, GscDecisionError> {
    let entries = fs::read_dir(dir).map_err(|error| {
        request_invalid(format!(
            "cannot list model directory {}: {error}",
            dir.display()
        ))
    })?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            request_invalid(format!(
                "cannot read model directory entry in {}: {error}",
                dir.display()
            ))
        })?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn tensor_view_to_f32(view: &TensorView<'_>) -> Result<(Vec<f32>, Vec<usize>), GscDecisionError> {
    let bytes = view.data();
    let shape = view.shape().to_vec();
    let values = match view.dtype() {
        SafeDtype::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(request_invalid(
                    "safetensors F32 tensor byte length is not a multiple of 4",
                ));
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        }
        SafeDtype::F16 => {
            if bytes.len() % 2 != 0 {
                return Err(request_invalid(
                    "safetensors F16 tensor byte length is not a multiple of 2",
                ));
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect()
        }
        SafeDtype::BF16 => {
            if bytes.len() % 2 != 0 {
                return Err(request_invalid(
                    "safetensors BF16 tensor byte length is not a multiple of 2",
                ));
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect()
        }
        other => {
            return Err(request_invalid(format!(
            "unsupported safetensors dtype {other:?} in model weights (supported: F32, F16, BF16)"
        )))
        }
    };
    Ok((values, shape))
}

fn has_safetensors_or_index(dir: &Path) -> Result<bool, GscDecisionError> {
    if dir.join("model.safetensors.index.json").is_file() {
        return Ok(true);
    }
    Ok(!list_safetensors_files(dir)?.is_empty())
}

/// 校验本地模型目录的必备文件；缺失项在错误消息中逐一列出。
fn validate_model_dir(dir: &Path) -> Result<PathBuf, GscDecisionError> {
    if !dir.is_dir() {
        return Err(request_invalid(format!(
            "model directory does not exist or is not a directory: {} (expected config.json, tokenizer.json, *.safetensors)",
            dir.display()
        )));
    }
    let mut missing: Vec<String> = Vec::new();
    if !dir.join("config.json").is_file() {
        missing.push("config.json".to_string());
    }
    if !dir.join("tokenizer.json").is_file() {
        missing.push("tokenizer.json".to_string());
    }
    if !has_safetensors_or_index(dir)? {
        missing.push("*.safetensors (or model.safetensors.index.json)".to_string());
    }
    if !missing.is_empty() {
        return Err(request_invalid(format!(
            "model directory {} is missing required files: {} (expected config.json, tokenizer.json, *.safetensors)",
            dir.display(),
            missing.join(", ")
        )));
    }
    Ok(dir.to_path_buf())
}

fn hf_home_dir() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HF_HOME") {
        if !home.trim().is_empty() {
            return Some(PathBuf::from(home.trim()));
        }
    }
    std::env::var("HOME")
        .ok()
        .filter(|home| !home.trim().is_empty())
        .map(|home| PathBuf::from(home).join(".cache").join("huggingface"))
}

fn looks_like_local_path(raw: &str, path: &Path) -> bool {
    path.exists()
        || path.is_absolute()
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with("~/")
        || raw.starts_with(".\\")
        || raw.starts_with("..\\")
        || raw.contains('\\')
}

/// 解析模型目录或 HF 模型 ID 到本地完整模型目录（含 config.json / tokenizer.json / safetensors）。
///
/// 顺序：本地已存在路径（缺文件直接 fail-closed 并列出缺失项）→ HF 本地缓存
/// （`HF_HOME/hub/models--.../refs/<rev>` → `snapshots/<sha>`，默认 `refs/main`）→
/// 未启用 `hf-download` 时报 `RequestInvalid`；启用 `hf-download` 时同步下载到 HF 缓存。
pub fn resolve_model_dir(model_id: &str) -> Result<PathBuf, GscDecisionError> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(request_invalid("model_id must not be empty or whitespace"));
    }
    let direct = Path::new(trimmed);
    if direct.is_dir() || looks_like_local_path(trimmed, direct) {
        return validate_model_dir(direct);
    }

    if let Some(hf_home) = hf_home_dir() {
        let repo_folder = format!("models--{}", trimmed.replace('/', "--"));
        let repo_dir = hf_home.join("hub").join(repo_folder);
        if repo_dir.is_dir() {
            let mut refs: Vec<PathBuf> = Vec::new();
            let refs_dir = repo_dir.join("refs");
            let main_ref = refs_dir.join("main");
            if main_ref.is_file() {
                refs.push(main_ref);
            }
            if let Ok(entries) = fs::read_dir(&refs_dir) {
                let mut others: Vec<PathBuf> = entries
                    .filter_map(|entry| entry.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.is_file() && p.file_name().and_then(|s| s.to_str()) != Some("main")
                    })
                    .collect();
                others.sort();
                refs.extend(others);
            }
            let mut last_incomplete: Option<GscDecisionError> = None;
            for ref_path in refs {
                let Ok(revision) = fs::read_to_string(&ref_path) else {
                    continue;
                };
                let revision = revision.trim();
                if revision.is_empty() {
                    continue;
                }
                let snapshot = repo_dir.join("snapshots").join(revision);
                if !snapshot.is_dir() {
                    continue;
                }
                match validate_model_dir(&snapshot) {
                    Ok(dir) => return Ok(dir),
                    Err(err) => last_incomplete = Some(err),
                }
            }
            if let Some(err) = last_incomplete {
                return Err(err);
            }
        }
    }

    #[cfg(feature = "hf-download")]
    {
        download_hf_model_to_cache(trimmed)
    }

    #[cfg(not(feature = "hf-download"))]
    {
        Err(request_invalid(format!(
            "model {trimmed} not found in local HF cache and feature `hf-download` is disabled; \
             pass a local HF model directory path (containing config.json, tokenizer.json, *.safetensors)"
        )))
    }
}

#[cfg(feature = "hf-download")]
fn download_hf_model_to_cache(model_id: &str) -> Result<PathBuf, GscDecisionError> {
    use std::time::Duration;

    if model_id
        .split('/')
        .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(request_invalid(format!(
            "invalid HF model id {model_id:?} (expected name or org/name without empty/.. segments)"
        )));
    }

    let timeout = Duration::from_secs(60);
    let agent = ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .timeout_global(Some(timeout))
            .timeout_per_call(Some(timeout))
            .build(),
    );
    let token = std::env::var("HF_TOKEN")
        .ok()
        .filter(|t| !t.trim().is_empty())
        .map(|t| format!("Bearer {}", t.trim()));

    let get_request = |url: &str| {
        let mut req = agent.get(url);
        if let Some(auth) = &token {
            req = req.header("Authorization", auth.as_str());
        }
        req
    };

    let api_url = format!("https://huggingface.co/api/models/{model_id}");
    let mut api_res = get_request(&api_url).call().map_err(|error| {
        request_invalid(format!(
            "HF API request for model {model_id} failed ({api_url}): {error}"
        ))
    })?;
    let api_bytes = api_res
        .body_mut()
        .with_config()
        .limit(16 * 1024 * 1024)
        .read_to_vec()
        .map_err(|error| {
            request_invalid(format!(
                "cannot read HF model info body for {model_id}: {error}"
            ))
        })?;
    let info: Value = serde_json::from_slice(&api_bytes).map_err(|error| {
        request_invalid(format!(
            "cannot parse HF model info JSON for {model_id}: {error}"
        ))
    })?;
    let sha = info.get("sha").and_then(Value::as_str).ok_or_else(|| {
        request_invalid(format!(
            "HF model info for {model_id} is missing string field sha"
        ))
    })?;
    let siblings = info
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            request_invalid(format!(
                "HF model info for {model_id} is missing siblings array"
            ))
        })?;
    let mut repo_files: Vec<String> = Vec::new();
    for item in siblings {
        if let Some(name) = item.get("rfilename").and_then(Value::as_str) {
            repo_files.push(name.to_string());
        }
    }

    let mut wanted: Vec<String> = vec!["config.json".to_string(), "tokenizer.json".to_string()];
    for optional in ["tokenizer_config.json", "model.safetensors.index.json"] {
        if repo_files.iter().any(|f| f == optional) && !wanted.iter().any(|w| w == optional) {
            wanted.push(optional.to_string());
        }
    }
    let mut weight_files: Vec<String> = repo_files
        .iter()
        .filter(|name| name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json"))
        .cloned()
        .collect();
    weight_files.sort();
    for file in weight_files {
        if !wanted.contains(&file) {
            wanted.push(file);
        }
    }
    for required in ["config.json", "tokenizer.json"] {
        if !repo_files.iter().any(|f| f == required) {
            return Err(request_invalid(format!(
                "HF repository {model_id} is missing required file {required} in siblings"
            )));
        }
    }
    if !wanted.iter().any(|f| f.ends_with(".safetensors")) {
        return Err(request_invalid(format!(
            "HF repository {model_id} has no *.safetensors weight files in siblings"
        )));
    }

    let hf_home = hf_home_dir().ok_or_else(|| {
        request_invalid("cannot determine HF_HOME or HOME to store downloaded model files")
    })?;
    let repo_dir = hf_home
        .join("hub")
        .join(format!("models--{}", model_id.replace('/', "--")));
    let snapshot_dir = repo_dir.join("snapshots").join(sha);
    let refs_dir = repo_dir.join("refs");

    for rel_file in &wanted {
        let rel_path = Path::new(rel_file.as_str());
        if rel_path.is_absolute()
            || rel_path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(request_invalid(format!(
                "refusing to download repo file with unsafe path {rel_file:?}"
            )));
        }
        let target = snapshot_dir.join(rel_path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                request_invalid(format!(
                    "cannot create cache directory {}: {error}",
                    parent.display()
                ))
            })?;
        }
        let url = format!("https://huggingface.co/{model_id}/resolve/main/{rel_file}");
        let mut res = get_request(&url).call().map_err(|error| {
            request_invalid(format!(
                "failed to download model file {rel_file} for {model_id}: {error}"
            ))
        })?;
        let bytes = res
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024 * 1024)
            .read_to_vec()
            .map_err(|error| {
                request_invalid(format!(
                    "failed to read body of {rel_file} for {model_id}: {error}"
                ))
            })?;
        let tmp_path = target.with_extension(format!("part-{}", std::process::id()));
        {
            let mut file = fs::File::create(&tmp_path).map_err(|error| {
                request_invalid(format!(
                    "cannot create temp cache file {}: {error}",
                    tmp_path.display()
                ))
            })?;
            file.write_all(&bytes).map_err(|error| {
                request_invalid(format!(
                    "cannot write temp cache file {}: {error}",
                    tmp_path.display()
                ))
            })?;
            file.flush().map_err(|error| {
                request_invalid(format!(
                    "cannot flush temp cache file {}: {error}",
                    tmp_path.display()
                ))
            })?;
        }
        fs::rename(&tmp_path, &target).map_err(|error| {
            let _ = fs::remove_file(&tmp_path);
            request_invalid(format!(
                "cannot atomically place downloaded file {}: {error}",
                target.display()
            ))
        })?;
    }

    fs::create_dir_all(&refs_dir).map_err(|error| {
        request_invalid(format!(
            "cannot create HF refs directory {}: {error}",
            refs_dir.display()
        ))
    })?;
    fs::write(refs_dir.join("main"), sha.as_bytes()).map_err(|error| {
        request_invalid(format!("cannot write HF refs/main for {model_id}: {error}"))
    })?;

    validate_model_dir(&snapshot_dir)
}

/// 加载模型 `config.json`（解析为 [`ModelConfig`]）并配置 `tokenizer.json`：
///
/// - `encoder_kind` 经 [`EncoderKind::parse`] 校验，且与架构匹配：`encoder` ↔ `Bert`/
///   `ModernBert`（双向 encoder-only），`causal` ↔ GPT-2（decoder）；
/// - 右 padding、`BatchLongest`；pad token 优先取 tokenizer 现有非空 padding 配置，
///   否则复用候选 eos/pad token（对齐参考实现 `pad_token is None` 时复用 eos）；
/// - `max_length` 为 `Some(n)` 且 `n > 0` 时启用 `LongestFirst` 截断，`None` 或 `Some(0)`
///   均禁用截断（SPEC：none/0 → None）。
pub fn load_tokenizer_and_config(
    model_dir: &Path,
    encoder_kind: &str,
    max_length: Option<usize>,
) -> Result<(ModelConfig, Tokenizer), GscDecisionError> {
    let kind = EncoderKind::parse(encoder_kind)?;
    let config_path = model_dir.join("config.json");
    let config_text = fs::read_to_string(&config_path).map_err(|error| {
        request_invalid(format!(
            "cannot read model config {}: {error}",
            config_path.display()
        ))
    })?;
    let config_json: Value = serde_json::from_str(&config_text).map_err(|error| {
        request_invalid(format!(
            "cannot parse model config {}: {error}",
            config_path.display()
        ))
    })?;
    let config = ModelConfig::from_hf_json(&config_json)?;

    let is_encoder_only = matches!(
        config.arch,
        crate::kernels::Arch::Bert | crate::kernels::Arch::ModernBert
    );
    match kind {
        EncoderKind::Causal if is_encoder_only => {
            return Err(request_invalid(
                "DECISION_ENCODER_KIND=causal is incompatible with encoder-only architecture \
                 (bert/modernbert); use DECISION_ENCODER_KIND=encoder",
            ));
        }
        EncoderKind::Encoder if !is_encoder_only => {
            return Err(request_invalid(format!(
                "DECISION_ENCODER_KIND=encoder requires an encoder-only architecture \
                 (bert/modernbert), got {:?}",
                config.arch
            )));
        }
        _ => {}
    }

    let tokenizer_path = model_dir.join("tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
        request_invalid(format!(
            "cannot load tokenizer {}: {error}",
            tokenizer_path.display()
        ))
    })?;

    let existing_pad = tokenizer
        .get_padding()
        .map(|params| params.pad_token.clone())
        .filter(|token| !token.is_empty());
    let pad_token = match existing_pad {
        Some(token) => token,
        None => PAD_OR_EOS_CANDIDATES
            .iter()
            .find(|candidate| tokenizer.token_to_id(candidate).is_some())
            .map(|candidate| (*candidate).to_string())
            .ok_or_else(|| {
                request_invalid(
                    "tokenizer.json has no pad token and no eos token to reuse as pad \
                     (tried [PAD], <pad>, </s>, <eos>, <|endoftext|>, <|eot_id|>)",
                )
            })?,
    };
    let pad_id = tokenizer.token_to_id(&pad_token).ok_or_else(|| {
        request_invalid(format!(
            "tokenizer pad token {pad_token:?} is not present in the vocabulary"
        ))
    })?;

    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        direction: PaddingDirection::Right,
        pad_to_multiple_of: None,
        pad_id,
        pad_type_id: 0,
        pad_token,
    }));

    match max_length.filter(|limit| *limit > 0) {
        Some(limit) => tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: limit,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                ..Default::default()
            }))
            .map_err(|error| {
                request_invalid(format!("cannot configure tokenizer truncation: {error}"))
            })?,
        None => tokenizer.with_truncation(None).map_err(|error| {
            request_invalid(format!("cannot disable tokenizer truncation: {error}"))
        })?,
    };

    Ok((config, tokenizer))
}

/// 对已完成 batch padding 的 `Encoding` 列表执行模型前向、masked mean pool 与固定投影。
///
/// 供 CPU / Cuda / Intel / HIP 等后端 crate 直接复用；输出恒为 CPU f32 `[batch, feature_dim]`，
/// 任何形状不符或非有限值（NaN/Inf）均报错（fail-closed）。
pub fn encode_tokens_with_backend(
    backend: &dyn KernelBackend,
    config: &ModelConfig,
    weights: &dyn WeightSource,
    encodings: &[tokenizers::Encoding],
    feature_dim: usize,
) -> Result<Vec<Vec<f32>>, GscDecisionError> {
    if feature_dim == 0 || feature_dim > MAX_FEATURE_DIM {
        return Err(request_invalid(format!(
            "feature_dim must be in 1..={MAX_FEATURE_DIM}, got {feature_dim}"
        )));
    }
    let mut out = Vec::with_capacity(encodings.len());
    for encoding in encodings {
        let ids = encoding.get_ids();
        if ids.is_empty() {
            return Err(request_invalid(
                "tokenizer produced an empty token sequence",
            ));
        }
        let raw_mask = encoding.get_attention_mask();
        if raw_mask.len() != ids.len() {
            return Err(request_invalid(format!(
                "tokenizer attention mask length {} does not match ids length {}",
                raw_mask.len(),
                ids.len()
            )));
        }
        let mask: Vec<f32> = raw_mask.iter().map(|value| *value as f32).collect();
        let key_mask = if matches!(
            config.arch,
            crate::kernels::Arch::Bert | crate::kernels::Arch::ModernBert
        ) {
            Some(mask.as_slice())
        } else {
            None
        };
        let hidden = graph::forward_with_mask(config, weights, ids, key_mask, backend)?;
        let seq = ids.len();
        let hidden_size = config.hidden_size;
        let expected_hidden = seq.checked_mul(hidden_size).ok_or_else(|| {
            request_invalid("hidden state element count overflow (seq * hidden_size)")
        })?;
        if hidden.len() != expected_hidden {
            return Err(request_invalid(format!(
                "graph forward returned {} values, expected seq({seq}) * hidden_size({hidden_size}) = {expected_hidden}",
                hidden.len()
            )));
        }
        let pooled = backend.masked_mean_pool(&hidden, seq, hidden_size, Some(&mask));
        if pooled.len() != hidden_size {
            return Err(request_invalid(format!(
                "masked_mean_pool returned {} values, expected hidden_size {hidden_size}",
                pooled.len()
            )));
        }
        let projected = backend.project_features(&pooled, hidden_size, feature_dim);
        if projected.len() != feature_dim {
            return Err(request_invalid(format!(
                "project_features returned {} values, expected feature_dim {feature_dim}",
                projected.len()
            )));
        }
        if !projected.iter().all(|value| value.is_finite()) {
            return Err(GscDecisionError::new(
                ErrorCode::Internal,
                "encoder produced non-finite feature values (NaN/Inf)",
            ));
        }
        out.push(projected);
    }
    Ok(out)
}

/// CPU / 通用 `KernelBackend` 上的 Transformer 文本状态编码器（无生成循环，INV-01）。
pub struct TransformerStateEncoder {
    backend: Arc<dyn KernelBackend>,
    config: ModelConfig,
    weights: SafetensorsWeights,
    tokenizer: Tokenizer,
    feature_dim: usize,
    max_length: Option<usize>,
    batch_size: usize,
    kind: EncoderKind,
    name: &'static str,
}

impl std::fmt::Debug for TransformerStateEncoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TransformerStateEncoder")
            .field("backend", &self.backend.name())
            .field("arch", &self.config.arch)
            .field("feature_dim", &self.feature_dim)
            .field("max_length", &self.max_length)
            .field("batch_size", &self.batch_size)
            .field("kind", &self.kind)
            .field("name", &self.name)
            .finish()
    }
}

impl TransformerStateEncoder {
    /// 用调用方提供的 `KernelBackend` 从本地 HF 模型目录构造编码器。
    ///
    /// 校验 `feature_dim ∈ [1, 8192]`、`batch_size ∈ [1, 4096]` 与 `backend.supports_device()`；
    /// dtype 支持性由构造调用方保证（`new` 针对 CPU 显式校验 dtype）。
    pub fn from_backend(
        backend: Arc<dyn KernelBackend>,
        model_dir: &Path,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
    ) -> Result<Self, GscDecisionError> {
        if !(1..=MAX_FEATURE_DIM).contains(&feature_dim) {
            return Err(request_invalid(format!(
                "feature_dim must be in 1..={MAX_FEATURE_DIM}, got {feature_dim}"
            )));
        }
        if !(1..=MAX_BATCH_SIZE).contains(&batch_size) {
            return Err(request_invalid(format!(
                "batch_size must be in 1..={MAX_BATCH_SIZE}, got {batch_size}"
            )));
        }
        if !backend.supports_device() {
            return Err(GscDecisionError::new(
                ErrorCode::BackendUnavailable,
                format!("kernel backend {} device is not available", backend.name()),
            ));
        }
        let model_dir = validate_model_dir(model_dir)?;
        let (config, tokenizer) = load_tokenizer_and_config(&model_dir, encoder_kind, max_length)?;
        let weights = SafetensorsWeights::from_model_dir(&model_dir)?;
        let kind = EncoderKind::parse(encoder_kind)?;
        Ok(Self {
            backend,
            config,
            weights,
            tokenizer,
            feature_dim,
            max_length: max_length.filter(|limit| *limit > 0),
            batch_size,
            kind,
            name: "TransformerStateEncoder",
        })
    }

    /// 在 CPU SIMD 后端上按 `model_id`（本地目录或 HF repo id / 缓存）构造编码器。
    ///
    /// `dtype` 只接受 `"float32"` / `"bfloat16"`（CPU 以 f32 累加支持 bf16 输入语义）；
    /// `"float16"` 与未知 dtype 均报 `RequestInvalid`。
    pub fn new(
        model_id: &str,
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        dtype: &str,
        threads: usize,
    ) -> Result<Self, GscDecisionError> {
        let resolved_dtype = match dtype.trim() {
            "float32" => DType::F32,
            "bfloat16" => DType::BF16,
            "float16" => {
                return Err(request_invalid(
                    "CPU TransformerStateEncoder does not support dtype float16; \
                     use float32 or bfloat16 (CPU kernels accumulate in f32)",
                ))
            }
            other => {
                return Err(request_invalid(format!(
                    "unsupported dtype {other:?} for CPU TransformerStateEncoder; expected float32 or bfloat16"
                )))
            }
        };
        let backend = CpuKernelBackend::new(threads);
        if !backend.supports_dtype(resolved_dtype) {
            return Err(request_invalid(format!(
                "CPU kernel backend does not support dtype {resolved_dtype:?}"
            )));
        }
        let dir = resolve_model_dir(model_id)?;
        Self::from_backend(
            Arc::new(backend),
            &dir,
            feature_dim,
            encoder_kind,
            max_length,
            batch_size,
        )
    }

    /// 在 CPU SIMD 后端上从编译期嵌入的权重（`src/weights/model.safetensors`）构造编码器，
    /// 无需外部模型文件或网络（`cargo add` 后离线可用）。
    ///
    /// `model_id` 必须为 [`crate::config::DEFAULT_MODEL_ID`]（或其等于嵌入权重路径文件名），
    /// 否则因无法证明嵌入与 model_id 一致而报 `RequestInvalid`（fail-closed）。
    pub fn from_embedded(
        feature_dim: usize,
        encoder_kind: &str,
        max_length: Option<usize>,
        batch_size: usize,
        threads: usize,
    ) -> Result<Self, GscDecisionError> {
        let kind = EncoderKind::parse(encoder_kind)?;
        let model_dir = crate::config::embedded_model_dir()?;
        if !model_dir.is_dir() {
            return Err(request_invalid(format!(
                "embedded model directory {} is missing",
                model_dir.display()
            )));
        }
        let config_path = model_dir.join("config.json");
        let config_text = fs::read_to_string(&config_path).map_err(|error| {
            request_invalid(format!(
                "cannot read embedded model config {}: {error}",
                config_path.display()
            ))
        })?;
        let config_json: Value = serde_json::from_str(&config_text).map_err(|error| {
            request_invalid(format!(
                "cannot parse embedded model config {}: {error}",
                config_path.display()
            ))
        })?;
        let config = ModelConfig::from_hf_json(&config_json)?;

        let is_encoder_only = matches!(
            config.arch,
            crate::kernels::Arch::Bert | crate::kernels::Arch::ModernBert
        );
        match kind {
            EncoderKind::Causal if is_encoder_only => {
                return Err(request_invalid(
                    "DECISION_ENCODER_KIND=causal is incompatible with encoder-only architecture \
                     (bert/modernbert); use DECISION_ENCODER_KIND=encoder",
                ));
            }
            EncoderKind::Encoder if !is_encoder_only => {
                return Err(request_invalid(format!(
                    "DECISION_ENCODER_KIND=encoder requires an encoder-only architecture \
                     (bert/modernbert), got {:?}",
                    config.arch
                )));
            }
            _ => {}
        }

        let tokenizer_path = model_dir.join("tokenizer.json");
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            request_invalid(format!(
                "cannot load embedded tokenizer {}: {error}",
                tokenizer_path.display()
            ))
        })?;

        let existing_pad = tokenizer
            .get_padding()
            .map(|params| params.pad_token.clone())
            .filter(|token| !token.is_empty());
        let pad_token = match existing_pad {
            Some(token) => token,
            None => PAD_OR_EOS_CANDIDATES
                .iter()
                .find(|candidate| tokenizer.token_to_id(candidate).is_some())
                .map(|candidate| (*candidate).to_string())
                .ok_or_else(|| {
                    request_invalid(
                        "embedded tokenizer.json has no pad token and no eos token to reuse as pad \
                         (tried [PAD], <pad>, </s>, <eos>, <|endoftext|>, <|eot_id|>)",
                    )
                })?,
        };
        let pad_id = tokenizer.token_to_id(&pad_token).ok_or_else(|| {
            request_invalid(format!(
                "embedded tokenizer pad token {pad_token:?} is not present in the vocabulary"
            ))
        })?;

        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id,
            pad_type_id: 0,
            pad_token,
        }));

        match max_length.filter(|limit| *limit > 0) {
            Some(limit) => tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: limit,
                    strategy: TruncationStrategy::LongestFirst,
                    stride: 0,
                    ..Default::default()
                }))
                .map_err(|error| {
                    request_invalid(format!("cannot configure tokenizer truncation: {error}"))
                })?,
            None => tokenizer.with_truncation(None).map_err(|error| {
                request_invalid(format!("cannot disable tokenizer truncation: {error}"))
            })?,
        };

        let bytes: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/weights/model.safetensors"
        ));
        let weights = SafetensorsWeights::from_bytes(bytes)?;

        let backend = CpuKernelBackend::new(threads);
        if !backend.supports_dtype(DType::F32) {
            return Err(request_invalid(
                "CPU kernel backend does not support dtype float32",
            ));
        }
        Ok(Self {
            backend: Arc::new(backend),
            config,
            weights,
            tokenizer,
            feature_dim,
            max_length: max_length.filter(|limit| *limit > 0),
            batch_size,
            kind,
            name: "TransformerStateEncoder",
        })
    }

    /// 解析后的模型结构配置。
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// 截断上限（`None` 表示不截断）。
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// 编码批次大小（`1..=4096`）。
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// 加载的权重表。
    pub fn weights(&self) -> &SafetensorsWeights {
        &self.weights
    }
}

impl StateEncoder for TransformerStateEncoder {
    fn encode(&self, states: &[String]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(states.len());
        for chunk in states.chunks(self.batch_size) {
            let inputs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let encodings = self.tokenizer.encode_batch(inputs, true).map_err(|error| {
                request_invalid(format!("tokenizer batch encoding failed: {error}"))
            })?;
            if encodings.len() != chunk.len() {
                return Err(request_invalid(format!(
                    "tokenizer returned {} encodings for {} input strings",
                    encodings.len(),
                    chunk.len()
                )));
            }
            let rows = encode_tokens_with_backend(
                self.backend.as_ref(),
                &self.config,
                &self.weights,
                &encodings,
                self.feature_dim,
            )?;
            out.extend(rows);
        }
        if out.len() != states.len() {
            return Err(GscDecisionError::new(
                ErrorCode::Internal,
                format!(
                    "encoder produced {} rows for {} input states",
                    out.len(),
                    states.len()
                ),
            ));
        }
        Ok(out)
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn name(&self) -> &str {
        self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cpu::CpuKernelBackend;
    use safetensors::tensor::{serialize, Dtype, TensorView};
    use serde_json::json;
    use std::collections::HashMap;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    /// GPT-2 测试配置：1 层、hidden=16、num_heads=2、intermediate=32、vocab=32。
    fn gpt2_hf_json() -> Value {
        json!({
            "architectures": ["GPT2LMHeadModel"],
            "model_type": "gpt2",
            "n_embd": 16,
            "n_layer": 1,
            "n_head": 2,
            "n_positions": 32,
            "n_inner": 32,
            "vocab_size": 32,
            "activation_function": "gelu_new",
            "layer_norm_epsilon": 1e-5
        })
    }

    fn bert_hf_json() -> Value {
        json!({
            "architectures": ["BertModel"],
            "model_type": "bert",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "vocab_size": 32,
            "layer_norm_eps": 1e-12,
            "max_position_embeddings": 32,
            "hidden_act": "gelu"
        })
    }

    fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((state >> 33) as u32) & 0x00FF_FFFF;
            let unit = bits as f32 / (1u32 << 24) as f32;
            out.push((unit - 0.5) * 0.4);
        }
        out
    }

    /// 写真实 `Tokenizer`（WordLevel + Whitespace，不预置 padding 以覆盖 eos 复用语义）。
    fn write_test_tokenizer(dir: &Path, include_pad: bool, include_eos: bool) {
        let words = [
            "[UNK]", "[CLS]", "[SEP]", "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta",
            "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma",
            "tau", "upsilon", "phi", "chi", "psi", "omega",
        ];
        let mut vocab_entries: Vec<(String, u32)> = words
            .iter()
            .enumerate()
            .map(|(idx, word)| ((*word).to_string(), idx as u32))
            .collect();
        if include_pad {
            vocab_entries.push(("[PAD]".to_string(), 29));
        }
        if include_eos {
            vocab_entries.push(("</s>".to_string(), 30));
        }
        vocab_entries.push(("extra".to_string(), 31));

        let model = WordLevel::builder()
            .vocab(vocab_entries.into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .expect("wordlevel model builds");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        tokenizer
            .save(dir.join("tokenizer.json"), false)
            .expect("save tokenizer.json");
    }

    /// 把 `(name, shape, f32 values)` 列表按 safetensors F32 格式写入文件。
    fn write_f32_safetensors(path: &Path, entries: &[(String, Vec<usize>, Vec<f32>)]) {
        let byte_buffers: Vec<Vec<u8>> = entries
            .iter()
            .map(|(_, _, values)| {
                let mut bytes = Vec::with_capacity(values.len() * 4);
                for value in values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                bytes
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = entries
            .iter()
            .zip(byte_buffers.iter())
            .map(|((name, shape, _), buffer)| {
                let view = TensorView::new(Dtype::F32, shape.clone(), buffer.as_slice())
                    .expect("valid F32 tensor view");
                (name.clone(), view)
            })
            .collect();
        let bytes = serialize(views, None).expect("serialize safetensors");
        fs::write(path, bytes).expect("write safetensors file");
    }

    fn gpt2_tensor_entries() -> Vec<(String, Vec<usize>, Vec<f32>)> {
        // Conv1D 权重在 HF 磁盘格式为 [in, out]。
        let h = 16usize;
        let inter = 32usize;
        let vocab = 32usize;
        let pos = 32usize;
        vec![
            (
                "transformer.wte.weight".to_string(),
                vec![vocab, h],
                pseudo_random(vocab * h, 1),
            ),
            (
                "transformer.wpe.weight".to_string(),
                vec![pos, h],
                pseudo_random(pos * h, 2),
            ),
            (
                "transformer.h.0.ln_1.weight".to_string(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "transformer.h.0.ln_1.bias".to_string(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "transformer.h.0.attn.c_attn.weight".to_string(),
                vec![h, 3 * h],
                pseudo_random(3 * h * h, 3),
            ),
            (
                "transformer.h.0.attn.c_attn.bias".to_string(),
                vec![3 * h],
                pseudo_random(3 * h, 4),
            ),
            (
                "transformer.h.0.attn.c_proj.weight".to_string(),
                vec![h, h],
                pseudo_random(h * h, 5),
            ),
            (
                "transformer.h.0.attn.c_proj.bias".to_string(),
                vec![h],
                pseudo_random(h, 6),
            ),
            (
                "transformer.h.0.ln_2.weight".to_string(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "transformer.h.0.ln_2.bias".to_string(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "transformer.h.0.mlp.c_fc.weight".to_string(),
                vec![h, inter],
                pseudo_random(inter * h, 7),
            ),
            (
                "transformer.h.0.mlp.c_fc.bias".to_string(),
                vec![inter],
                pseudo_random(inter, 8),
            ),
            (
                "transformer.h.0.mlp.c_proj.weight".to_string(),
                vec![inter, h],
                pseudo_random(h * inter, 9),
            ),
            (
                "transformer.h.0.mlp.c_proj.bias".to_string(),
                vec![h],
                pseudo_random(h, 10),
            ),
            ("transformer.ln_f.weight".to_string(), vec![h], vec![1.0; h]),
            ("transformer.ln_f.bias".to_string(), vec![h], vec![0.0; h]),
        ]
    }

    fn bert_tensor_entries() -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let h = 16usize;
        let inter = 32usize;
        let vocab = 32usize;
        let pos = 32usize;
        let mut out = vec![
            (
                "bert.embeddings.word_embeddings.weight".to_string(),
                vec![vocab, h],
                pseudo_random(vocab * h, 21),
            ),
            (
                "bert.embeddings.position_embeddings.weight".to_string(),
                vec![pos, h],
                pseudo_random(pos * h, 22),
            ),
            (
                "bert.embeddings.token_type_embeddings.weight".to_string(),
                vec![2, h],
                pseudo_random(2 * h, 23),
            ),
            (
                "bert.embeddings.LayerNorm.weight".to_string(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "bert.embeddings.LayerNorm.bias".to_string(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "bert.encoder.layer.0.attention.output.LayerNorm.weight".to_string(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "bert.encoder.layer.0.attention.output.LayerNorm.bias".to_string(),
                vec![h],
                vec![0.0; h],
            ),
            (
                "bert.encoder.layer.0.output.LayerNorm.weight".to_string(),
                vec![h],
                vec![1.0; h],
            ),
            (
                "bert.encoder.layer.0.output.LayerNorm.bias".to_string(),
                vec![h],
                vec![0.0; h],
            ),
        ];
        let specs: [(&str, usize, usize, u64); 6] = [
            ("attention.self.query", h, h, 24),
            ("attention.self.key", h, h, 25),
            ("attention.self.value", h, h, 26),
            ("attention.output.dense", h, h, 27),
            ("intermediate.dense", inter, h, 28),
            ("output.dense", h, inter, 29),
        ];
        for (suffix, out_dim, in_dim, seed) in specs {
            out.push((
                format!("bert.encoder.layer.0.{suffix}.weight"),
                vec![out_dim, in_dim],
                pseudo_random(out_dim * in_dim, seed),
            ));
            out.push((
                format!("bert.encoder.layer.0.{suffix}.bias"),
                vec![out_dim],
                pseudo_random(out_dim, seed + 100),
            ));
        }
        out
    }

    fn make_hf_dir(dir: &Path, is_gpt2: bool) {
        let config = if is_gpt2 {
            gpt2_hf_json()
        } else {
            bert_hf_json()
        };
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();
        write_test_tokenizer(dir, !is_gpt2, true);
        let entries = if is_gpt2 {
            gpt2_tensor_entries()
        } else {
            bert_tensor_entries()
        };
        write_f32_safetensors(&dir.join("model.safetensors"), &entries);
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn assert_close_rows(a: &[Vec<f32>], b: &[Vec<f32>], tol: f32) {
        assert_eq!(a.len(), b.len(), "row count differs");
        for (ri, (ra, rb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(ra.len(), rb.len(), "row {ri} width differs");
            for (ci, (va, vb)) in ra.iter().zip(rb.iter()).enumerate() {
                assert!(
                    (va - vb).abs() <= tol,
                    "row {ri} col {ci}: {va} vs {vb} (diff {})",
                    (va - vb).abs()
                );
            }
        }
    }

    #[test]
    fn load_tokenizer_config_and_safetensors_gpt2_works() {
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), true);
        let (config, tokenizer) =
            load_tokenizer_and_config(tmp.path(), "causal", Some(16)).expect("load config");
        assert_eq!(config.arch, crate::kernels::Arch::Gpt2);
        assert_eq!(config.hidden_size, 16);
        assert_eq!(tokenizer.get_truncation().map(|t| t.max_length), Some(16));

        let weights = SafetensorsWeights::from_model_dir(tmp.path()).expect("weights load");
        assert_eq!(weights.len(), 16);
        assert!(!weights.is_empty());
        assert!(weights.get("transformer.wte.weight").is_some());
        assert!(weights.get("nonexistent").is_none());

        // 验证 GPT-2 Conv1D [in, out] → [out, in] 转置正确：
        // graph::forward 结果应与已按 [out, in] 准备的 MapWeights 一致。
        let raw = gpt2_tensor_entries();
        let mut expected_map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, shape, values) in &raw {
            if shape.len() == 2 && is_gpt2_conv1d_weight(name) {
                expected_map.insert(
                    name.clone(),
                    transpose_2d_row_major(values, shape[0], shape[1], name).unwrap(),
                );
            } else {
                expected_map.insert(name.clone(), values.clone());
            }
        }
        struct MapSource(HashMap<String, Vec<f32>>);
        impl WeightSource for MapSource {
            fn get(&self, name: &str) -> Option<&[f32]> {
                self.0.get(name).map(Vec::as_slice)
            }
        }
        let backend = CpuKernelBackend::new(1);
        let encodings = tokenizer
            .encode_batch(vec!["alpha beta gamma"], true)
            .unwrap();
        let from_files =
            encode_tokens_with_backend(&backend, &config, &weights, &encodings, 16).unwrap();
        let from_map =
            encode_tokens_with_backend(&backend, &config, &MapSource(expected_map), &encodings, 16)
                .unwrap();
        assert_eq!(from_files, from_map);
    }

    #[test]
    fn safetensors_supports_f16_and_bf16_and_rejects_other_dtype() {
        let tmp = tempfile::tempdir().unwrap();
        let f16_bytes: Vec<u8> = [1.5f32, -2.25]
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let bf16_bytes: Vec<u8> = [3.0f32, -0.5]
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let i32_bytes: Vec<u8> = [7i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let views = vec![
            (
                "a".to_string(),
                TensorView::new(Dtype::F16, vec![2], &f16_bytes).unwrap(),
            ),
            (
                "b".to_string(),
                TensorView::new(Dtype::BF16, vec![2], &bf16_bytes).unwrap(),
            ),
        ];
        let bytes = serialize(views, None).unwrap();
        fs::write(tmp.path().join("part-0.safetensors"), &bytes).unwrap();
        let weights = SafetensorsWeights::from_model_dir(tmp.path()).unwrap();
        assert_eq!(weights.get("a"), Some(&[1.5f32, -2.25][..]));
        assert_eq!(weights.get("b"), Some(&[3.0f32, -0.5][..]));

        let bad_views = vec![(
            "c".to_string(),
            TensorView::new(Dtype::I32, vec![1], &i32_bytes).unwrap(),
        )];
        fs::write(
            tmp.path().join("part-1.safetensors"),
            serialize(bad_views, None).unwrap(),
        )
        .unwrap();
        let err = SafetensorsWeights::from_model_dir(tmp.path()).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("dtype"));
    }

    #[test]
    fn safetensors_reads_shards_via_index_json_and_sorts_files() {
        let tmp = tempfile::tempdir().unwrap();
        write_f32_safetensors(
            &tmp.path().join("model-00002-of-00002.safetensors"),
            &[("t2".to_string(), vec![1], vec![2.0])],
        );
        write_f32_safetensors(
            &tmp.path().join("model-00001-of-00002.safetensors"),
            &[("t1".to_string(), vec![1], vec![1.0])],
        );
        // index 只引用分片 1；若实现误扫全部 *.safetensors，t2 也会被加载。
        let index = json!({ "weight_map": { "t1": "model-00001-of-00002.safetensors" } });
        fs::write(
            tmp.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        let weights = SafetensorsWeights::from_model_dir(tmp.path()).unwrap();
        assert_eq!(weights.len(), 1);
        assert_eq!(weights.get("t1"), Some(&[1.0][..]));
        assert_eq!(weights.get("t2"), None);

        // 缺失 index 中列出的分片必须报错。
        let bad_index = json!({ "weight_map": { "t3": "missing-shard.safetensors" } });
        fs::write(
            tmp.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&bad_index).unwrap(),
        )
        .unwrap();
        let err = SafetensorsWeights::from_model_dir(tmp.path()).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("missing-shard.safetensors"));
    }

    #[test]
    fn encode_determinism_and_empty_input() {
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), true);
        let encoder = TransformerStateEncoder::new(
            tmp.path().to_str().unwrap(),
            16,
            "causal",
            Some(256),
            16,
            "float32",
            1,
        )
        .expect("build encoder");
        assert_eq!(encoder.name(), "TransformerStateEncoder");
        assert_eq!(encoder.feature_dim(), 16);
        assert!(encoder.encode(&[]).unwrap().is_empty());

        let inputs = strings(&["alpha beta gamma", "delta epsilon zeta eta", "theta iota"]);
        let a = encoder.encode(&inputs).unwrap();
        let b = encoder.encode(&inputs).unwrap();
        assert_eq!(a, b, "encoding must be deterministic");
        assert_eq!(a.len(), 3);
        assert!(a
            .iter()
            .all(|row| row.len() == 16 && row.iter().all(|v| v.is_finite())));
        assert!(!a[0].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn batch_padding_does_not_pollute_pooled_features() {
        // 用因果 GPT-2 验证 masked_mean_pool：右侧 padding 位置不影响真实 token 的前向，
        // pooled 也只对 attention_mask=1 的位置求均值。
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), true);
        let encoder = TransformerStateEncoder::new(
            tmp.path().to_str().unwrap(),
            16,
            "causal",
            None,
            16,
            "float32",
            1,
        )
        .unwrap();
        let short = strings(&["alpha beta"]);
        let long = strings(&["alpha beta gamma delta epsilon zeta eta theta iota kappa"]);
        let alone = encoder.encode(&short).unwrap();
        let together = encoder
            .encode(&[short[0].clone(), long[0].clone()])
            .unwrap();
        let rev = encoder
            .encode(&[long[0].clone(), short[0].clone()])
            .unwrap();
        assert_close_rows(&alone, &[together[0].clone()], 1e-5);
        assert_close_rows(&alone, &[rev[1].clone()], 1e-5);
    }

    #[test]
    fn bert_batch_padding_does_not_pollute_pooled_features() {
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), false);
        let encoder = TransformerStateEncoder::new(
            tmp.path().to_str().unwrap(),
            16,
            "encoder",
            None,
            16,
            "float32",
            1,
        )
        .unwrap();
        let short = strings(&["alpha beta"]);
        let long = strings(&["alpha beta gamma delta epsilon zeta eta theta iota kappa"]);
        let alone = encoder.encode(&short).unwrap();
        let together = encoder
            .encode(&[short[0].clone(), long[0].clone()])
            .unwrap();
        let rev = encoder
            .encode(&[long[0].clone(), short[0].clone()])
            .unwrap();
        assert_close_rows(&alone, &[together[0].clone()], 1e-5);
        assert_close_rows(&alone, &[rev[1].clone()], 1e-5);
    }

    #[test]
    fn project_features_truncates_and_zero_pads() {
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), true);
        let states = strings(&["alpha beta gamma"]);
        let enc16 = TransformerStateEncoder::new(
            tmp.path().to_str().unwrap(),
            16,
            "causal",
            None,
            4,
            "float32",
            1,
        )
        .unwrap();
        let row16 = &enc16.encode(&states).unwrap()[0];

        let enc32 = TransformerStateEncoder::new(
            tmp.path().to_str().unwrap(),
            32,
            "causal",
            None,
            4,
            "float32",
            1,
        )
        .unwrap();
        let row32 = &enc32.encode(&states).unwrap()[0];
        assert_eq!(&row32[..16], &row16[..]);
        assert!(row32[16..].iter().all(|v| *v == 0.0));

        let enc5 = TransformerStateEncoder::new(
            tmp.path().to_str().unwrap(),
            5,
            "causal",
            None,
            4,
            "float32",
            1,
        )
        .unwrap();
        assert_eq!(&enc5.encode(&states).unwrap()[0][..], &row16[..5]);
    }

    #[test]
    fn encoder_kind_dtype_and_dimension_validation() {
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), false);
        let model_dir = tmp.path().to_str().unwrap();
        let causal_on_bert =
            TransformerStateEncoder::new(model_dir, 16, "causal", None, 4, "float32", 1)
                .unwrap_err();
        assert_eq!(causal_on_bert.code, ErrorCode::RequestInvalid);

        make_hf_dir(tmp.path(), true);
        let encoder_on_gpt2 =
            TransformerStateEncoder::new(model_dir, 16, "encoder", None, 4, "float32", 1)
                .unwrap_err();
        assert_eq!(encoder_on_gpt2.code, ErrorCode::RequestInvalid);

        make_hf_dir(tmp.path(), false);
        let fp16 = TransformerStateEncoder::new(model_dir, 16, "encoder", None, 4, "float16", 1)
            .unwrap_err();
        assert_eq!(fp16.code, ErrorCode::RequestInvalid);
        let unknown_dtype =
            TransformerStateEncoder::new(model_dir, 16, "encoder", None, 4, "fp8", 1).unwrap_err();
        assert_eq!(unknown_dtype.code, ErrorCode::RequestInvalid);
        assert!(unknown_dtype.message.contains("fp8"));

        for bad_fd in [0, 8193] {
            let err = TransformerStateEncoder::from_backend(
                Arc::new(CpuKernelBackend::new(1)),
                tmp.path(),
                bad_fd,
                "encoder",
                None,
                4,
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }
        for bad_bs in [0, 4097] {
            let err = TransformerStateEncoder::from_backend(
                Arc::new(CpuKernelBackend::new(1)),
                tmp.path(),
                16,
                "encoder",
                None,
                bad_bs,
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::RequestInvalid);
        }

        // max_length = Some(0) 按不截断处理（SPEC：none/0 → None）。
        let (cfg, tok) = load_tokenizer_and_config(tmp.path(), "encoder", Some(0)).unwrap();
        assert_eq!(cfg.arch, crate::kernels::Arch::Bert);
        assert!(tok.get_truncation().is_none());

        // 无 pad_token 的 tokenizer 复用 </s>。
        write_test_tokenizer(tmp.path(), false, true);
        let (_, tok_eos) = load_tokenizer_and_config(tmp.path(), "encoder", None).unwrap();
        let padding = tok_eos.get_padding().expect("padding configured");
        assert_eq!(padding.pad_token, "</s>");
        assert_eq!(padding.pad_id, 30);
        let long_states =
            strings(&["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"]);
        let enc_no_trunc =
            TransformerStateEncoder::new(model_dir, 16, "encoder", None, 4, "float32", 1).unwrap();
        let out = enc_no_trunc.encode(&long_states).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), 16);
    }

    #[test]
    fn missing_model_files_and_nonexistent_repo_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let missing_dir = tmp.path().join("incomplete-model");
        fs::create_dir_all(&missing_dir).unwrap();
        fs::write(missing_dir.join("config.json"), b"{}").unwrap();
        let err = resolve_model_dir(missing_dir.to_str().unwrap()).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("tokenizer.json"), "{}", err.message);
        assert!(err.message.contains("safetensors"), "{}", err.message);
        assert!(
            err.message
                .contains("missing required files: tokenizer.json"),
            "{}",
            err.message
        );

        fs::write(missing_dir.join("tokenizer.json"), b"{}").unwrap();
        let err = TransformerStateEncoder::new(
            missing_dir.to_str().unwrap(),
            16,
            "encoder",
            None,
            4,
            "float32",
            1,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        assert!(err.message.contains("safetensors"));

        // 绝不存在的随机 repo 名，不依赖、不修改进程级 HF_HOME 环境变量。
        let missing_repo = format!(
            "gsc-test-nonexistent-org-{}/missing-model-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let err = resolve_model_dir(&missing_repo).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        #[cfg(not(feature = "hf-download"))]
        assert!(err.message.contains("hf-download"));

        assert!(resolve_model_dir("   ").is_err());
    }

    #[test]
    fn resolve_model_dir_supports_local_dir_and_hf_cache_layout() {
        let tmp = tempfile::tempdir().unwrap();
        make_hf_dir(tmp.path(), true);
        let resolved = resolve_model_dir(tmp.path().to_str().unwrap()).unwrap();
        assert_eq!(resolved, tmp.path());

        let script_root = tmp.path().join("hf_home");
        let repo_dir = script_root.join("hub").join("models--org--nested--model");
        let snapshot = repo_dir.join("snapshots").join("abcdef123456");
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(repo_dir.join("refs")).unwrap();
        make_hf_dir(&snapshot, true);
        fs::write(repo_dir.join("refs").join("main"), b"abcdef123456\n").unwrap();

        // 用静态锁串行化对进程级 HF_HOME 的短暂读写，结束后恢复原值。
        static HF_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = HF_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("HF_HOME").ok();
        std::env::set_var("HF_HOME", &script_root);
        let cached = resolve_model_dir("org/nested/model");
        match prev {
            Some(val) => std::env::set_var("HF_HOME", val),
            None => std::env::remove_var("HF_HOME"),
        }
        assert_eq!(cached.unwrap(), snapshot);
    }

    #[test]
    fn safetensors_empty_dir_and_corrupt_file_error() {
        let tmp = tempfile::tempdir().unwrap();
        let err = SafetensorsWeights::from_model_dir(tmp.path()).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
        fs::write(
            tmp.path().join("model.safetensors"),
            b"not a safetensors file",
        )
        .unwrap();
        let err = SafetensorsWeights::from_model_dir(tmp.path()).unwrap_err();
        assert_eq!(err.code, ErrorCode::RequestInvalid);
    }
}
