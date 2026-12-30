//! 媒体子系统的校验、图像解码、视觉编码与特征融合（M11）。
//!
//! 行为真源：`~/code/tools/decision-cascade` v1.16.4（`src/encoder/vision.py`、
//! `src/media/video.py`、`api/server/service.py` 的
//! `_media_settings`/`_encode_media`/`_fuse`）。
//!
//! 契约锚：REQ-MEDIA-VALIDATION-1、REQ-MEDIA-FUSION-3。
//!
//! 错误消息不含路径与内容（`state`/图片/反馈体不进日志与错误），所有媒体
//! 校验失败统一映射为 [`ErrorCode::MediaInvalid`]，超时/解码失败 fail-closed。

pub mod video;

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use serde_json::{Map, Value};

use crate::backend::MediaItem;
use crate::error::{ErrorCode, GscDecisionError};

pub use video::{VideoInfo, VideoTool};

/// `media_weight` 默认值（REQ-MEDIA-FUSION-3）。
pub const DEFAULT_MEDIA_WEIGHT: f64 = 0.5;

/// 投影后视觉特征维度默认值（`MediaSettings::vision_dim`，REQ-MEDIA-FUSION-3）。
pub const DEFAULT_VISION_DIM: usize = 512;

/// `HashVisionEncoder` 默认维度（与参考实现 `VISION_FEATURE_DIM` 对齐）。
pub const DEFAULT_HASH_VISION_DIM: usize = 64;

/// 媒体 bytes / 文件默认大小上限（`DEFAULT_MEDIA_MAX_BYTES`，REQ-MEDIA-VALIDATION-1）。
pub const DEFAULT_MEDIA_MAX_BYTES: u64 = 10_000_000;

/// 图像/视频帧像素数默认上限（`DEFAULT_MEDIA_MAX_PIXELS`，REQ-MEDIA-VALIDATION-1）。
pub const DEFAULT_MEDIA_MAX_PIXELS: u64 = 40_000_000;

/// `vision_dim` 合法范围（REQ-MEDIA-FUSION-3）。
pub const VISION_DIM_RANGE: (usize, usize) = (1, 8192);

/// `max_bytes` 合法范围（REQ-MEDIA-VALIDATION-1）。
pub const MEDIA_MAX_BYTES_RANGE: (u64, u64) = (1, 100_000_000);

/// `max_pixels` 合法范围（REQ-MEDIA-VALIDATION-1）。
pub const MEDIA_MAX_PIXELS_RANGE: (u64, u64) = (1, 1_000_000_000);

/// 视频抽帧默认帧数（与参考实现 `DEFAULT_MAX_FRAMES` 对齐，REQ-MEDIA-VIDEO-2）。
pub const DEFAULT_MAX_FRAMES: usize = 8;

/// 视频抽帧最大帧数（与参考实现 `MAX_FRAMES` 对齐，REQ-MEDIA-VIDEO-2）。
pub const MAX_FRAMES: usize = 64;

/// blake2b 摘要长度 8 字节（64-bit，REQ-MEDIA-FUSION-3）。
type Blake2bDigest8 = Blake2b<U8>;

/// 媒体校验失败的统一错误构造（消息不含路径/内容，REQ-MEDIA-VALIDATION-1）。
pub(crate) fn media_invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::MediaInvalid, message)
}

/// 媒体解析与编码设置（REQ-MEDIA-VALIDATION-1、REQ-MEDIA-FUSION-3）。
///
/// `root` 为 `DECISION_MEDIA_ROOT` 白名单根目录；为 `None` 时禁止从文件系统
/// 读取路径，只接受 `bytes`、`data:` URI 与 inline 文本。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaSettings {
    /// 允许读取的媒体根目录；`None` 表示不读取文件系统。
    pub root: Option<PathBuf>,
    /// 单个媒体源的最大字节数。
    pub max_bytes: u64,
    /// 图像/视频帧的最大像素数。
    pub max_pixels: u64,
    /// 视觉特征投影维度（1..=8192）。
    pub vision_dim: usize,
}

impl Default for MediaSettings {
    fn default() -> Self {
        Self {
            root: None,
            max_bytes: DEFAULT_MEDIA_MAX_BYTES,
            max_pixels: DEFAULT_MEDIA_MAX_PIXELS,
            vision_dim: DEFAULT_VISION_DIM,
        }
    }
}

impl MediaSettings {
    /// 默认设置（无根目录、默认限额、`vision_dim = 512`）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 指定媒体根目录。
    pub fn with_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.root = Some(root.into());
        self
    }

    /// 配置层范围校验（REQ-MEDIA-VALIDATION-1）：越界返回 `MediaInvalid`。
    pub fn validate(&self) -> Result<(), GscDecisionError> {
        if !(VISION_DIM_RANGE.0..=VISION_DIM_RANGE.1).contains(&self.vision_dim) {
            return Err(media_invalid(format!(
                "vision_dim must be in [{}, {}], got {}",
                VISION_DIM_RANGE.0, VISION_DIM_RANGE.1, self.vision_dim
            )));
        }
        if !(MEDIA_MAX_BYTES_RANGE.0..=MEDIA_MAX_BYTES_RANGE.1).contains(&self.max_bytes) {
            return Err(media_invalid(format!(
                "media max_bytes must be in [{}, {}], got {}",
                MEDIA_MAX_BYTES_RANGE.0, MEDIA_MAX_BYTES_RANGE.1, self.max_bytes
            )));
        }
        if !(MEDIA_MAX_PIXELS_RANGE.0..=MEDIA_MAX_PIXELS_RANGE.1).contains(&self.max_pixels) {
            return Err(media_invalid(format!(
                "media max_pixels must be in [{}, {}], got {}",
                MEDIA_MAX_PIXELS_RANGE.0, MEDIA_MAX_PIXELS_RANGE.1, self.max_pixels
            )));
        }
        Ok(())
    }
}

/// 媒体字节的来源类型（用于审计/诊断，不参与决策）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaSource {
    /// 直接传入的 `bytes`。
    Bytes,
    /// `data:...;base64,...` URI。
    DataUri,
    /// 无媒体根目录时的 inline 文本。
    Inline,
    /// 媒体根目录内的文件路径。
    Path,
}

/// 解析后的媒体字节与来源（REQ-MEDIA-VALIDATION-1）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedMedia {
    /// 媒体原始字节。
    pub bytes: Vec<u8>,
    /// 字节来源。
    pub source: MediaSource,
}

impl ResolvedMedia {
    /// 取出底层字节。
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// 解析并校验媒体引用（REQ-MEDIA-VALIDATION-1）。
///
/// 规则与参考实现 `src/encoder/vision.py::_read_source` 对齐：
/// - `Bytes`：长度不得超过 `max_bytes`；
/// - `data:` URI：必须以 `;base64,` 编码，严格 base64 解码后检查长度；
/// - 无 `root`：按 inline UTF-8 字节处理，检查长度；
/// - 有 `root`：拒绝 symlink、拒绝逃逸根目录、要求普通文件、检查长度并在读取时
///   再次验证文件未增长（拒绝 TOCTOU）。
///
/// 所有错误均为 [`ErrorCode::MediaInvalid`]，消息不含路径与内容。
pub fn resolve_media_ref(
    item: &MediaItem,
    settings: &MediaSettings,
) -> Result<ResolvedMedia, GscDecisionError> {
    match item {
        MediaItem::Bytes(bytes) => {
            if bytes.len() as u64 > settings.max_bytes {
                return Err(media_invalid(format!(
                    "media bytes are too large: {} > {}",
                    bytes.len(),
                    settings.max_bytes
                )));
            }
            Ok(ResolvedMedia {
                bytes: bytes.clone(),
                source: MediaSource::Bytes,
            })
        }
        MediaItem::Text(text) => resolve_text_ref(text, settings),
    }
}

fn resolve_text_ref(
    reference: &str,
    settings: &MediaSettings,
) -> Result<ResolvedMedia, GscDecisionError> {
    if reference.starts_with("data:") {
        let bytes = decode_data_uri(reference)?;
        if bytes.len() as u64 > settings.max_bytes {
            return Err(media_invalid(format!(
                "media data URI is too large: {} > {}",
                bytes.len(),
                settings.max_bytes
            )));
        }
        return Ok(ResolvedMedia {
            bytes,
            source: MediaSource::DataUri,
        });
    }
    match &settings.root {
        None => {
            let bytes = reference.as_bytes().to_vec();
            if bytes.len() as u64 > settings.max_bytes {
                return Err(media_invalid(format!(
                    "inline media is too large: {} > {}",
                    bytes.len(),
                    settings.max_bytes
                )));
            }
            Ok(ResolvedMedia {
                bytes,
                source: MediaSource::Inline,
            })
        }
        Some(root) => {
            let bytes = read_file_under_root(root, reference, settings.max_bytes)?;
            Ok(ResolvedMedia {
                bytes,
                source: MediaSource::Path,
            })
        }
    }
}

/// 解码 `data:...;base64,...` URI；头缺 `;base64` 或负载非法 → `MediaInvalid`。
fn decode_data_uri(reference: &str) -> Result<Vec<u8>, GscDecisionError> {
    let Some((header, payload)) = reference.split_once(',') else {
        return Err(media_invalid("media data URI must be base64-encoded"));
    };
    if !header.contains(";base64") {
        return Err(media_invalid("media data URI must be base64-encoded"));
    }
    STANDARD
        .decode(payload)
        .map_err(|_| media_invalid("invalid base64 media data URI"))
}

/// 在 allow-listed 根目录内安全读取文件（禁止 symlink、禁止逃逸、拒绝增长）。
fn read_file_under_root(
    root: &Path,
    reference: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, GscDecisionError> {
    let root =
        fs::canonicalize(root).map_err(|_| media_invalid("media path cannot be resolved"))?;
    let raw = Path::new(reference);
    let source = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        root.join(raw)
    };
    let link_meta =
        fs::symlink_metadata(&source).map_err(|_| media_invalid("media path cannot be read"))?;
    if link_meta.file_type().is_symlink() {
        return Err(media_invalid("media path is a symlink"));
    }
    let candidate =
        fs::canonicalize(&source).map_err(|_| media_invalid("media path cannot be resolved"))?;
    if !candidate.starts_with(&root) {
        return Err(media_invalid("media path escapes media root"));
    }
    let info = fs::metadata(&candidate).map_err(|_| media_invalid("media path cannot be read"))?;
    if !info.is_file() {
        return Err(media_invalid("media path is not a regular file"));
    }
    if info.len() > max_bytes {
        return Err(media_invalid(format!(
            "media file is too large: {} > {}",
            info.len(),
            max_bytes
        )));
    }
    let file =
        open_read_nofollow(&candidate).map_err(|_| media_invalid("media path cannot be read"))?;
    let mut handle = file.take(max_bytes.saturating_add(1));
    let mut data = Vec::new();
    handle
        .read_to_end(&mut data)
        .map_err(|_| media_invalid("media path cannot be read"))?;
    if data.len() as u64 > max_bytes {
        return Err(media_invalid(format!(
            "media file grew beyond {max_bytes} bytes"
        )));
    }
    Ok(data)
}

fn open_read_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path)
}

/// 解码后的 RGB8 图像（REQ-MEDIA-VALIDATION-1）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    /// 图像宽度（像素）。
    pub width: u32,
    /// 图像高度（像素）。
    pub height: u32,
    /// 紧凑 RGB8 像素数据（长度 = width * height * 3）。
    pub rgb8: Vec<u8>,
}

/// 只读取图像宽高（不完整解码；用于先做像素上限检查，REQ-MEDIA-VALIDATION-1）。
///
/// 未启用 `vision` feature 时返回 `MediaInvalid("image decoding not enabled")`。
pub fn image_dimensions(bytes: &[u8]) -> Result<(u32, u32), GscDecisionError> {
    imp::dimensions(bytes)
}

/// 校验像素数并解码为 RGB8（REQ-MEDIA-VALIDATION-1）。
///
/// 先用 `into_dimensions()` 检查 `width * height <= max_pixels`（防解压炸弹），
/// 再完整解码并转 RGB8；任何失败均为 `MediaInvalid`。
pub fn decode_image_rgb8(bytes: &[u8], max_pixels: u64) -> Result<DecodedImage, GscDecisionError> {
    if max_pixels == 0 {
        return Err(media_invalid("max_pixels must be > 0"));
    }
    let (width, height) = imp::dimensions(bytes)?;
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels > max_pixels {
        return Err(media_invalid(format!(
            "image is too large: {width}x{height} > {max_pixels} pixels"
        )));
    }
    imp::decode_rgb8(bytes, width, height)
}

#[cfg(feature = "vision")]
mod imp {
    use std::io::Cursor;

    use image::ImageReader;

    use super::{media_invalid, DecodedImage};
    use crate::error::GscDecisionError;

    pub(super) fn dimensions(bytes: &[u8]) -> Result<(u32, u32), GscDecisionError> {
        let reader = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|_| media_invalid("image cannot be decoded"))?;
        reader
            .into_dimensions()
            .map_err(|_| media_invalid("image cannot be decoded"))
    }

    pub(super) fn decode_rgb8(
        bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DecodedImage, GscDecisionError> {
        let decoded =
            image::load_from_memory(bytes).map_err(|_| media_invalid("image cannot be decoded"))?;
        let rgb = decoded.to_rgb8();
        let (actual_width, actual_height) = (rgb.width(), rgb.height());
        if actual_width != width || actual_height != height {
            return Err(media_invalid("image cannot be decoded"));
        }
        Ok(DecodedImage {
            width: actual_width,
            height: actual_height,
            rgb8: rgb.into_raw(),
        })
    }
}

#[cfg(not(feature = "vision"))]
mod imp {
    use super::{media_invalid, DecodedImage};
    use crate::error::GscDecisionError;

    pub(super) fn dimensions(_bytes: &[u8]) -> Result<(u32, u32), GscDecisionError> {
        Err(media_invalid("image decoding not enabled"))
    }

    pub(super) fn decode_rgb8(
        _bytes: &[u8],
        _width: u32,
        _height: u32,
    ) -> Result<DecodedImage, GscDecisionError> {
        Err(media_invalid("image decoding not enabled"))
    }
}

/// 视觉编码器抽象（REQ-MEDIA-FUSION-3）。
///
/// 输入为已解析的原始字节：图片为单个媒体的字节；视频为逐帧 PNG 字节列表。
pub trait VisionEncoder: Send + Sync {
    /// 每张图片编码为一个特征向量（每行长度 = [`VisionEncoder::dim`]）。
    fn encode_images(&self, images: &[Vec<u8>]) -> Result<Vec<Vec<f32>>, GscDecisionError>;
    /// 每个视频按其帧编码为一个特征向量。
    fn encode_videos(&self, videos: &[Vec<Vec<u8>>]) -> Result<Vec<Vec<f32>>, GscDecisionError>;
    /// 特征维度。
    fn dim(&self) -> usize;
    /// 编码器名称。
    fn name(&self) -> &str;
}

/// 确定性离线视觉编码器：blake2b 分块哈希到 `dim` 维向量（REQ-MEDIA-FUSION-3）。
///
/// 与参考实现 `HashVisionEncoder` 对齐：按 64 字节分块，每块
/// `blake2b(digest_size=8)` 取大端 u64 `% dim` 累加 1.0，再做 L2 归一化；
/// 空输入返回零向量。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashVisionEncoder {
    dim: usize,
}

impl HashVisionEncoder {
    /// 以给定维度构造编码器；维度须在 `1..=8192`（越界 → `MediaInvalid`）。
    pub fn new(dim: usize) -> Result<Self, GscDecisionError> {
        if !(VISION_DIM_RANGE.0..=VISION_DIM_RANGE.1).contains(&dim) {
            return Err(media_invalid(format!(
                "vision dim must be in [{}, {}], got {dim}",
                VISION_DIM_RANGE.0, VISION_DIM_RANGE.1
            )));
        }
        Ok(Self { dim })
    }

    /// 默认维度（[`DEFAULT_HASH_VISION_DIM`] = 64）的编码器。
    pub fn with_default_dim() -> Self {
        Self {
            dim: DEFAULT_HASH_VISION_DIM,
        }
    }
}

impl Default for HashVisionEncoder {
    fn default() -> Self {
        Self::with_default_dim()
    }
}

impl VisionEncoder for HashVisionEncoder {
    fn encode_images(&self, images: &[Vec<u8>]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        Ok(images
            .iter()
            .map(|data| hash_vector(data, self.dim))
            .collect())
    }

    fn encode_videos(&self, videos: &[Vec<Vec<u8>>]) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        let mut rows = Vec::with_capacity(videos.len());
        for frames in videos {
            if frames.is_empty() {
                return Err(media_invalid("video has no frames"));
            }
            let frame_vectors: Vec<Vec<f32>> = frames
                .iter()
                .map(|frame| hash_vector(frame, self.dim))
                .collect();
            let mean = mean_rows(&frame_vectors, self.dim)?
                .ok_or_else(|| media_invalid("video has no frames"))?;
            rows.push(mean);
        }
        Ok(rows)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn name(&self) -> &str {
        "hash_vision"
    }
}

/// `hash_vector`：64 字节分块 blake2b(digest_size=8) → 大端 u64 % dim 累加 → L2 归一化。
fn hash_vector(data: &[u8], dim: usize) -> Vec<f32> {
    let mut accumulator = vec![0.0f64; dim];
    for chunk in data.chunks(64) {
        let mut hasher = Blake2bDigest8::new();
        hasher.update(chunk);
        let digest = hasher.finalize();
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&digest[..8]);
        let index = (u64::from_be_bytes(bytes) % dim as u64) as usize;
        accumulator[index] += 1.0;
    }
    let norm = accumulator
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        accumulator
            .iter()
            .map(|value| (value / norm) as f32)
            .collect()
    } else {
        vec![0.0f32; dim]
    }
}

/// 对等长特征行求逐元素均值；空列表返回 `Ok(None)`，维度不一致报错。
fn mean_rows(rows: &[Vec<f32>], dim: usize) -> Result<Option<Vec<f32>>, GscDecisionError> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mut accumulator = vec![0.0f64; dim];
    for row in rows {
        if row.len() != dim {
            return Err(media_invalid(
                "vision encoder returned wrong feature dimension",
            ));
        }
        for (slot, value) in accumulator.iter_mut().zip(row.iter()) {
            *slot += f64::from(*value);
        }
    }
    let count = rows.len() as f64;
    Ok(Some(
        accumulator
            .into_iter()
            .map(|value| (value / count) as f32)
            .collect(),
    ))
}

/// 编码媒体并合并为状态级媒体向量（REQ-MEDIA-FUSION-3）。
///
/// 与参考实现 `DecisionService._encode_media` 对齐：`images` 编码后按行求均值，
/// `videos` 编码后按行求均值，再把各模态均值再求均值；无任何媒体返回 `None`。
/// `max_frames` 须在 `1..=64`，`media_weight` 须为有限值且在 `[0.0, 1.0]`。
pub fn encode_media(
    images: Option<&[Vec<u8>]>,
    videos: Option<&[Vec<Vec<u8>>]>,
    encoder: &dyn VisionEncoder,
    max_frames: usize,
    media_weight: f64,
) -> Result<Option<Vec<f32>>, GscDecisionError> {
    validate_max_frames(max_frames)?;
    validate_media_weight(media_weight)?;
    let dim = encoder.dim();
    if dim == 0 {
        return Err(media_invalid("vision encoder dimension must be positive"));
    }
    let mut groups: Vec<Vec<f32>> = Vec::new();
    if let Some(list) = images.filter(|list| !list.is_empty()) {
        let encoded = encoder.encode_images(list)?;
        let mean = mean_rows(&encoded, dim)?
            .ok_or_else(|| media_invalid("vision encoder returned no features"))?;
        groups.push(mean);
    }
    if let Some(list) = videos.filter(|list| !list.is_empty()) {
        let encoded = encoder.encode_videos(list)?;
        let mean = mean_rows(&encoded, dim)?
            .ok_or_else(|| media_invalid("vision encoder returned no features"))?;
        groups.push(mean);
    }
    mean_rows(&groups, dim)
}

/// 截断/右补零投影（等价 `torch.eye(target_dim, source.len()) @ source`，REQ-MEDIA-FUSION-3）。
pub fn project_features(source: &[f32], target_dim: usize) -> Vec<f32> {
    let mut projected = vec![0.0f32; target_dim];
    let copy_len = source.len().min(target_dim);
    projected[..copy_len].copy_from_slice(&source[..copy_len]);
    projected
}

/// 把媒体向量按权重融合进状态特征（REQ-MEDIA-FUSION-3）。
///
/// 行为对齐参考实现 `DecisionService._fuse`：
/// `features + weight * project(media)`；`weight == 0.0` 时不做任何修改。
/// 投影规则：`media` 比目标维度长则截断取前 `target_dim` 列，短则右侧补零。
pub fn fuse_features(features: &mut [Vec<f32>], media: &[f32], weight: f64) {
    if weight == 0.0 || features.is_empty() {
        return;
    }
    let scale = weight as f32;
    let first_dim = features[0].len();
    if features.iter().all(|row| row.len() == first_dim) {
        let projected = project_features(media, first_dim);
        for row in features.iter_mut() {
            for (slot, value) in row.iter_mut().zip(projected.iter()) {
                *slot += scale * *value;
            }
        }
        return;
    }
    for row in features.iter_mut() {
        let projected = project_features(media, row.len());
        for (slot, value) in row.iter_mut().zip(projected.iter()) {
            *slot += scale * *value;
        }
    }
}

/// 校验抽帧数在 `1..=64`（REQ-MEDIA-VIDEO-2）。
pub fn validate_max_frames(max_frames: usize) -> Result<(), GscDecisionError> {
    if (1..=MAX_FRAMES).contains(&max_frames) {
        Ok(())
    } else {
        Err(media_invalid("max_frames must be an int in [1, 64]"))
    }
}

/// 校验媒体权重为有限值且落在 `[0.0, 1.0]`（REQ-MEDIA-FUSION-3）。
pub fn validate_media_weight(weight: f64) -> Result<(), GscDecisionError> {
    if weight.is_finite() && (0.0..=1.0).contains(&weight) {
        Ok(())
    } else {
        Err(media_invalid(
            "media_weight must be a finite number in [0.0, 1.0]",
        ))
    }
}

/// 从 `media_kwargs` 解析 `(max_frames, media_weight)`（REQ-MEDIA-VIDEO-2、REQ-MEDIA-FUSION-3）。
///
/// 缺省为 `(8, 0.5)`；`max_frames` 必须是 `[1, 64]` 内的 JSON 整数（浮点/布尔/字符串
/// 均拒绝），`media_weight` 必须是 `[0.0, 1.0]` 内的有限 JSON 数值；非法一律
/// `ErrorCode::MediaInvalid`。
pub fn media_settings_from_kwargs(
    media_kwargs: Option<&Map<String, Value>>,
) -> Result<(usize, f64), GscDecisionError> {
    let mut max_frames = DEFAULT_MAX_FRAMES;
    let mut weight = DEFAULT_MEDIA_WEIGHT;
    if let Some(kwargs) = media_kwargs {
        if let Some(value) = kwargs.get("max_frames") {
            max_frames = match value {
                Value::Number(number) => match number.as_u64() {
                    Some(raw) => usize::try_from(raw)
                        .map_err(|_| media_invalid("max_frames must be an int in [1, 64]"))?,
                    None => return Err(media_invalid("max_frames must be an int in [1, 64]")),
                },
                _ => return Err(media_invalid("max_frames must be an int in [1, 64]")),
            };
            validate_max_frames(max_frames)?;
        }
        if let Some(value) = kwargs.get("media_weight") {
            weight = match value {
                Value::Number(number) => number.as_f64().ok_or_else(|| {
                    media_invalid("media_weight must be a finite number in [0.0, 1.0]")
                })?,
                _ => {
                    return Err(media_invalid(
                        "media_weight must be a finite number in [0.0, 1.0]",
                    ))
                }
            };
            validate_media_weight(weight)?;
        }
    }
    Ok((max_frames, weight))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let counter = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "gsc-media-{tag}-{}-{nanos}-{counter}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn item_text(text: &str) -> MediaItem {
        MediaItem::Text(text.to_string())
    }

    fn item_bytes(bytes: &[u8]) -> MediaItem {
        MediaItem::Bytes(bytes.to_vec())
    }

    fn approx(actual: f32, expected: f32) -> bool {
        (actual - expected).abs() <= 1e-6
    }

    #[test]
    fn resolve_bytes_size_limits() {
        let settings = MediaSettings {
            max_bytes: 4,
            ..MediaSettings::default()
        };
        let resolved = resolve_media_ref(&item_bytes(b"abcd"), &settings).expect("bytes in limit");
        assert_eq!(resolved.bytes, b"abcd");
        assert_eq!(resolved.source, MediaSource::Bytes);
        let err = resolve_media_ref(&item_bytes(b"abcde"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("media bytes are too large"));
        assert_eq!(resolved.into_bytes(), b"abcd");
    }

    #[test]
    fn resolve_data_uri_base64() {
        let settings = MediaSettings::default();
        let payload = STANDARD.encode(b"hello-image");
        let item = item_text(&format!("data:image/png;base64,{payload}"));
        let resolved = resolve_media_ref(&item, &settings).expect("valid data URI");
        assert_eq!(resolved.bytes, b"hello-image");
        assert_eq!(resolved.source, MediaSource::DataUri);
        let empty = resolve_media_ref(&item_text("data:image/png;base64,"), &settings)
            .expect("empty payload decodes");
        assert!(empty.bytes.is_empty());
    }

    #[test]
    fn resolve_data_uri_invalid() {
        let settings = MediaSettings::default();
        let err = resolve_media_ref(&item_text("data:image/png,raw"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("base64"));
        let err =
            resolve_media_ref(&item_text("data:image/png;base64,***"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("invalid base64"));
        let small = MediaSettings {
            max_bytes: 2,
            ..MediaSettings::default()
        };
        let payload = STANDARD.encode(b"hello");
        let err = resolve_media_ref(
            &item_text(&format!("data:image/png;base64,{payload}")),
            &small,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("data URI is too large"));
        assert!(!err.message.contains("hello"));
    }

    #[test]
    fn resolve_inline_without_root() {
        let settings = MediaSettings {
            max_bytes: 5,
            ..MediaSettings::default()
        };
        let resolved = resolve_media_ref(&item_text("plain"), &settings).expect("inline fits");
        assert_eq!(resolved.bytes, b"plain");
        assert_eq!(resolved.source, MediaSource::Inline);
        let err = resolve_media_ref(&item_text("plain!"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("inline media is too large"));
    }

    #[test]
    fn resolve_path_inside_root() {
        let dir = TempDir::new("path-ok");
        let root = dir.path().join("root");
        fs::create_dir_all(&root).expect("root dir");
        let file = root.join("image.bin");
        fs::write(&file, b"image-bytes").expect("write media");
        // 文件长度恰好等于 max_bytes 时必须允许。
        let settings = MediaSettings {
            root: Some(root.clone()),
            max_bytes: 11,
            ..MediaSettings::default()
        };
        let resolved = resolve_media_ref(&item_text("image.bin"), &settings).expect("relative");
        assert_eq!(resolved.bytes, b"image-bytes");
        assert_eq!(resolved.source, MediaSource::Path);
        let absolute = file.to_str().expect("utf8 path");
        let resolved = resolve_media_ref(&item_text(absolute), &settings).expect("absolute");
        assert_eq!(resolved.bytes, b"image-bytes");
        assert_eq!(resolved.source, MediaSource::Path);
    }

    #[test]
    fn resolve_path_rejects_escape_and_outside() {
        let dir = TempDir::new("path-escape");
        let root = dir.path().join("root");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&root).expect("root dir");
        fs::create_dir_all(&outside).expect("outside dir");
        fs::write(outside.join("secret.bin"), b"secret").expect("write outside");
        let settings = MediaSettings {
            root: Some(root),
            ..MediaSettings::default()
        };
        let err = resolve_media_ref(&item_text("../outside/secret.bin"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("escapes media root"));
        let absolute = outside.join("secret.bin");
        let err =
            resolve_media_ref(&item_text(absolute.to_str().expect("utf8")), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("escapes media root"));
        assert!(!err.message.contains("secret"));
    }

    #[test]
    fn resolve_path_rejects_symlink() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let dir = TempDir::new("path-symlink");
            let root = dir.path().join("root");
            fs::create_dir_all(&root).expect("root dir");
            fs::write(root.join("real.bin"), b"data").expect("write real");
            symlink(root.join("real.bin"), root.join("link.bin")).expect("symlink");
            let settings = MediaSettings {
                root: Some(root),
                ..MediaSettings::default()
            };
            let err = resolve_media_ref(&item_text("link.bin"), &settings).unwrap_err();
            assert_eq!(err.code, ErrorCode::MediaInvalid);
            assert!(err.message.contains("symlink"));
        }
    }

    #[test]
    fn resolve_path_rejects_non_regular_and_large() {
        let dir = TempDir::new("path-misc");
        let root = dir.path().join("root");
        fs::create_dir_all(root.join("nested")).expect("nested dir");
        fs::write(root.join("big.bin"), [1u8; 10]).expect("write big");
        let settings = MediaSettings {
            root: Some(root),
            max_bytes: 5,
            ..MediaSettings::default()
        };
        let err = resolve_media_ref(&item_text("nested"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("not a regular file"));
        let err = resolve_media_ref(&item_text("big.bin"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("too large"));
        let err = resolve_media_ref(&item_text("missing.bin"), &settings).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(!err.message.contains("missing.bin"));
    }

    #[test]
    fn hash_vision_matches_python_fixtures() {
        // fixture 来自 python3:
        // hashlib.blake2b(chunk, digest_size=8).digest() -> int.from_bytes(d, "big") % 64
        // b"abc" -> bucket 25; b"GIF89a-test-image-bytes" -> bucket 37;
        // b"x"*130 -> buckets 57 (1/sqrt(5)) 与 60 (2/sqrt(5))。
        let encoder = HashVisionEncoder::new(64).expect("dim 64");
        let rows = encoder
            .encode_images(&[
                b"abc".to_vec(),
                b"GIF89a-test-image-bytes".to_vec(),
                vec![b'x'; 130],
            ])
            .expect("encode images");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].len(), 64);
        assert_eq!(rows[0][25], 1.0);
        assert_eq!(rows[1][37], 1.0);
        assert!(approx(rows[2][57], 0.447213_6));
        assert!(approx(rows[2][60], 0.894427_2));
        assert_eq!(rows[2].iter().filter(|value| **value != 0.0).count(), 2);
        // 非默认维度：任意维度下向量 L2 范数为 1。
        let small = HashVisionEncoder::new(8).expect("dim 8");
        let row = &small.encode_images(&[b"abc".to_vec()]).expect("encode")[0];
        assert_eq!(row.len(), 8);
        let norm: f32 = row.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!(approx(norm, 1.0));
        assert_eq!(
            HashVisionEncoder::new(0).unwrap_err().code,
            ErrorCode::MediaInvalid
        );
        assert_eq!(
            HashVisionEncoder::new(8193).unwrap_err().code,
            ErrorCode::MediaInvalid
        );
    }

    #[test]
    fn hash_vision_empty_inputs_and_video_mean() {
        let encoder = HashVisionEncoder::new(64).expect("dim 64");
        assert!(encoder.encode_images(&[]).expect("empty images").is_empty());
        assert!(encoder.encode_videos(&[]).expect("empty videos").is_empty());
        let zero = &encoder.encode_images(&[Vec::new()]).expect("zero vector")[0];
        assert!(zero.iter().all(|value| *value == 0.0));
        assert_eq!(encoder.dim(), 64);
        assert_eq!(encoder.name(), "hash_vision");

        let frame_a = b"frame-a".to_vec();
        let frame_b = b"frame-b".to_vec();
        let videos = vec![vec![frame_a.clone(), frame_b.clone()]];
        let encoded = encoder.encode_videos(&videos).expect("encode video");
        assert_eq!(encoded.len(), 1);
        let direct_a = &encoder.encode_images(&[frame_a]).expect("a")[0];
        let direct_b = &encoder.encode_images(&[frame_b]).expect("b")[0];
        for (index, value) in encoded[0].iter().enumerate() {
            let expected = ((f64::from(direct_a[index]) + f64::from(direct_b[index])) / 2.0) as f32;
            assert!(approx(*value, expected), "index {index}");
        }
        let err = encoder.encode_videos(&[Vec::new()]).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("no frames"));
    }

    #[test]
    fn encode_media_combines_modalities() {
        let encoder = HashVisionEncoder::new(64).expect("dim 64");
        assert!(encode_media(None, None, &encoder, 8, 0.5)
            .expect("no media")
            .is_none());
        assert!(encode_media(Some(&[]), Some(&[]), &encoder, 8, 0.5)
            .expect("empty lists")
            .is_none());

        let images = vec![b"img-1".to_vec(), b"img-2".to_vec()];
        let videos = vec![vec![b"frame-1".to_vec(), b"frame-2".to_vec()]];
        let combined = encode_media(Some(&images), Some(&videos), &encoder, 8, 0.5)
            .expect("combined")
            .expect("some vector");
        assert_eq!(combined.len(), 64);
        let image_vectors = encoder.encode_images(&images).expect("encode images");
        let image_mean: Vec<f32> = image_vectors[0]
            .iter()
            .zip(image_vectors[1].iter())
            .map(|(left, right)| ((f64::from(*left) + f64::from(*right)) / 2.0) as f32)
            .collect();
        let video_row = &encoder.encode_videos(&videos).expect("encode videos")[0];
        for index in 0..64 {
            let expected =
                ((f64::from(image_mean[index]) + f64::from(video_row[index])) / 2.0) as f32;
            assert!(approx(combined[index], expected), "index {index}");
        }
        let only_images = encode_media(Some(&images), None, &encoder, 8, 0.5)
            .expect("images only")
            .expect("some vector");
        for (actual, expected) in only_images.iter().zip(image_mean.iter()) {
            assert!(approx(*actual, *expected));
        }
        assert_eq!(
            encode_media(None, None, &encoder, 0, 0.5).unwrap_err().code,
            ErrorCode::MediaInvalid
        );
        assert_eq!(
            encode_media(None, None, &encoder, 8, 1.5).unwrap_err().code,
            ErrorCode::MediaInvalid
        );
        assert_eq!(
            encode_media(None, None, &encoder, 65, 0.5)
                .unwrap_err()
                .code,
            ErrorCode::MediaInvalid
        );
    }

    #[test]
    fn fuse_features_projection_and_zero_weight() {
        let mut features = vec![vec![1.0f32, 2.0, 3.0], vec![0.0, 0.0, 0.0]];
        // media 比特征维长：截断多余列（99.0 被丢弃）。
        fuse_features(&mut features, &[0.5, 1.0, -1.0, 99.0], 0.5);
        assert!(approx(features[0][0], 1.25));
        assert!(approx(features[0][1], 2.5));
        assert!(approx(features[0][2], 2.5));
        assert!(approx(features[1][0], 0.25));
        assert!(approx(features[1][1], 0.5));
        assert!(approx(features[1][2], -0.5));

        // media 比特征维短：右侧补零。
        let mut features = vec![vec![1.0f32, 2.0, 3.0, 4.0]];
        fuse_features(&mut features, &[1.0], 1.0);
        assert_eq!(features[0], vec![2.0, 2.0, 3.0, 4.0]);

        // weight == 0 为 no-op。
        let mut features = vec![vec![1.0f32, 2.0]];
        fuse_features(&mut features, &[5.0, 5.0], 0.0);
        assert_eq!(features[0], vec![1.0, 2.0]);

        // 非等长行逐行投影。
        let mut features = vec![vec![0.0f32], vec![0.0, 0.0]];
        fuse_features(&mut features, &[2.0, 4.0], 0.5);
        assert_eq!(features[0], vec![1.0]);
        assert_eq!(features[1], vec![1.0, 2.0]);

        // 空特征集不 panic。
        let mut empty: Vec<Vec<f32>> = Vec::new();
        fuse_features(&mut empty, &[1.0], 0.5);
        assert!(empty.is_empty());

        assert_eq!(project_features(&[1.0, 2.0, 3.0], 2), vec![1.0, 2.0]);
        assert_eq!(project_features(&[1.0], 3), vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn media_settings_from_kwargs_validation() {
        assert!(MediaSettings::default().validate().is_ok());
        assert_eq!(
            MediaSettings {
                vision_dim: 0,
                ..MediaSettings::default()
            }
            .validate()
            .unwrap_err()
            .code,
            ErrorCode::MediaInvalid
        );
        assert!(MediaSettings {
            max_bytes: 0,
            ..MediaSettings::default()
        }
        .validate()
        .is_err());
        assert!(MediaSettings {
            max_pixels: 1_000_000_001,
            ..MediaSettings::default()
        }
        .validate()
        .is_err());

        assert_eq!(
            media_settings_from_kwargs(None).expect("defaults"),
            (8, 0.5)
        );
        let empty = Map::new();
        assert_eq!(
            media_settings_from_kwargs(Some(&empty)).expect("empty kwargs"),
            (8, 0.5)
        );
        let mut kwargs = Map::new();
        kwargs.insert("max_frames".to_string(), Value::from(64));
        kwargs.insert("media_weight".to_string(), Value::from(1.0));
        assert_eq!(
            media_settings_from_kwargs(Some(&kwargs)).expect("upper bounds"),
            (64, 1.0)
        );
        let mut kwargs = Map::new();
        kwargs.insert("max_frames".to_string(), Value::from(1));
        kwargs.insert("media_weight".to_string(), Value::from(0));
        assert_eq!(
            media_settings_from_kwargs(Some(&kwargs)).expect("lower bounds"),
            (1, 0.0)
        );

        for bad in [
            Value::from(0),
            Value::from(65),
            Value::from(2.5),
            Value::from(-1),
            Value::Bool(true),
            Value::String("8".to_string()),
            Value::Null,
        ] {
            let mut kwargs = Map::new();
            kwargs.insert("max_frames".to_string(), bad.clone());
            let err = media_settings_from_kwargs(Some(&kwargs)).unwrap_err();
            assert_eq!(err.code, ErrorCode::MediaInvalid, "max_frames {bad:?}");
            assert!(err.message.contains("max_frames"));
        }
        for bad in [
            Value::from(-0.1),
            Value::from(1.1),
            Value::from(2),
            Value::Bool(true),
            Value::String("0.5".to_string()),
            Value::Null,
        ] {
            let mut kwargs = Map::new();
            kwargs.insert("media_weight".to_string(), bad.clone());
            let err = media_settings_from_kwargs(Some(&kwargs)).unwrap_err();
            assert_eq!(err.code, ErrorCode::MediaInvalid, "media_weight {bad:?}");
            assert!(err.message.contains("media_weight"));
        }
        assert_eq!(
            validate_media_weight(f64::NAN).unwrap_err().code,
            ErrorCode::MediaInvalid
        );
        assert!(validate_media_weight(f64::INFINITY).is_err());
    }

    #[test]
    fn decode_image_invalid_bytes() {
        let err = decode_image_rgb8(b"not an image", DEFAULT_MEDIA_MAX_PIXELS).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        let err = image_dimensions(b"not an image").unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        let err = decode_image_rgb8(b"not an image", 0).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);

        #[cfg(feature = "vision")]
        {
            // 1x1 PNG fixture。
            let png = STANDARD
                .decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
                )
                .expect("png fixture");
            assert_eq!(image_dimensions(&png).expect("dims"), (1, 1));
            let decoded = decode_image_rgb8(&png, 1).expect("decode rgb8");
            assert_eq!(decoded.width, 1);
            assert_eq!(decoded.height, 1);
            assert_eq!(decoded.rgb8.len(), 3);
        }
        #[cfg(not(feature = "vision"))]
        {
            let err = decode_image_rgb8(&[0x89, b'P', b'N', b'G'], 1).unwrap_err();
            assert_eq!(err.code, ErrorCode::MediaInvalid);
            assert!(err.message.contains("not enabled"));
        }
    }
}
