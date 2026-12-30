//! 视频探针与抽帧（ffprobe/ffmpeg 子进程，M11）。
//!
//! 行为真源：`~/code/tools/decision-cascade` v1.16.4（`src/media/video.py`）。
//!
//! 契约锚：REQ-MEDIA-VIDEO-2。
//!
//! 设计要点：
//! - 视频不在进程内解码：`ffprobe` 读时长/分辨率，`ffmpeg` 通过 `image2pipe`
//!   产出 PNG 帧，随后走普通图像管线；
//! - 错误消息不含路径、stderr 或 `state`（防泄漏）；
//! - 子进程带超时（`try_wait` 5ms 轮询 + 超时 kill），避免请求被挂死。

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::{
    decode_image_rgb8, media_invalid, validate_max_frames, DEFAULT_MEDIA_MAX_BYTES,
    DEFAULT_MEDIA_MAX_PIXELS,
};
use crate::error::GscDecisionError;

/// `ffmpeg` 最低支持版本 `(major, minor)`（需要 `-frames:v`、`image2pipe`、JSON 输出）。
pub const FFMPEG_MIN_VERSION: (u32, u32) = (4, 4);

/// 视频允许的最长时长默认值（秒）。
pub const DEFAULT_MAX_SECONDS: f64 = 120.0;

/// 子进程超时默认值（秒）。
pub const DEFAULT_TIMEOUT_SECONDS: f64 = 10.0;

/// 采样帧率上限（秒内最多采样帧数，与参考实现 `MAX_SAMPLE_FPS` 对齐）。
pub const MAX_SAMPLE_FPS: f64 = 30.0;

/// 支持的 `DECISION_VIDEO` 模式。
pub const VIDEO_MODES: [&str; 3] = ["auto", "on", "off"];

/// PNG 文件签名（用于按签名切分 `image2pipe` 输出）。
pub const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

const POLL_INTERVAL: Duration = Duration::from_millis(5);

const FFMPEG_MISSING_MESSAGE: &str = "ffmpeg is required for video; install it: \
     apt install ffmpeg / dnf install ffmpeg (RPM Fusion)";

/// 视频流元数据（对应参考实现 `VideoInfo`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    /// 帧宽度（像素）。
    pub width: u32,
    /// 帧高度（像素）。
    pub height: u32,
    /// 时长（秒）。
    pub duration: f64,
}

/// 已定位的 ffmpeg/ffprobe 工具集（REQ-MEDIA-VIDEO-2）。
#[derive(Clone, Debug, PartialEq)]
pub struct VideoTool {
    /// `ffmpeg` 可执行文件路径。
    pub ffmpeg: PathBuf,
    /// `ffprobe` 可执行文件路径。
    pub ffprobe: PathBuf,
    /// 视频允许的最长时长（秒，必须 > 0）。
    pub max_seconds: f64,
    /// 单次子进程调用超时（必须 > 0）。
    pub timeout: Duration,
}

impl VideoTool {
    /// 构造工具集并校验 `max_seconds`/`timeout`（越界 → `MediaInvalid`）。
    pub fn new(
        ffmpeg: impl Into<PathBuf>,
        ffprobe: impl Into<PathBuf>,
        max_seconds: f64,
        timeout: Duration,
    ) -> Result<Self, GscDecisionError> {
        if !max_seconds.is_finite() || max_seconds <= 0.0 {
            return Err(media_invalid("max_seconds must be > 0"));
        }
        if timeout.is_zero() {
            return Err(media_invalid("timeout must be > 0"));
        }
        Ok(Self {
            ffmpeg: ffmpeg.into(),
            ffprobe: ffprobe.into(),
            max_seconds,
            timeout,
        })
    }

    /// 按 `DECISION_VIDEO` 语义探测 ffmpeg/ffprobe（等价于 [`detect`]）。
    pub fn detect(
        env_mode: &str,
        max_seconds: f64,
        timeout: Duration,
    ) -> Result<Option<Self>, GscDecisionError> {
        detect(env_mode, max_seconds, timeout)
    }

    /// `ffmpeg` 路径。
    pub fn ffmpeg(&self) -> &Path {
        &self.ffmpeg
    }

    /// `ffprobe` 路径。
    pub fn ffprobe(&self) -> &Path {
        &self.ffprobe
    }

    /// 允许的最长时长（秒）。
    pub fn max_seconds(&self) -> f64 {
        self.max_seconds
    }

    /// 子进程超时。
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// 用 `ffprobe` 读取视频的宽度、高度与时长（REQ-MEDIA-VIDEO-2）。
    ///
    /// 参数逐字对齐参考实现：
    /// `ffprobe -v error -select_streams v:0 -show_entries stream=width,height,codec_name:format=duration -of json <path>`。
    /// 文件不存在/非普通文件/空文件/超过默认字节上限/超时/非 0 退出/非法 JSON/
    /// 无视频流/分辨率超限/时长超过 `max_seconds` 均为 `MediaInvalid`。
    pub fn probe(&self, path: &Path) -> Result<VideoInfo, GscDecisionError> {
        let metadata = fs::metadata(path).map_err(|_| media_invalid("video cannot be probed"))?;
        if !metadata.is_file() {
            return Err(media_invalid("video cannot be probed"));
        }
        if metadata.len() == 0 {
            return Err(media_invalid("video is empty"));
        }
        if metadata.len() > DEFAULT_MEDIA_MAX_BYTES {
            return Err(media_invalid("video is too large"));
        }
        let mut command = Command::new(&self.ffprobe);
        command
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,codec_name:format=duration",
                "-of",
                "json",
            ])
            .arg(path);
        let output = run_with_timeout(&mut command, self.timeout, "video cannot be probed")?;
        if !output.status.success() {
            return Err(media_invalid("video cannot be probed"));
        }
        parse_probe_json(&output.stdout, self.max_seconds)
    }

    /// 用 `ffmpeg` 抽取至多 `max_frames` 帧 PNG（REQ-MEDIA-VIDEO-2）。
    ///
    /// - `max_frames` 须在 `1..=64`；
    /// - 采样帧率 `min(max_frames / duration, 30.0)`，参数逐字对齐参考实现：
    ///   `ffmpeg -v error -nostdin -i <path> -vf fps=<rate> -frames:v <max_frames>
    ///   -f image2pipe -vcodec png pipe:1`；
    /// - 按 PNG 签名切帧；逐帧检查大小与像素数（经图像解码校验）；
    /// - 无帧或解码失败均为 `MediaInvalid`，消息不含 stderr/路径。
    pub fn frames(
        &self,
        path: &Path,
        max_frames: usize,
        max_pixels: u64,
    ) -> Result<Vec<Vec<u8>>, GscDecisionError> {
        validate_max_frames(max_frames)?;
        if max_pixels == 0 {
            return Err(media_invalid("max_pixels must be > 0"));
        }
        let info = self.probe(path)?;
        let rate = ((max_frames as f64) / info.duration).min(MAX_SAMPLE_FPS);
        let total_timeout = self.timeout + Duration::from_secs_f64(info.duration);
        let mut command = Command::new(&self.ffmpeg);
        command
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(path)
            .arg("-vf")
            .arg(format!("fps={rate:.6}"))
            .arg("-frames:v")
            .arg(max_frames.to_string())
            .args(["-f", "image2pipe", "-vcodec", "png", "pipe:1"]);
        let output = run_with_timeout(&mut command, total_timeout, "video cannot be decoded")?;
        if !output.status.success() {
            return Err(media_invalid("video cannot be decoded"));
        }
        let frames = split_png(&output.stdout, max_frames);
        if frames.is_empty() {
            return Err(media_invalid("video has no frames"));
        }
        for frame in &frames {
            if frame.len() as u64 > DEFAULT_MEDIA_MAX_BYTES {
                return Err(media_invalid("video frame is too large"));
            }
            decode_image_rgb8(frame, max_pixels).map_err(|err| {
                if err.message.contains("not enabled") {
                    err
                } else if err.message.contains("too large") {
                    media_invalid("video frame is too large")
                } else {
                    media_invalid("video frame cannot be decoded")
                }
            })?;
        }
        Ok(frames)
    }
}

/// 按 `DECISION_VIDEO` 模式探测视频工具（REQ-MEDIA-VIDEO-2）。
///
/// - `"off"`：禁用视频，返回 `Ok(None)`；
/// - `"on"`：必须存在 ffmpeg/ffprobe 且版本 ≥ 4.4，否则返回 `MediaInvalid`；
/// - `"auto"`：存在且版本满足返回 `Some`，否则打印告警并返回 `Ok(None)`；
/// - 其他值：`MediaInvalid`（`DECISION_VIDEO must be one of ...`）。
///
/// 模式大小写不敏感并去除首尾空白。
pub fn detect(
    env_mode: &str,
    max_seconds: f64,
    timeout: Duration,
) -> Result<Option<VideoTool>, GscDecisionError> {
    if !max_seconds.is_finite() || max_seconds <= 0.0 {
        return Err(media_invalid("max_seconds must be > 0"));
    }
    if timeout.is_zero() {
        return Err(media_invalid("timeout must be > 0"));
    }
    let mode = env_mode.trim().to_ascii_lowercase();
    match mode.as_str() {
        "off" => Ok(None),
        "on" => locate_tool(max_seconds, timeout).map(Some),
        "auto" => match locate_tool(max_seconds, timeout) {
            Ok(tool) => Ok(Some(tool)),
            Err(err) => {
                eprintln!(
                    "warning: video disabled: {}; install ffmpeg or set DECISION_VIDEO=off explicitly",
                    err.message
                );
                Ok(None)
            }
        },
        other => Err(media_invalid(format!(
            "DECISION_VIDEO must be one of {VIDEO_MODES:?}, got {other:?}"
        ))),
    }
}

/// 定位并校验 ffmpeg/ffprobe：可执行文件存在且 `ffmpeg -version` 首行版本 ≥ 4.4。
fn locate_tool(max_seconds: f64, timeout: Duration) -> Result<VideoTool, GscDecisionError> {
    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| media_invalid(FFMPEG_MISSING_MESSAGE))?;
    let ffprobe = find_binary("ffprobe").ok_or_else(|| media_invalid(FFMPEG_MISSING_MESSAGE))?;
    let line = ffmpeg_version_line(&ffmpeg, timeout)?;
    let parsed = parse_version(&line).ok_or_else(|| {
        media_invalid(format!(
            "ffmpeg {}.{}+ is required for video",
            FFMPEG_MIN_VERSION.0, FFMPEG_MIN_VERSION.1
        ))
    })?;
    if parsed < FFMPEG_MIN_VERSION {
        return Err(media_invalid(format!(
            "ffmpeg {}.{}+ is required for video",
            FFMPEG_MIN_VERSION.0, FFMPEG_MIN_VERSION.1
        )));
    }
    VideoTool::new(ffmpeg, ffprobe, max_seconds, timeout)
}

/// 在 `PATH`（或直接路径）中查找可执行文件，语义对齐 `shutil.which`。
fn find_binary(name: &str) -> Option<PathBuf> {
    let candidate = Path::new(name);
    if candidate.components().count() > 1 || candidate.is_absolute() {
        return is_executable_file(candidate).then(|| candidate.to_path_buf());
    }
    let paths = env::var_os("PATH")?;
    for dir in env::split_paths(&paths) {
        let full = dir.join(name);
        if is_executable_file(&full) {
            return Some(full);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// 运行 `ffmpeg -version` 并返回首行（去空白）；任何失败 → "ffmpeg is not available"。
fn ffmpeg_version_line(ffmpeg: &Path, timeout: Duration) -> Result<String, GscDecisionError> {
    let mut command = Command::new(ffmpeg);
    command.arg("-version");
    let output = run_with_timeout(&mut command, timeout, "ffmpeg is not available")?;
    if !output.status.success() {
        return Err(media_invalid("ffmpeg is not available"));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let first = text.lines().next().unwrap_or("").trim();
    if first.is_empty() {
        return Err(media_invalid("ffmpeg is not available"));
    }
    Ok(first.to_string())
}

/// 从 `ffmpeg -version` 首行解析 `(major, minor)`（对齐参考实现版本正则的语义：
/// 仅在 `ffmpeg version ` 之后紧跟数字时成功）。
fn parse_version(line: &str) -> Option<(u32, u32)> {
    const PREFIX: &str = "ffmpeg version ";
    let start = line.find(PREFIX)? + PREFIX.len();
    let rest = &line[start..];
    let dot = rest.find('.')?;
    let major: u32 = rest[..dot].parse().ok()?;
    let after = &rest[dot + 1..];
    let end = after
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(after.len());
    let minor: u32 = after[..end].parse().ok()?;
    Some((major, minor))
}

/// 解析 `ffprobe ... -of json` 输出为 [`VideoInfo`]；JSON 非法/字段类型错误 → `MediaInvalid`。
fn parse_probe_json(stdout: &[u8], max_seconds: f64) -> Result<VideoInfo, GscDecisionError> {
    if stdout.is_empty() {
        return Err(media_invalid("video metadata is invalid"));
    }
    let payload: Value =
        serde_json::from_slice(stdout).map_err(|_| media_invalid("video metadata is invalid"))?;
    let object = payload
        .as_object()
        .ok_or_else(|| media_invalid("video metadata is invalid"))?;
    let stream = match object.get("streams") {
        None | Some(Value::Null) => None,
        Some(Value::Array(streams)) => match streams.first() {
            None | Some(Value::Null) => None,
            Some(Value::Object(map)) => Some(map),
            Some(_) => return Err(media_invalid("video metadata is invalid")),
        },
        Some(_) => return Err(media_invalid("video metadata is invalid")),
    };
    let width = parse_dimension(stream.and_then(|map| map.get("width")))?;
    let height = parse_dimension(stream.and_then(|map| map.get("height")))?;
    let format = match object.get("format") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => return Err(media_invalid("video metadata is invalid")),
    };
    let duration = match format.and_then(|map| map.get("duration")) {
        None | Some(Value::Null) => return Err(media_invalid("video metadata is invalid")),
        Some(Value::Number(number)) => number
            .as_f64()
            .ok_or_else(|| media_invalid("video metadata is invalid"))?,
        Some(Value::String(text)) => text
            .trim()
            .parse::<f64>()
            .map_err(|_| media_invalid("video metadata is invalid"))?,
        Some(_) => return Err(media_invalid("video metadata is invalid")),
    };
    if !duration.is_finite() {
        return Err(media_invalid("video metadata is invalid"));
    }
    if width <= 0 || height <= 0 || duration <= 0.0 {
        return Err(media_invalid("video has no readable video stream"));
    }
    let width = u32::try_from(width).map_err(|_| media_invalid("video metadata is invalid"))?;
    let height = u32::try_from(height).map_err(|_| media_invalid("video metadata is invalid"))?;
    if u64::from(width) * u64::from(height) > DEFAULT_MEDIA_MAX_PIXELS {
        return Err(media_invalid("video resolution is too large"));
    }
    if duration > max_seconds {
        return Err(media_invalid("video is too long"));
    }
    Ok(VideoInfo {
        width,
        height,
        duration,
    })
}

/// 解析 ffprobe 的 `width`/`height`：缺失/null → 0；非数值类型 → `MediaInvalid`。
fn parse_dimension(value: Option<&Value>) -> Result<i64, GscDecisionError> {
    match value {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(number)) => {
            if let Some(raw) = number.as_i64() {
                Ok(raw)
            } else if let Some(raw) = number.as_f64() {
                if raw.is_finite() && raw.fract() == 0.0 {
                    Ok(raw as i64)
                } else {
                    Err(media_invalid("video metadata is invalid"))
                }
            } else {
                Err(media_invalid("video metadata is invalid"))
            }
        }
        Some(Value::String(text)) => text
            .trim()
            .parse::<i64>()
            .map_err(|_| media_invalid("video metadata is invalid")),
        Some(_) => Err(media_invalid("video metadata is invalid")),
    }
}

/// 按 PNG 签名把 `image2pipe` 输出切分为单帧，最多取 `max_frames` 帧。
fn split_png(stream: &[u8], max_frames: usize) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut index = 0;
    while index + PNG_SIGNATURE.len() <= stream.len() {
        if stream[index..].starts_with(PNG_SIGNATURE) {
            starts.push(index);
            index += PNG_SIGNATURE.len();
        } else {
            index += 1;
        }
    }
    starts
        .iter()
        .take(max_frames)
        .enumerate()
        .map(|(position, start)| {
            let end = starts.get(position + 1).copied().unwrap_or(stream.len());
            stream[*start..end].to_vec()
        })
        .collect()
}

struct CommandOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
}

/// 带超时执行子进程：管道并发读取 stdout/stderr，`try_wait` 5ms 轮询，超时 kill。
///
/// 失败（spawn 失败/超时/被杀）统一返回不含输出内容的 `failure_message`。
fn run_with_timeout(
    command: &mut Command,
    timeout: Duration,
    failure_message: &str,
) -> Result<CommandOutput, GscDecisionError> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|_| media_invalid(failure_message))?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buffer);
        }
        buffer
    });
    let stderr_reader = thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buffer);
        }
        buffer
    });
    let deadline = Instant::now() + timeout;
    let mut completed: Option<ExitStatus> = None;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                completed = Some(status);
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
        }
    }
    let stdout = stdout_reader.join().unwrap_or_default();
    let _ = stderr_reader.join();
    match completed {
        Some(status) => Ok(CommandOutput { status, stdout }),
        None => Err(media_invalid(failure_message)),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::error::ErrorCode;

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
                "gsc-video-{tag}-{}-{nanos}-{counter}",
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

    fn default_timeout() -> Duration {
        Duration::from_secs_f64(DEFAULT_TIMEOUT_SECONDS)
    }

    #[test]
    fn detect_off_and_invalid_modes() {
        assert_eq!(
            detect("off", DEFAULT_MAX_SECONDS, default_timeout()).expect("off"),
            None
        );
        assert_eq!(
            detect("  OFF ", DEFAULT_MAX_SECONDS, default_timeout()).expect("off trimmed"),
            None
        );
        let err = detect("maybe", DEFAULT_MAX_SECONDS, default_timeout()).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("DECISION_VIDEO must be one of"));
        assert!(err.message.contains("maybe"));
        let err = detect("auto", 0.0, default_timeout()).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("max_seconds"));
        let err = detect("on", DEFAULT_MAX_SECONDS, Duration::ZERO).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("timeout"));
    }

    #[test]
    fn detect_auto_returns_option() {
        // auto 在 ffmpeg 缺失时告警并返回 None；存在且版本满足时返回 Some。
        let detected = detect("auto", DEFAULT_MAX_SECONDS, default_timeout())
            .expect("auto never fails on availability");
        if let Some(tool) = detected {
            assert!(!tool.ffmpeg().as_os_str().is_empty());
            assert!(!tool.ffprobe().as_os_str().is_empty());
            assert_eq!(tool.max_seconds(), DEFAULT_MAX_SECONDS);
            assert_eq!(tool.timeout(), default_timeout());
            // 等价的构造入口应给出一致结果。
            let cloned = VideoTool::detect("auto", DEFAULT_MAX_SECONDS, default_timeout())
                .expect("method detect");
            assert!(cloned.is_some());
        }
    }

    #[test]
    fn version_parsing_and_minimum() {
        assert_eq!(
            parse_version("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021"),
            Some((4, 4))
        );
        assert_eq!(parse_version("ffmpeg version 6.1.1-3ubuntu5"), Some((6, 1)));
        assert_eq!(parse_version("ffmpeg version 4.4"), Some((4, 4)));
        assert_eq!(parse_version("ffmpeg version n6.1.1"), None);
        assert_eq!(parse_version("not ffmpeg output"), None);
        assert_eq!(
            parse_version("ffmpeg version 4.3.9").map(|v| v < FFMPEG_MIN_VERSION),
            Some(true)
        );
        assert_eq!(
            parse_version("ffmpeg version 4.4.0").map(|v| v < FFMPEG_MIN_VERSION),
            Some(false)
        );
    }

    #[test]
    fn probe_json_parsing_variants() {
        let json = br#"{"streams":[{"width":640,"height":480,"codec_name":"h264"}],"format":{"duration":"5.000000"}}"#;
        let info = parse_probe_json(json, 120.0).expect("duration as string");
        assert_eq!(
            info,
            VideoInfo {
                width: 640,
                height: 480,
                duration: 5.0
            }
        );
        let numeric = br#"{"streams":[{"width":320,"height":240}],"format":{"duration":2.5}}"#;
        assert_eq!(
            parse_probe_json(numeric, 120.0).expect("duration as number"),
            VideoInfo {
                width: 320,
                height: 240,
                duration: 2.5
            }
        );
        let err = parse_probe_json(b"{not json", 120.0).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("metadata is invalid"));
        let err = parse_probe_json(b"", 120.0).unwrap_err();
        assert!(err.message.contains("metadata is invalid"));
        let err =
            parse_probe_json(br#"{"streams":[],"format":{"duration":"1.0"}}"#, 120.0).unwrap_err();
        assert!(err.message.contains("no readable video stream"));
        let err = parse_probe_json(
            br#"{"streams":[{"width":100,"height":0}],"format":{"duration":"1.0"}}"#,
            120.0,
        )
        .unwrap_err();
        assert!(err.message.contains("no readable video stream"));
        let err =
            parse_probe_json(br#"{"streams":[{"width":100,"height":100}]}"#, 120.0).unwrap_err();
        assert!(err.message.contains("metadata is invalid"));
        let err = parse_probe_json(
            br#"{"streams":[{"width":"wide","height":100}],"format":{"duration":"1.0"}}"#,
            120.0,
        )
        .unwrap_err();
        assert!(err.message.contains("metadata is invalid"));
        let err = parse_probe_json(
            br#"{"streams":[{"width":100,"height":100}],"format":{"duration":"200.0"}}"#,
            120.0,
        )
        .unwrap_err();
        assert!(err.message.contains("video is too long"));
        let too_large =
            r#"{"streams":[{"width":40000,"height":40000}],"format":{"duration":"1.0"}}"#
                .to_string();
        let err = parse_probe_json(too_large.as_bytes(), 120.0).unwrap_err();
        assert!(err.message.contains("resolution is too large"));
    }

    #[test]
    fn split_png_by_signature() {
        let mut stream = Vec::new();
        stream.extend_from_slice(PNG_SIGNATURE);
        stream.extend_from_slice(b"first-frame");
        stream.extend_from_slice(PNG_SIGNATURE);
        stream.extend_from_slice(b"second-frame");
        let frames = split_png(&stream, 8);
        assert_eq!(frames.len(), 2);
        let mut expected_first = PNG_SIGNATURE.to_vec();
        expected_first.extend_from_slice(b"first-frame");
        let mut expected_second = PNG_SIGNATURE.to_vec();
        expected_second.extend_from_slice(b"second-frame");
        assert_eq!(frames[0], expected_first);
        assert_eq!(frames[1], expected_second);
        let limited = split_png(&stream, 1);
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0], expected_first);
        assert!(split_png(b"no png here", 8).is_empty());
        assert!(split_png(&[], 8).is_empty());
        // 单个签名后跟不完整帧：仍返回该帧（由解码阶段校验失败）。
        assert_eq!(split_png(PNG_SIGNATURE, 8), vec![PNG_SIGNATURE.to_vec()]);
    }

    #[test]
    fn probe_file_errors_without_ffmpeg() {
        let tool = VideoTool::new("ffmpeg", "ffprobe", 120.0, default_timeout()).expect("tool");
        let dir = TempDir::new("probe-errors");
        let missing = dir.path().join("missing.mp4");
        let err = tool.probe(&missing).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("video cannot be probed"));
        let empty = dir.path().join("empty.mp4");
        fs::write(&empty, b"").expect("write empty");
        let err = tool.probe(&empty).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("video is empty"));
        let err = tool.probe(dir.path()).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("video cannot be probed"));
        assert_eq!(
            VideoTool::new("ffmpeg", "ffprobe", 0.0, default_timeout())
                .unwrap_err()
                .code,
            ErrorCode::MediaInvalid
        );
        assert_eq!(
            VideoTool::new("ffmpeg", "ffprobe", f64::NAN, default_timeout())
                .unwrap_err()
                .code,
            ErrorCode::MediaInvalid
        );
        assert_eq!(
            VideoTool::new("ffmpeg", "ffprobe", 120.0, Duration::ZERO)
                .unwrap_err()
                .code,
            ErrorCode::MediaInvalid
        );
    }

    #[test]
    fn frames_validates_limits_before_probe() {
        let tool = VideoTool::new("ffmpeg", "ffprobe", 120.0, default_timeout()).expect("tool");
        let dir = TempDir::new("frames-limits");
        let clip = dir.path().join("clip.mp4");
        fs::write(&clip, b"fake video bytes").expect("write clip");
        let err = tool.frames(&clip, 0, DEFAULT_MEDIA_MAX_PIXELS).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("max_frames"));
        let err = tool
            .frames(&clip, 65, DEFAULT_MEDIA_MAX_PIXELS)
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("max_frames"));
        let err = tool.frames(&clip, 8, 0).unwrap_err();
        assert_eq!(err.code, ErrorCode::MediaInvalid);
        assert!(err.message.contains("max_pixels"));
    }
}
