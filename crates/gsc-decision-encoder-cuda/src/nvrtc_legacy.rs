//! Pascal / Volta（compute capability < 7.5）的 NVRTC 编译。
//!
//! CUDA 13 的 NVRTC 已删除 Maxwell / Pascal / Volta，`--gpu-architecture=sm_61`
//! 直接 invalid。把 SM75 的 PTX 拿去在 GTX 10xx 上 `cuModuleLoad` 会得到
//! `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`。CUDA 12.x 的 `libnvrtc.so.12` 仍能
//! 产出原生 `sm_6x` / `sm_70` PTX，且当前驱动可以 JIT 并执行。
//!
//! Turing（7.5）及之后继续走 cudarc 加载的默认 NVRTC（CUDA 13），以覆盖
//! Blackwell 等 CUDA 12 早期库不认识的架构。

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use libloading::Library;

type NvrtcProgram = *mut std::ffi::c_void;
type NvrtcResult = c_int;

const NVRTC_SUCCESS: NvrtcResult = 0;

/// 显式指定 CUDA 12 NVRTC 动态库路径（缺省按 soname `libnvrtc.so.12` 搜索）。
pub const NVRTC12_ENV: &str = "DECISION_NVRTC12";

fn backend_error(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

/// `true` 当设备低于 Turing。CUDA 13 NVRTC 从 sm_75 起才接受 `--gpu-architecture`，
/// sm_50–sm_72 只能交给 CUDA 12.x NVRTC，并且必须用设备自己的 `sm_{major}{minor}`。
pub fn needs_cuda12_nvrtc(major: i32, minor: i32) -> bool {
    (major, minor) < (7, 5)
}

fn nvrtc12_candidates() -> &'static [&'static str] {
    if cfg!(windows) {
        &[
            "nvrtc64_12.dll",
            "nvrtc64_128_0.dll",
            "nvrtc64_124_0.dll",
            "nvrtc64_120_0.dll",
        ]
    } else if cfg!(target_os = "macos") {
        &["libnvrtc.12.dylib"]
    } else {
        &["libnvrtc.so.12"]
    }
}

fn open_nvrtc12() -> Result<Library, GscDecisionError> {
    if let Ok(raw) = std::env::var(NVRTC12_ENV) {
        let path = raw.trim();
        if !path.is_empty() {
            return unsafe { Library::new(path) }.map_err(|err| {
                backend_error(format!(
                    "{NVRTC12_ENV}={path} could not be loaded ({err}); GPUs below sm_75 need CUDA 12.x NVRTC"
                ))
            });
        }
    }
    open_first(nvrtc12_candidates()).map_err(|errors| {
        backend_error(format!(
            "CUDA 12.x NVRTC ({}) is required for compute capability below sm_75 (Maxwell, Pascal, and Volta). \
             CUDA 13 NVRTC cannot target these architectures. Install the CUDA 12.x runtime or set {NVRTC12_ENV}. \
             Tried: {errors}",
            nvrtc12_candidates().join(", ")
        ))
    })
}

fn nvrtc13_candidates() -> &'static [&'static str] {
    if cfg!(windows) {
        &["nvrtc64_13.dll", "nvrtc64_130_0.dll"]
    } else if cfg!(target_os = "macos") {
        &["libnvrtc.13.dylib"]
    } else {
        &["libnvrtc.so.13"]
    }
}

fn open_first(candidates: &[&str]) -> Result<Library, String> {
    let mut errors = Vec::new();
    for name in candidates {
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(err) => errors.push(format!("{name}: {err}")),
        }
    }
    Err(errors.join("; "))
}

/// 用 CUDA 13 NVRTC（`libnvrtc.so.13`）编译。默认 NVRTC 比 GPU 旧、不认识
/// `sm_103` / 更新架构时走这条，目标架构不变。
pub fn compile_with_cuda13_nvrtc(source: &str, arch: &str) -> Result<String, GscDecisionError> {
    let lib = open_first(nvrtc13_candidates()).map_err(|errors| {
        backend_error(format!(
            "CUDA 13.x NVRTC ({}) is required because the default NVRTC rejected {arch}. Tried: {errors}",
            nvrtc13_candidates().join(", ")
        ))
    })?;
    compile_loaded(&lib, source, arch, "CUDA 13 NVRTC")
}

/// 用 CUDA 12 NVRTC 把内核源码编译成目标架构的 PTX 文本。
pub fn compile_with_cuda12_nvrtc(source: &str, arch: &str) -> Result<String, GscDecisionError> {
    let lib = open_nvrtc12()?;
    compile_loaded(&lib, source, arch, "CUDA 12 NVRTC")
}

fn compile_loaded(
    lib: &Library,
    source: &str,
    arch: &str,
    toolchain: &str,
) -> Result<String, GscDecisionError> {
    let src = CString::new(source).map_err(|_| {
        backend_error("CUDA kernel source contains an interior NUL and cannot be compiled")
    })?;
    let name = CString::new("gsc_decision_kernels.cu").map_err(|_| {
        backend_error("NVRTC program name is invalid")
    })?;
    let opt = CString::new(format!("--gpu-architecture={arch}")).map_err(|_| {
        backend_error(format!("NVRTC architecture option is invalid: {arch}"))
    })?;

    unsafe {
        let create: libloading::Symbol<
            unsafe extern "C" fn(
                *mut NvrtcProgram,
                *const c_char,
                *const c_char,
                c_int,
                *const *const c_char,
                *const *const c_char,
            ) -> NvrtcResult,
        > = lib.get(b"nvrtcCreateProgram\0").map_err(|err| {
            backend_error(format!("{toolchain} is missing nvrtcCreateProgram: {err}"))
        })?;
        let compile: libloading::Symbol<
            unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
        > = lib.get(b"nvrtcCompileProgram\0").map_err(|err| {
            backend_error(format!("{toolchain} is missing nvrtcCompileProgram: {err}"))
        })?;
        let get_log_size: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult> =
            lib.get(b"nvrtcGetProgramLogSize\0").map_err(|err| {
                backend_error(format!("{toolchain} is missing nvrtcGetProgramLogSize: {err}"))
            })?;
        let get_log: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult> =
            lib.get(b"nvrtcGetProgramLog\0").map_err(|err| {
                backend_error(format!("{toolchain} is missing nvrtcGetProgramLog: {err}"))
            })?;
        let get_ptx_size: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult> =
            lib.get(b"nvrtcGetPTXSize\0").map_err(|err| {
                backend_error(format!("{toolchain} is missing nvrtcGetPTXSize: {err}"))
            })?;
        let get_ptx: libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult> =
            lib.get(b"nvrtcGetPTX\0").map_err(|err| {
                backend_error(format!("{toolchain} is missing nvrtcGetPTX: {err}"))
            })?;
        let destroy: libloading::Symbol<unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult> =
            lib.get(b"nvrtcDestroyProgram\0").map_err(|err| {
                backend_error(format!("{toolchain} is missing nvrtcDestroyProgram: {err}"))
            })?;

        let mut prog: NvrtcProgram = std::ptr::null_mut();
        let created = create(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        if created != NVRTC_SUCCESS {
            return Err(backend_error(format!(
                "nvrtcCreateProgram failed with status {created} ({toolchain}, arch {arch})"
            )));
        }

        let opts = [opt.as_ptr()];
        let compiled = compile(prog, 1, opts.as_ptr());
        if compiled != NVRTC_SUCCESS {
            let log = program_log(prog, &get_log_size, &get_log);
            let _ = destroy(&mut prog);
            return Err(backend_error(format!(
                "{toolchain} kernel compilation failed for {arch}: {log}"
            )));
        }

        let mut size = 0usize;
        let sized = get_ptx_size(prog, &mut size);
        if sized != NVRTC_SUCCESS || size == 0 {
            let _ = destroy(&mut prog);
            return Err(backend_error(format!(
                "nvrtcGetPTXSize failed for {arch} (status {sized}, size {size})"
            )));
        }
        let mut bytes = vec![0u8; size];
        let copied = get_ptx(prog, bytes.as_mut_ptr().cast());
        let _ = destroy(&mut prog);
        if copied != NVRTC_SUCCESS {
            return Err(backend_error(format!(
                "nvrtcGetPTX failed for {arch} with status {copied}"
            )));
        }
        let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
        String::from_utf8(bytes[..end].to_vec()).map_err(|_| {
            backend_error(format!("{toolchain} PTX for {arch} is not valid UTF-8"))
        })
    }
}

unsafe fn program_log(
    prog: NvrtcProgram,
    get_log_size: &libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult>,
    get_log: &libloading::Symbol<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult>,
) -> String {
    let mut size = 0usize;
    if get_log_size(prog, &mut size) != NVRTC_SUCCESS || size == 0 {
        return "NVRTC returned no compiler log".to_string();
    }
    let mut buf = vec![0u8; size];
    if get_log(prog, buf.as_mut_ptr().cast()) != NVRTC_SUCCESS {
        return "NVRTC compiler log could not be read".to_string();
    }
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    CStr::from_bytes_with_nul(&buf[..=end.min(buf.len().saturating_sub(1))])
        .map(|text| text.to_string_lossy().into_owned())
        .unwrap_or_else(|_| String::from_utf8_lossy(&buf[..end]).into_owned())
}

#[cfg(test)]
mod tests {
    use super::needs_cuda12_nvrtc;

    #[test]
    fn pascal_and_volta_use_cuda12_nvrtc_turing_and_later_use_default() {
        assert!(needs_cuda12_nvrtc(5, 0));
        assert!(needs_cuda12_nvrtc(5, 2));
        assert!(needs_cuda12_nvrtc(5, 3));
        assert!(needs_cuda12_nvrtc(6, 0));
        assert!(needs_cuda12_nvrtc(6, 1));
        assert!(needs_cuda12_nvrtc(7, 0));
        assert!(needs_cuda12_nvrtc(7, 2));
        assert!(!needs_cuda12_nvrtc(7, 5));
        assert!(!needs_cuda12_nvrtc(8, 0));
        assert!(!needs_cuda12_nvrtc(8, 6));
        assert!(!needs_cuda12_nvrtc(8, 9));
        assert!(!needs_cuda12_nvrtc(9, 0));
        assert!(!needs_cuda12_nvrtc(10, 0));
        assert!(!needs_cuda12_nvrtc(12, 0));
    }
}
