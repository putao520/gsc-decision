//! Intel Level Zero 动态加载运行时（`libloading` → `libze_loader`）。
//!
//! 结构体布局、`ze_structure_type_t` 常量与函数签名逐项核对自 oneAPI 官方
//! `/usr/include/level_zero/ze_api.h`（不依赖 oxicuda-levelzero `device.rs` 的
//! 私有 stype 常量，也不链接静态库；构建机无 SDK 亦可编译）。所有驱动调用失败
//! 均 fail-closed 返回 [`ErrorCode::BackendUnavailable`]，不 panic、不回退 CPU。

use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;

use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use libloading::Library;

/// `ze_result_t` 成功码（`ZE_RESULT_SUCCESS`）。
pub(crate) const ZE_RESULT_SUCCESS: u32 = 0;
/// `ZE_DEVICE_TYPE_GPU`。
const ZE_DEVICE_TYPE_GPU: u32 = 1;
/// Intel PCI vendor id（`0x8086`）。
pub(crate) const INTEL_PCI_VENDOR_ID: u32 = 0x8086;

const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
const ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES: u32 = 0x5;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xf;
const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
/// `ze_module_desc_t` 官方 stype（注意 oxicuda 0.5.5 `device.rs` 误写为 0x1d）。
const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1b;
/// `ze_kernel_desc_t` 官方 stype（注意 oxicuda 0.5.5 `device.rs` 误写为 0x1f）。
const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1d;

const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 0;
const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1 << 0;
const ZE_COMMAND_QUEUE_MODE_DEFAULT: u32 = 0;
const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0;
const ZE_TIMEOUT_INFINITE: u64 = u64::MAX;
/// 与 oxicuda-levelzero SPIR-V 生成器 `WORKGROUP_SIZE` 一致的 local size。
pub(crate) const KERNEL_LOCAL_SIZE_X: u32 = 256;

fn unavailable(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::BackendUnavailable, message)
}

fn ze_failure(what: &str, rc: u32) -> GscDecisionError {
    unavailable(format!("Level Zero {what} failed: ze_result_t=0x{rc:08x}"))
}

fn check_rc(rc: u32, what: &str) -> Result<(), GscDecisionError> {
    if rc == ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        Err(ze_failure(what, rc))
    }
}

fn as_handle(ptr: *mut c_void) -> usize {
    ptr as usize
}

fn as_ptr(handle: usize) -> *mut c_void {
    handle as *mut c_void
}

// ─── Official ze_api.h ABI structs ───────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeContextDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeCommandQueueDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    index: u32,
    flags: u32,
    mode: u32,
    priority: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeCommandListDesc {
    stype: u32,
    p_next: *const c_void,
    command_queue_group_ordinal: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeDeviceMemAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    ordinal: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeHostMemAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeDeviceProperties {
    stype: u32,
    p_next: *mut c_void,
    device_type: u32,
    vendor_id: u32,
    device_id: u32,
    flags: u32,
    sub_device_id: u32,
    core_clock_rate: u32,
    max_mem_alloc_size: u64,
    max_hardware_contexts: u32,
    max_command_queue_priority: u32,
    num_threads_per_eu: u32,
    physical_eu_simd_width: u32,
    num_eus_per_sub_slice: u32,
    num_sub_slices_per_slice: u32,
    num_slices: u32,
    timer_resolution: u64,
    timestamp_valid_bits: u32,
    kernel_timestamp_valid_bits: u32,
    uuid: [u8; 16],
    name: [u8; 256],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeDeviceModuleProperties {
    stype: u32,
    p_next: *mut c_void,
    spirv_version_supported: u32,
    flags: u32,
    fp16_flags: u32,
    fp32_flags: u32,
    fp64_flags: u32,
    max_arguments_size: u32,
    printf_buffer_size: u32,
    native_kernel_supported: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeCommandQueueGroupProperties {
    stype: u32,
    p_next: *mut c_void,
    flags: u32,
    max_memory_fill_pattern_size: usize,
    num_queues: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeModuleDesc {
    stype: u32,
    p_next: *const c_void,
    format: u32,
    input_size: usize,
    p_input_module: *const u8,
    p_build_flags: *const c_char,
    p_constants: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeKernelDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    p_kernel_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZeGroupCount {
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
}

// ─── Dynamic Level Zero function table ───────────────────────────────────────

type ZeInitFn = unsafe extern "C" fn(flags: u32) -> u32;
type ZeDriverGetFn = unsafe extern "C" fn(count: *mut u32, drivers: *mut *mut c_void) -> u32;
type ZeDeviceGetFn =
    unsafe extern "C" fn(driver: *mut c_void, count: *mut u32, devices: *mut *mut c_void) -> u32;
type ZeDeviceGetPropertiesFn =
    unsafe extern "C" fn(device: *mut c_void, props: *mut ZeDeviceProperties) -> u32;
type ZeDeviceGetModulePropertiesFn =
    unsafe extern "C" fn(device: *mut c_void, props: *mut ZeDeviceModuleProperties) -> u32;
type ZeDeviceGetCommandQueueGroupPropertiesFn = unsafe extern "C" fn(
    device: *mut c_void,
    count: *mut u32,
    props: *mut ZeCommandQueueGroupProperties,
) -> u32;
type ZeContextCreateFn = unsafe extern "C" fn(
    driver: *mut c_void,
    desc: *const ZeContextDesc,
    context: *mut *mut c_void,
) -> u32;
type ZeContextDestroyFn = unsafe extern "C" fn(context: *mut c_void) -> u32;
type ZeCommandQueueCreateFn = unsafe extern "C" fn(
    context: *mut c_void,
    device: *mut c_void,
    desc: *const ZeCommandQueueDesc,
    queue: *mut *mut c_void,
) -> u32;
type ZeCommandQueueDestroyFn = unsafe extern "C" fn(queue: *mut c_void) -> u32;
type ZeCommandQueueSynchronizeFn = unsafe extern "C" fn(queue: *mut c_void, timeout: u64) -> u32;
type ZeCommandQueueExecuteCommandListsFn = unsafe extern "C" fn(
    queue: *mut c_void,
    count: u32,
    lists: *const *mut c_void,
    fence: *mut c_void,
) -> u32;
type ZeCommandListCreateFn = unsafe extern "C" fn(
    context: *mut c_void,
    device: *mut c_void,
    desc: *const ZeCommandListDesc,
    list: *mut *mut c_void,
) -> u32;
type ZeCommandListDestroyFn = unsafe extern "C" fn(list: *mut c_void) -> u32;
type ZeCommandListCloseFn = unsafe extern "C" fn(list: *mut c_void) -> u32;
type ZeCommandListAppendBarrierFn = unsafe extern "C" fn(
    list: *mut c_void,
    signal_event: *mut c_void,
    num_wait_events: u32,
    wait_events: *const *mut c_void,
) -> u32;
type ZeCommandListAppendMemoryCopyFn = unsafe extern "C" fn(
    list: *mut c_void,
    dst: *mut c_void,
    src: *const c_void,
    size: usize,
    signal_event: *mut c_void,
    num_wait_events: u32,
    wait_events: *const *mut c_void,
) -> u32;
type ZeMemAllocDeviceFn = unsafe extern "C" fn(
    context: *mut c_void,
    desc: *const ZeDeviceMemAllocDesc,
    size: usize,
    alignment: usize,
    device: *mut c_void,
    ptr: *mut *mut c_void,
) -> u32;
type ZeMemAllocHostFn = unsafe extern "C" fn(
    context: *mut c_void,
    desc: *const ZeHostMemAllocDesc,
    size: usize,
    alignment: usize,
    ptr: *mut *mut c_void,
) -> u32;
type ZeMemFreeFn = unsafe extern "C" fn(context: *mut c_void, ptr: *mut c_void) -> u32;
type ZeModuleCreateFn = unsafe extern "C" fn(
    context: *mut c_void,
    device: *mut c_void,
    desc: *const ZeModuleDesc,
    module: *mut *mut c_void,
    build_log: *mut *mut c_void,
) -> u32;
type ZeModuleDestroyFn = unsafe extern "C" fn(module: *mut c_void) -> u32;
type ZeModuleBuildLogDestroyFn = unsafe extern "C" fn(build_log: *mut c_void) -> u32;
type ZeModuleBuildLogGetStringFn =
    unsafe extern "C" fn(build_log: *mut c_void, size: *mut usize, log: *mut c_char) -> u32;
type ZeKernelCreateFn = unsafe extern "C" fn(
    module: *mut c_void,
    desc: *const ZeKernelDesc,
    kernel: *mut *mut c_void,
) -> u32;
type ZeKernelDestroyFn = unsafe extern "C" fn(kernel: *mut c_void) -> u32;
type ZeKernelSetGroupSizeFn =
    unsafe extern "C" fn(kernel: *mut c_void, x: u32, y: u32, z: u32) -> u32;
type ZeKernelSetArgumentValueFn = unsafe extern "C" fn(
    kernel: *mut c_void,
    arg_index: u32,
    arg_size: usize,
    arg_value: *const c_void,
) -> u32;
type ZeCommandListAppendLaunchKernelFn = unsafe extern "C" fn(
    list: *mut c_void,
    kernel: *mut c_void,
    group_count: *const ZeGroupCount,
    signal_event: *mut c_void,
    num_wait_events: u32,
    wait_events: *const *mut c_void,
) -> u32;

/// 动态解析出的 Level Zero 函数表；`_lib` 字段保证符号生命周期覆盖函数指针使用期。
pub(crate) struct ZeApi {
    _lib: Library,
    pub ze_driver_get: ZeDriverGetFn,
    pub ze_device_get: ZeDeviceGetFn,
    pub ze_device_get_properties: ZeDeviceGetPropertiesFn,
    pub ze_device_get_module_properties: ZeDeviceGetModulePropertiesFn,
    pub ze_device_get_command_queue_group_properties: ZeDeviceGetCommandQueueGroupPropertiesFn,
    pub ze_context_create: ZeContextCreateFn,
    pub ze_context_destroy: ZeContextDestroyFn,
    pub ze_command_queue_create: ZeCommandQueueCreateFn,
    pub ze_command_queue_destroy: ZeCommandQueueDestroyFn,
    pub ze_command_queue_synchronize: ZeCommandQueueSynchronizeFn,
    pub ze_command_queue_execute_command_lists: ZeCommandQueueExecuteCommandListsFn,
    pub ze_command_list_create: ZeCommandListCreateFn,
    pub ze_command_list_destroy: ZeCommandListDestroyFn,
    pub ze_command_list_close: ZeCommandListCloseFn,
    pub ze_command_list_append_barrier: ZeCommandListAppendBarrierFn,
    pub ze_command_list_append_memory_copy: ZeCommandListAppendMemoryCopyFn,
    pub ze_mem_alloc_device: ZeMemAllocDeviceFn,
    pub ze_mem_alloc_host: ZeMemAllocHostFn,
    pub ze_mem_free: ZeMemFreeFn,
    pub ze_module_create: ZeModuleCreateFn,
    pub ze_module_destroy: ZeModuleDestroyFn,
    pub ze_module_build_log_destroy: ZeModuleBuildLogDestroyFn,
    pub ze_module_build_log_get_string: ZeModuleBuildLogGetStringFn,
    pub ze_kernel_create: ZeKernelCreateFn,
    pub ze_kernel_destroy: ZeKernelDestroyFn,
    pub ze_kernel_set_group_size: ZeKernelSetGroupSizeFn,
    pub ze_kernel_set_argument_value: ZeKernelSetArgumentValueFn,
    pub ze_command_list_append_launch_kernel: ZeCommandListAppendLaunchKernelFn,
}

impl ZeApi {
    /// 加载 `libze_loader`、解析全部核心符号并执行 `zeInit(0)`。
    pub fn load() -> Result<Arc<Self>, GscDecisionError> {
        #[cfg(target_os = "linux")]
        let candidates: &[&str] = &["libze_loader.so.1"];
        #[cfg(target_os = "windows")]
        let candidates: &[&str] = &["ze_loader.dll"];
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        return Err(unavailable(
            "Intel Level Zero backend is only supported on Linux and Windows; \
             install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU",
        ));

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let mut last_err = String::new();
            let mut loaded: Option<Library> = None;
            for name in candidates {
                // SAFETY: 加载已知系统动态库；Library 生命周期由 ZeApi::_lib 持有。
                match unsafe { Library::new(*name) } {
                    Ok(lib) => {
                        loaded = Some(lib);
                        break;
                    }
                    Err(err) => last_err = format!("{name}: {err}"),
                }
            }
            let lib = loaded.ok_or_else(|| {
                unavailable(format!(
                    "failed to load Intel Level Zero loader library ({last_err}); install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU"
                ))
            })?;

            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    // SAFETY: 符号名来自 ze_api.h 核心导出；`lib` 先 move 入结构体前复制函数指针。
                    let value = unsafe {
                        *lib.get::<$ty>(concat!($name, "\0").as_bytes()).map_err(|err| {
                            unavailable(format!("missing Level Zero symbol {}: {err}", $name))
                        })?
                    };
                    value
                }};
            }

            let api = ZeApi {
                ze_driver_get: sym!("zeDriverGet", ZeDriverGetFn),
                ze_device_get: sym!("zeDeviceGet", ZeDeviceGetFn),
                ze_device_get_properties: sym!("zeDeviceGetProperties", ZeDeviceGetPropertiesFn),
                ze_device_get_module_properties: sym!(
                    "zeDeviceGetModuleProperties",
                    ZeDeviceGetModulePropertiesFn
                ),
                ze_device_get_command_queue_group_properties: sym!(
                    "zeDeviceGetCommandQueueGroupProperties",
                    ZeDeviceGetCommandQueueGroupPropertiesFn
                ),
                ze_context_create: sym!("zeContextCreate", ZeContextCreateFn),
                ze_context_destroy: sym!("zeContextDestroy", ZeContextDestroyFn),
                ze_command_queue_create: sym!("zeCommandQueueCreate", ZeCommandQueueCreateFn),
                ze_command_queue_destroy: sym!("zeCommandQueueDestroy", ZeCommandQueueDestroyFn),
                ze_command_queue_synchronize: sym!(
                    "zeCommandQueueSynchronize",
                    ZeCommandQueueSynchronizeFn
                ),
                ze_command_queue_execute_command_lists: sym!(
                    "zeCommandQueueExecuteCommandLists",
                    ZeCommandQueueExecuteCommandListsFn
                ),
                ze_command_list_create: sym!("zeCommandListCreate", ZeCommandListCreateFn),
                ze_command_list_destroy: sym!("zeCommandListDestroy", ZeCommandListDestroyFn),
                ze_command_list_close: sym!("zeCommandListClose", ZeCommandListCloseFn),
                ze_command_list_append_barrier: sym!(
                    "zeCommandListAppendBarrier",
                    ZeCommandListAppendBarrierFn
                ),
                ze_command_list_append_memory_copy: sym!(
                    "zeCommandListAppendMemoryCopy",
                    ZeCommandListAppendMemoryCopyFn
                ),
                ze_mem_alloc_device: sym!("zeMemAllocDevice", ZeMemAllocDeviceFn),
                ze_mem_alloc_host: sym!("zeMemAllocHost", ZeMemAllocHostFn),
                ze_mem_free: sym!("zeMemFree", ZeMemFreeFn),
                ze_module_create: sym!("zeModuleCreate", ZeModuleCreateFn),
                ze_module_destroy: sym!("zeModuleDestroy", ZeModuleDestroyFn),
                ze_module_build_log_destroy: sym!(
                    "zeModuleBuildLogDestroy",
                    ZeModuleBuildLogDestroyFn
                ),
                ze_module_build_log_get_string: sym!(
                    "zeModuleBuildLogGetString",
                    ZeModuleBuildLogGetStringFn
                ),
                ze_kernel_create: sym!("zeKernelCreate", ZeKernelCreateFn),
                ze_kernel_destroy: sym!("zeKernelDestroy", ZeKernelDestroyFn),
                ze_kernel_set_group_size: sym!("zeKernelSetGroupSize", ZeKernelSetGroupSizeFn),
                ze_kernel_set_argument_value: sym!(
                    "zeKernelSetArgumentValue",
                    ZeKernelSetArgumentValueFn
                ),
                ze_command_list_append_launch_kernel: sym!(
                    "zeCommandListAppendLaunchKernel",
                    ZeCommandListAppendLaunchKernelFn
                ),
                _lib: lib,
            };
            // SAFETY: 动态库已加载且符号已解析；进程生命周期内 zeInit 幂等且无需配对 zeShutdown。
            let rc = unsafe {
                let init: ZeInitFn = *api._lib.get::<ZeInitFn>(b"zeInit\0").map_err(|err| {
                    unavailable(format!("missing Level Zero symbol zeInit: {err}"))
                })?;
                init(0)
            };
            check_rc(rc, "zeInit")?;
            Ok(Arc::new(api))
        }
    }
}

fn device_name_from_props(props: &ZeDeviceProperties) -> String {
    let len = props
        .name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(props.name.len());
    String::from_utf8_lossy(&props.name[..len]).into_owned()
}

/// 枚举到的 Intel GPU 描述（仅包含 PCI vendor `0x8086` 且 `ZE_DEVICE_TYPE_GPU` 的设备）。
#[derive(Clone, Debug)]
pub(crate) struct IntelDeviceDescriptor {
    pub driver: usize,
    pub device: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
}

fn enumerate_with_api(api: &ZeApi) -> Result<Vec<IntelDeviceDescriptor>, GscDecisionError> {
    let mut driver_count = 0u32;
    // SAFETY: 有效函数指针；查询数量时数组指针按规范传 null。
    check_rc(
        unsafe { (api.ze_driver_get)(&mut driver_count, std::ptr::null_mut()) },
        "zeDriverGet(count)",
    )?;
    if driver_count == 0 {
        return Ok(Vec::new());
    }
    let mut drivers: Vec<*mut c_void> = vec![std::ptr::null_mut(); driver_count as usize];
    // SAFETY: Vec 长度与 driver_count 一致，句柄缓冲有效。
    check_rc(
        unsafe { (api.ze_driver_get)(&mut driver_count, drivers.as_mut_ptr()) },
        "zeDriverGet(list)",
    )?;
    drivers.truncate(driver_count as usize);

    let mut found = Vec::new();
    for driver in drivers {
        let mut device_count = 0u32;
        // SAFETY: `driver` 来自 zeDriverGet；查询设备数量。
        check_rc(
            unsafe { (api.ze_device_get)(driver, &mut device_count, std::ptr::null_mut()) },
            "zeDeviceGet(count)",
        )?;
        if device_count == 0 {
            continue;
        }
        let mut devices: Vec<*mut c_void> = vec![std::ptr::null_mut(); device_count as usize];
        // SAFETY: 分配长度与 device_count 匹配。
        check_rc(
            unsafe { (api.ze_device_get)(driver, &mut device_count, devices.as_mut_ptr()) },
            "zeDeviceGet(list)",
        )?;
        devices.truncate(device_count as usize);

        for device in devices {
            // SAFETY: 全零初始化后按规范填 stype 与 p_next；结构体字段与 ze_api.h 一致。
            let mut props: ZeDeviceProperties = unsafe { std::mem::zeroed() };
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            // SAFETY: 有效设备句柄与完整布局的输出结构体指针。
            check_rc(
                unsafe { (api.ze_device_get_properties)(device, &mut props) },
                "zeDeviceGetProperties",
            )?;
            if props.device_type != ZE_DEVICE_TYPE_GPU || props.vendor_id != INTEL_PCI_VENDOR_ID {
                continue;
            }
            found.push(IntelDeviceDescriptor {
                driver: as_handle(driver),
                device: as_handle(device),
                name: device_name_from_props(&props),
                vendor_id: props.vendor_id,
                device_id: props.device_id,
            });
        }
    }
    Ok(found)
}

/// 通过 Level Zero 枚举 Intel GPU（无驱动/无 Intel GPU 返回 `Ok(vec![])`；加载/初始化失败返回 `BackendUnavailable`）。
pub(crate) fn enumerate_intel_devices() -> Result<Vec<IntelDeviceDescriptor>, GscDecisionError> {
    let api = ZeApi::load()?;
    enumerate_with_api(&api)
}

fn query_supports_fp16(api: &ZeApi, device: usize) -> Result<bool, GscDecisionError> {
    const ZE_DEVICE_MODULE_FLAG_FP16: u32 = 1 << 0;
    // SAFETY: 全零初始化结构体并填官方 stype。
    let mut props: ZeDeviceModuleProperties = unsafe { std::mem::zeroed() };
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
    // SAFETY: 有效设备句柄与完整结构体缓冲。
    check_rc(
        unsafe { (api.ze_device_get_module_properties)(as_ptr(device), &mut props) },
        "zeDeviceGetModuleProperties",
    )?;
    Ok(props.flags & ZE_DEVICE_MODULE_FLAG_FP16 != 0)
}

fn compute_queue_ordinal(api: &ZeApi, device: usize) -> Result<u32, GscDecisionError> {
    let mut count = 0u32;
    // SAFETY: 查询命令队列组数量。
    check_rc(
        unsafe {
            (api.ze_device_get_command_queue_group_properties)(
                as_ptr(device),
                &mut count,
                std::ptr::null_mut(),
            )
        },
        "zeDeviceGetCommandQueueGroupProperties(count)",
    )?;
    if count == 0 {
        return Err(unavailable("Intel GPU exposes zero command queue groups"));
    }
    // SAFETY: 全零初始化数组，逐元素设置 stype。
    let mut groups: Vec<ZeCommandQueueGroupProperties> = (0..count)
        .map(|_| {
            let mut item: ZeCommandQueueGroupProperties = unsafe { std::mem::zeroed() };
            item.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
            item
        })
        .collect();
    // SAFETY: Vec 长度与 count 一致；结构体布局与 ze_api.h 一致。
    check_rc(
        unsafe {
            (api.ze_device_get_command_queue_group_properties)(
                as_ptr(device),
                &mut count,
                groups.as_mut_ptr(),
            )
        },
        "zeDeviceGetCommandQueueGroupProperties(list)",
    )?;
    groups
        .iter()
        .position(|group| group.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE != 0)
        .map(|idx| idx as u32)
        .ok_or_else(|| unavailable("Intel GPU exposes no compute-capable command queue group"))
}

// ─── USM RAII allocations ────────────────────────────────────────────────────

pub(crate) struct DeviceBuf {
    api: Arc<ZeApi>,
    context: usize,
    pub ptr: usize,
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: ptr 由 zeMemAllocDevice 分配且未提前释放；context 在批次 Drop 后仍有效（由 L0Context 保证）。
        unsafe {
            (self.api.ze_mem_free)(as_ptr(self.context), as_ptr(self.ptr));
        }
    }
}

pub(crate) struct HostBuf {
    api: Arc<ZeApi>,
    context: usize,
    pub ptr: usize,
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        // SAFETY: 同 DeviceBuf；只在 context 生命周期内释放。
        unsafe {
            (self.api.ze_mem_free)(as_ptr(self.context), as_ptr(self.ptr));
        }
    }
}

// ─── Device context & command batches ────────────────────────────────────────

/// 持有一个选定 Intel GPU 的 context 与 compute command queue。
/// 所有句柄以 `usize` 存储，跨线程访问由上层 `Mutex` 串行化。
pub(crate) struct L0Context {
    pub api: Arc<ZeApi>,
    pub context: usize,
    pub device: usize,
    pub queue: usize,
    pub queue_group_ordinal: u32,
    pub device_name: String,
    pub supports_fp16: bool,
}

impl L0Context {
    pub fn open(device_index: usize) -> Result<Self, GscDecisionError> {
        let api = ZeApi::load()?;
        let devices = enumerate_with_api(&api)?;
        if devices.is_empty() {
            return Err(unavailable(
                "no Intel GPU found via Level Zero (PCI vendor 0x8086, ZE_DEVICE_TYPE_GPU); install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU",
            ));
        }
        let desc = devices.get(device_index).cloned().ok_or_else(|| {
            unavailable(format!(
                "Intel device_index {device_index} out of range: Level Zero enumerated {} Intel GPU device(s); install Intel Level Zero driver (libze_loader) and an Intel Arc/Xe GPU",
                devices.len()
            ))
        })?;
        let supports_fp16 = query_supports_fp16(&api, desc.device)?;
        let ordinal = compute_queue_ordinal(&api, desc.device)?;

        let ctx_desc = ZeContextDesc {
            stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
            p_next: std::ptr::null(),
            flags: 0,
        };
        let mut context = std::ptr::null_mut::<c_void>();
        // SAFETY: driver 与 desc 来自已校验的枚举与官方布局。
        check_rc(
            unsafe {
                (api.ze_context_create)(
                    as_ptr(desc.driver),
                    &ctx_desc,
                    &mut context as *mut *mut c_void,
                )
            },
            "zeContextCreate",
        )?;

        let queue_desc = ZeCommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: std::ptr::null(),
            ordinal,
            index: 0,
            flags: 0,
            mode: ZE_COMMAND_QUEUE_MODE_DEFAULT,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
        };
        let mut queue = std::ptr::null_mut::<c_void>();
        // SAFETY: context 刚创建成功，device 为对应驱动下的 Intel GPU。
        let queue_rc = unsafe {
            (api.ze_command_queue_create)(
                context,
                as_ptr(desc.device),
                &queue_desc,
                &mut queue as *mut *mut c_void,
            )
        };
        if queue_rc != ZE_RESULT_SUCCESS {
            // SAFETY: context 已创建成功且本次不再使用。
            unsafe { (api.ze_context_destroy)(context) };
            return Err(ze_failure("zeCommandQueueCreate", queue_rc));
        }

        Ok(Self {
            api,
            context: as_handle(context),
            device: desc.device,
            queue: as_handle(queue),
            queue_group_ordinal: ordinal,
            device_name: desc.name,
            supports_fp16,
        })
    }

    /// 从 SPIR-V words 创建 Level Zero module；失败时读取 build log 拼入错误信息。
    pub fn create_module(&self, words: &[u32]) -> Result<usize, GscDecisionError> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return Err(unavailable(
                "internal SPIR-V generator produced invalid header",
            ));
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let desc = ZeModuleDesc {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            p_next: std::ptr::null(),
            format: ZE_MODULE_FORMAT_IL_SPIRV,
            input_size: bytes.len(),
            p_input_module: bytes.as_ptr(),
            p_build_flags: std::ptr::null(),
            p_constants: std::ptr::null(),
        };
        let mut module = std::ptr::null_mut::<c_void>();
        let mut build_log = std::ptr::null_mut::<c_void>();
        // SAFETY: context/device 有效；desc 指向的 bytes 在调用期间存活。
        let rc = unsafe {
            (self.api.ze_module_create)(
                as_ptr(self.context),
                as_ptr(self.device),
                &desc,
                &mut module as *mut *mut c_void,
                &mut build_log as *mut *mut c_void,
            )
        };
        if rc != ZE_RESULT_SUCCESS {
            let detail = self.read_build_log(build_log);
            return Err(unavailable(format!(
                "Level Zero SPIR-V module compilation failed (ze_result_t=0x{rc:08x}){detail}"
            )));
        }
        if !build_log.is_null() {
            // SAFETY: 驱动返回的 build log 句柄只在此处释放一次。
            unsafe { (self.api.ze_module_build_log_destroy)(build_log) };
        }
        Ok(as_handle(module))
    }

    fn read_build_log(&self, build_log: *mut c_void) -> String {
        if build_log.is_null() {
            return String::new();
        }
        let mut size = 0usize;
        let mut text = String::new();
        // SAFETY: build_log 为驱动刚返回的有效句柄；先查询长度再读取字符串。
        let rc_size = unsafe {
            (self.api.ze_module_build_log_get_string)(build_log, &mut size, std::ptr::null_mut())
        };
        if rc_size == ZE_RESULT_SUCCESS && size > 0 {
            let mut buffer = vec![0u8; size];
            let rc_get = unsafe {
                (self.api.ze_module_build_log_get_string)(
                    build_log,
                    &mut size,
                    buffer.as_mut_ptr() as *mut c_char,
                )
            };
            if rc_get == ZE_RESULT_SUCCESS {
                if let Some(nul) = buffer.iter().position(|&b| b == 0) {
                    buffer.truncate(nul);
                }
                text = String::from_utf8_lossy(&buffer).into_owned();
            }
        }
        // SAFETY: 释放本次查询得到的 build log 句柄。
        unsafe { (self.api.ze_module_build_log_destroy)(build_log) };
        if text.trim().is_empty() {
            String::new()
        } else {
            format!(": {}", text.trim())
        }
    }

    pub fn create_kernel(&self, module: usize, name: &str) -> Result<usize, GscDecisionError> {
        let c_name = CString::new(name)
            .map_err(|err| unavailable(format!("invalid kernel name {name:?}: {err}")))?;
        let desc = ZeKernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            p_kernel_name: c_name.as_ptr(),
        };
        let mut kernel = std::ptr::null_mut::<c_void>();
        // SAFETY: module 为本 context 创建的有效模块，name 在调用期间存活。
        check_rc(
            unsafe {
                (self.api.ze_kernel_create)(as_ptr(module), &desc, &mut kernel as *mut *mut c_void)
            },
            "zeKernelCreate",
        )?;
        // SAFETY: kernel 刚创建成功；设置与模块 LocalSize 一致的组大小。
        let group_rc =
            unsafe { (self.api.ze_kernel_set_group_size)(kernel, KERNEL_LOCAL_SIZE_X, 1, 1) };
        if group_rc != ZE_RESULT_SUCCESS {
            // SAFETY: kernel 创建成功但设置组大小失败，立即回收避免泄漏。
            unsafe { (self.api.ze_kernel_destroy)(kernel) };
            return Err(ze_failure("zeKernelSetGroupSize", group_rc));
        }
        Ok(as_handle(kernel))
    }

    pub fn create_batch(&self) -> Result<DeviceBatch, GscDecisionError> {
        let desc = ZeCommandListDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
            p_next: std::ptr::null(),
            command_queue_group_ordinal: self.queue_group_ordinal,
            flags: 0,
        };
        let mut list = std::ptr::null_mut::<c_void>();
        // SAFETY: context/device 与队列组 ordinal 均已通过校验。
        check_rc(
            unsafe {
                (self.api.ze_command_list_create)(
                    as_ptr(self.context),
                    as_ptr(self.device),
                    &desc,
                    &mut list as *mut *mut c_void,
                )
            },
            "zeCommandListCreate",
        )?;
        Ok(DeviceBatch {
            api: Arc::clone(&self.api),
            context: self.context,
            device: self.device,
            queue: self.queue,
            list: as_handle(list),
            synced: false,
            _dev_keepalive: Vec::new(),
            host_keepalive: Vec::new(),
            read_buffers: Vec::new(),
        })
    }
}

impl Drop for L0Context {
    fn drop(&mut self) {
        // SAFETY: 队列与上下文在 IntelInner Drop 销毁全部 kernel/module 之后释放。
        unsafe {
            (self.api.ze_command_queue_destroy)(as_ptr(self.queue));
            (self.api.ze_context_destroy)(as_ptr(self.context));
        }
    }
}

/// 传给 kernel 的参数（USM 指针按 `size_of::<usize>()` 传值；标量按值传）。
#[derive(Clone, Copy, Debug)]
pub(crate) enum ArgValue {
    Ptr(usize),
    U32(u32),
    F32(f32),
}

impl ArgValue {
    fn set(&self, api: &ZeApi, kernel: usize, index: u32) -> Result<(), GscDecisionError> {
        match self {
            ArgValue::Ptr(value) => {
                // SAFETY: value 地址在本调用期间有效，arg_size 为 64 位 USM 指针宽度。
                let rc = unsafe {
                    (api.ze_kernel_set_argument_value)(
                        as_ptr(kernel),
                        index,
                        std::mem::size_of::<usize>(),
                        (value as *const usize).cast::<c_void>(),
                    )
                };
                check_rc(rc, "zeKernelSetArgumentValue(ptr)")
            }
            ArgValue::U32(value) => {
                // SAFETY: u32 值地址有效且 arg_size 匹配。
                let rc = unsafe {
                    (api.ze_kernel_set_argument_value)(
                        as_ptr(kernel),
                        index,
                        std::mem::size_of::<u32>(),
                        (value as *const u32).cast::<c_void>(),
                    )
                };
                check_rc(rc, "zeKernelSetArgumentValue(u32)")
            }
            ArgValue::F32(value) => {
                // SAFETY: f32 值地址有效且 arg_size 匹配。
                let rc = unsafe {
                    (api.ze_kernel_set_argument_value)(
                        as_ptr(kernel),
                        index,
                        std::mem::size_of::<f32>(),
                        (value as *const f32).cast::<c_void>(),
                    )
                };
                check_rc(rc, "zeKernelSetArgumentValue(f32)")
            }
        }
    }
}

/// 单次 command list 录制批次：所有 H2D staging 与设备缓冲保留到队列同步完成后释放。
pub(crate) struct DeviceBatch {
    api: Arc<ZeApi>,
    context: usize,
    device: usize,
    queue: usize,
    list: usize,
    synced: bool,
    _dev_keepalive: Vec<DeviceBuf>,
    host_keepalive: Vec<HostBuf>,
    read_buffers: Vec<(HostBuf, usize)>,
}

impl DeviceBatch {
    fn append_copy(&self, dst: usize, src: usize, bytes: usize) -> Result<(), GscDecisionError> {
        // SAFETY: dst/src 指向本次批次持有生命周期有效的 USM 分配；随后 barrier 保证依赖顺序。
        check_rc(
            unsafe {
                (self.api.ze_command_list_append_memory_copy)(
                    as_ptr(self.list),
                    as_ptr(dst),
                    src as *const c_void,
                    bytes,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            "zeCommandListAppendMemoryCopy",
        )?;
        self.append_barrier()
    }

    fn append_barrier(&self) -> Result<(), GscDecisionError> {
        // SAFETY: 无事件同步的列表内 barrier，合法句柄。
        check_rc(
            unsafe {
                (self.api.ze_command_list_append_barrier)(
                    as_ptr(self.list),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            "zeCommandListAppendBarrier",
        )
    }

    /// 上传非空 f32 切片到新的 device USM 缓冲并返回设备指针。
    pub fn upload_f32(&mut self, data: &[f32]) -> Result<usize, GscDecisionError> {
        if data.is_empty() {
            return Err(unavailable("internal upload_f32 called with empty slice"));
        }
        let bytes = data
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| unavailable("device upload byte size overflow"))?;
        let dev = DeviceBatch::alloc_dev_owned(self, bytes)?;
        let dev_ptr = dev.ptr;
        self._dev_keepalive.push(dev);
        let host = DeviceBatch::alloc_host_owned(self, bytes)?;
        // SAFETY: host USM 缓冲大小为 bytes，源切片长度恰好 bytes 且不重叠。
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                as_ptr(host.ptr).cast::<u8>(),
                bytes,
            );
        }
        let host_ptr = host.ptr;
        self.host_keepalive.push(host);
        self.append_copy(dev_ptr, host_ptr, bytes)?;
        Ok(dev_ptr)
    }

    /// 分配输出设备缓冲（内核完整写出每个元素，不依赖初始内容）。
    pub fn alloc_output_f32(&mut self, len: usize) -> Result<usize, GscDecisionError> {
        if len == 0 {
            return Err(unavailable(
                "internal alloc_output_f32 called with zero length",
            ));
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| unavailable("device output byte size overflow"))?;
        let dev = DeviceBatch::alloc_dev_owned(self, bytes)?;
        let ptr = dev.ptr;
        self._dev_keepalive.push(dev);
        Ok(ptr)
    }

    fn alloc_dev_owned(&self, bytes: usize) -> Result<DeviceBuf, GscDecisionError> {
        let desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let mut ptr = std::ptr::null_mut::<c_void>();
        // SAFETY: context 有效；desc 与官方布局一致；alignment=64 为 2 的幂。
        check_rc(
            unsafe {
                (self.api.ze_mem_alloc_device)(
                    as_ptr(self.context),
                    &desc,
                    bytes,
                    64,
                    as_ptr(self.device),
                    &mut ptr as *mut *mut c_void,
                )
            },
            "zeMemAllocDevice",
        )?;
        Ok(DeviceBuf {
            api: Arc::clone(&self.api),
            context: self.context,
            ptr: as_handle(ptr),
        })
    }

    fn alloc_host_owned(&self, bytes: usize) -> Result<HostBuf, GscDecisionError> {
        let desc = ZeHostMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
        };
        let mut ptr = std::ptr::null_mut::<c_void>();
        // SAFETY: context 有效；host USM 分配无需 device 参数。
        check_rc(
            unsafe {
                (self.api.ze_mem_alloc_host)(
                    as_ptr(self.context),
                    &desc,
                    bytes,
                    64,
                    &mut ptr as *mut *mut c_void,
                )
            },
            "zeMemAllocHost",
        )?;
        Ok(HostBuf {
            api: Arc::clone(&self.api),
            context: self.context,
            ptr: as_handle(ptr),
        })
    }

    /// 录制 D2H 拷贝；结果在 `finish` 返回的 `Vec` 中按调用顺序排列。
    pub fn read_f32(&mut self, dev_ptr: usize, len: usize) -> Result<(), GscDecisionError> {
        if len == 0 {
            return Err(unavailable("internal read_f32 called with zero length"));
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| unavailable("device read byte size overflow"))?;
        let host = self.alloc_host_owned(bytes)?;
        self.append_copy(host.ptr, dev_ptr, bytes)?;
        self.read_buffers.push((host, len));
        Ok(())
    }

    /// 录制一次 kernel launch（local size 256）并在之后追加 barrier。
    pub fn launch(
        &mut self,
        kernel: usize,
        args: &[ArgValue],
        work_items: usize,
    ) -> Result<(), GscDecisionError> {
        if work_items == 0 {
            return Err(unavailable("internal kernel launch with zero work items"));
        }
        for (index, arg) in args.iter().enumerate() {
            let arg_index =
                u32::try_from(index).map_err(|_| unavailable("kernel argument index overflow"))?;
            arg.set(&self.api, kernel, arg_index)?;
        }
        // SAFETY: kernel 已设置组大小 256，参数均已绑定。
        check_rc(
            unsafe {
                (self.api.ze_kernel_set_group_size)(as_ptr(kernel), KERNEL_LOCAL_SIZE_X, 1, 1)
            },
            "zeKernelSetGroupSize",
        )?;
        let groups_x_u64 = (work_items as u64).div_ceil(u64::from(KERNEL_LOCAL_SIZE_X));
        let groups_x = u32::try_from(groups_x_u64)
            .map_err(|_| unavailable(format!("kernel group count {groups_x_u64} exceeds u32")))?;
        let group_count = ZeGroupCount {
            group_count_x: groups_x,
            group_count_y: 1,
            group_count_z: 1,
        };
        // SAFETY: launch 参数与 group count 在调用期间有效。
        check_rc(
            unsafe {
                (self.api.ze_command_list_append_launch_kernel)(
                    as_ptr(self.list),
                    as_ptr(kernel),
                    &group_count,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            "zeCommandListAppendLaunchKernel",
        )?;
        self.append_barrier()
    }

    /// 关闭列表、提交执行、同步队列并按录制顺序返回全部 D2H 输出。
    pub fn finish(mut self) -> Result<Vec<Vec<f32>>, GscDecisionError> {
        // SAFETY: 当前列表尚未 close 或执行。
        check_rc(
            unsafe { (self.api.ze_command_list_close)(as_ptr(self.list)) },
            "zeCommandListClose",
        )?;
        let lists = [as_ptr(self.list)];
        // SAFETY: 列表已 close；fence=null，无 fence 通知。
        check_rc(
            unsafe {
                (self.api.ze_command_queue_execute_command_lists)(
                    as_ptr(self.queue),
                    1,
                    lists.as_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "zeCommandQueueExecuteCommandLists",
        )?;
        // SAFETY: 阻塞等待队列执行完成后再读取 host USM。
        let sync_rc = unsafe {
            (self.api.ze_command_queue_synchronize)(as_ptr(self.queue), ZE_TIMEOUT_INFINITE)
        };
        check_rc(sync_rc, "zeCommandQueueSynchronize")?;
        self.synced = true;

        let mut out = Vec::with_capacity(self.read_buffers.len());
        for (host, len) in &self.read_buffers {
            // SAFETY: 队列已同步，host USM 缓冲至少包含 len 个 f32。
            let slice = unsafe { std::slice::from_raw_parts(as_ptr(host.ptr).cast::<f32>(), *len) };
            out.push(slice.to_vec());
        }
        Ok(out)
    }
}

impl Drop for DeviceBatch {
    fn drop(&mut self) {
        // SAFETY: 若执行后出错提前返回，先尽力等待队列空闲，避免 USM 在 GPU 仍在读写时被释放。
        if !self.synced {
            unsafe {
                (self.api.ze_command_queue_synchronize)(as_ptr(self.queue), ZE_TIMEOUT_INFINITE);
            }
        }
        unsafe {
            (self.api.ze_command_list_destroy)(as_ptr(self.list));
        }
        // 随后字段按声明顺序 Drop：先 _dev_keepalive? 注意 Rust 字段 drop 顺序为声明顺序：
        // 顺序无关，因为列表已销毁且队列已同步，USM 释放互不依赖。
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_struct_sizes_match_official_ze_api_on_64_bit() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(std::mem::size_of::<ZeContextDesc>(), 24);
            assert_eq!(std::mem::size_of::<ZeCommandQueueDesc>(), 40);
            assert_eq!(std::mem::size_of::<ZeCommandListDesc>(), 24);
            assert_eq!(std::mem::size_of::<ZeDeviceMemAllocDesc>(), 24);
            assert_eq!(std::mem::size_of::<ZeHostMemAllocDesc>(), 24);
            assert_eq!(std::mem::size_of::<ZeDeviceProperties>(), 368);
            assert_eq!(std::mem::size_of::<ZeDeviceModuleProperties>(), 64);
            assert_eq!(std::mem::size_of::<ZeCommandQueueGroupProperties>(), 40);
            assert_eq!(std::mem::size_of::<ZeModuleDesc>(), 56);
            assert_eq!(std::mem::size_of::<ZeKernelDesc>(), 32);
            assert_eq!(std::mem::size_of::<ZeGroupCount>(), 12);
        }
    }

    #[test]
    fn official_structure_type_constants_are_consistent() {
        assert_eq!(ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0xd);
        assert_eq!(ZE_STRUCTURE_TYPE_MODULE_DESC, 0x1b);
        assert_eq!(ZE_STRUCTURE_TYPE_KERNEL_DESC, 0x1d);
        assert_eq!(INTEL_PCI_VENDOR_ID, 0x8086);
    }

    #[test]
    fn enumerate_intel_devices_never_panics_and_filters_non_intel_gpus() {
        if let Ok(devices) = enumerate_intel_devices() {
            for dev in devices {
                assert_eq!(dev.vendor_id, INTEL_PCI_VENDOR_ID);
            }
        }
    }
}
