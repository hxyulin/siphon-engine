//! Zero-dependency `dlopen` Vulkan 1.3 and `VK_KHR_cooperative_matrix` hardware probe.
//!
//! Dynamically loads the platform Vulkan ICD loader (`libvulkan.so.1` on Linux,
//! `libMoltenVK.dylib` / `libvulkan.1.dylib` on macOS) via `libloading` without linking
//! against a Vulkan SDK at build time. Never panics when Vulkan is absent.

use std::{
    ffi::{CStr, c_char, c_void},
    fmt,
    ptr::{self, NonNull},
    sync::{Mutex, OnceLock},
};

use anyhow::Result;
use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};

/// Hardware GPU vendor identified via PCI vendor ID or MoltenVK device name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VulkanVendor {
    /// Intel Arc / Battlemage / Lunar Lake / Xe (`0x8086`).
    Intel,
    /// AMD RDNA3 / RDNA4 / CDNA (`0x1002`).
    Amd,
    /// NVIDIA GeForce / RTX / Blackwell / Ada (`0x10DE`).
    Nvidia,
    /// Apple Silicon exposed through MoltenVK (`0x106B`).
    AppleMoltenVk,
    /// Unrecognized PCI vendor ID.
    Other(u32),
}

impl VulkanVendor {
    /// Classifies a Vulkan PCI `vendor_id` and `device_name`.
    #[must_use]
    pub fn classify(vendor_id: u32, device_name: &str) -> Self {
        match vendor_id {
            0x8086 => Self::Intel,
            0x1002 => Self::Amd,
            0x10DE => Self::Nvidia,
            0x106B => Self::AppleMoltenVk,
            _ if device_name.contains("Apple") || device_name.contains("MoltenVK") => {
                Self::AppleMoltenVk
            }
            other => Self::Other(other),
        }
    }

    /// Recommended Vulkan compute subgroup width for this vendor's SIMT/SIMD hardware.
    #[must_use]
    pub const fn recommended_subgroup_size(self) -> u32 {
        match self {
            Self::Intel => 16,
            Self::Amd | Self::Nvidia | Self::AppleMoltenVk | Self::Other(_) => 32,
        }
    }

    /// Short human-readable vendor name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Intel => "intel",
            Self::Amd => "amd",
            Self::Nvidia => "nvidia",
            Self::AppleMoltenVk => "apple-moltenvk",
            Self::Other(_) => "other",
        }
    }
}

impl fmt::Display for VulkanVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other(id) => write!(f, "other(0x{id:04x})"),
            _ => f.write_str(self.label()),
        }
    }
}

/// Physical device category reported by `VkPhysicalDeviceType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VulkanDeviceType {
    /// Discrete add-in GPU (e.g. Intel Arc B580, AMD RX 9070 XT, NVIDIA RTX 5090).
    DiscreteGpu,
    /// Integrated GPU (e.g. Intel Lunar Lake Xe2, AMD Strix Halo, Apple Silicon).
    IntegratedGpu,
    /// Virtualized GPU.
    VirtualGpu,
    /// Software/CPU Vulkan implementation (e.g. Mesa lavapipe / SwiftShader).
    Cpu,
    /// Other/unknown Vulkan physical device type.
    Other,
}

impl VulkanDeviceType {
    #[must_use]
    const fn from_vk(raw: u32) -> Self {
        match raw {
            1 => Self::IntegratedGpu,
            2 => Self::DiscreteGpu,
            3 => Self::VirtualGpu,
            4 => Self::Cpu,
            _ => Self::Other,
        }
    }
}

/// Hardware capabilities of a single probed Vulkan physical device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors explicit Vulkan extension feature flags required by Siphon compute shaders"
)]
pub struct VulkanDeviceInfo {
    /// Zero-based physical device ordinal returned by `vkEnumeratePhysicalDevices`.
    pub device_index: usize,
    /// Human-readable device name (`VkPhysicalDeviceProperties::deviceName`).
    pub device_name: String,
    /// Classified GPU vendor.
    pub vendor: VulkanVendor,
    /// Raw PCI vendor ID.
    pub vendor_id: u32,
    /// Raw PCI device ID.
    pub device_id: u32,
    /// Physical device type (discrete, integrated, CPU, etc.).
    pub device_type: VulkanDeviceType,
    /// Formatted Vulkan API version string (`major.minor.patch`).
    pub api_version: String,
    /// Raw packed Vulkan API version word.
    pub api_version_raw: u32,
    /// Vendor-specific raw driver version word.
    pub driver_version: u32,
    /// Dynamic library path that loaded the Vulkan ICD.
    pub loaded_library: String,
    /// Whether `VK_KHR_cooperative_matrix` (Intel XMX / AMD WMMA / NVIDIA Tensor Core) is supported.
    pub supports_cooperative_matrix: bool,
    /// Whether `VK_KHR_shader_float16_int8` is supported.
    pub supports_float16_int8: bool,
    /// Whether `VK_KHR_8bit_storage` is supported.
    pub supports_8bit_storage: bool,
    /// Whether `VK_EXT_subgroup_size_control` is supported.
    pub supports_subgroup_size_control: bool,
    /// Recommended subgroup width (16 for Intel Xe/Arc, 32 for AMD/NVIDIA/Apple).
    pub recommended_subgroup_size: u32,
}

// -- Minimal Vulkan 1.3 C ABI declarations (no external crate or SDK required) --

type VkResult = i32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type PfnVkVoidFunction = Option<unsafe extern "system" fn()>;

const VK_SUCCESS: VkResult = 0;
const VK_INCOMPLETE: VkResult = 5;
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: u32 = 0x0000_0001;

const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

fn format_api_version(v: u32) -> String {
    let major = (v >> 22) & 0x7F;
    let minor = (v >> 12) & 0x3FF;
    let patch = v & 0xFFF;
    format!("{major}.{minor}.{patch}")
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C, align(8))]
struct VkPhysicalDevicePropertiesBuf {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    // Generous zero-initialized padding covering VkPhysicalDeviceLimits + VkPhysicalDeviceSparseProperties
    // (~524 bytes on 64-bit platforms) so drivers never write out of bounds.
    _limits_and_sparse_pad: [u8; 1024],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}

type PfnVkGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> PfnVkVoidFunction;
type PfnVkEnumerateInstanceExtensionProperties =
    unsafe extern "system" fn(*const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
type PfnVkCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
type PfnVkDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
type PfnVkEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnVkGetPhysicalDeviceProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDevicePropertiesBuf);
type PfnVkEnumerateDeviceExtensionProperties = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;

/// Returns the platform-specific candidate Vulkan ICD / MoltenVK shared library paths.
#[must_use]
pub const fn vulkan_icd_candidates() -> &'static [&'static str] {
    if cfg!(target_os = "macos") {
        &[
            "libMoltenVK.dylib",
            "libvulkan.1.dylib",
            "libvulkan.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
        ]
    } else if cfg!(target_os = "windows") {
        &["vulkan-1.dll"]
    } else {
        &["libvulkan.so.1", "libvulkan.so"]
    }
}

fn c_char_buf_to_string(buf: &[c_char]) -> String {
    let nul = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..nul]
        .iter()
        .map(|&c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

unsafe fn load_instance_fn<T: Copy>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &CStr,
) -> Option<T> {
    // SAFETY: Caller ensures `get_proc` is a valid `vkGetInstanceProcAddr` pointer and `T`
    // matches the exact C function pointer signature for `name`.
    let raw = unsafe { get_proc(instance, name.as_ptr()) }?;
    let raw_ptr: unsafe extern "system" fn() = raw;
    // SAFETY: `T` is a Vulkan `extern "system" fn` pointer of identical size to `raw_ptr`.
    Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&raw_ptr) })
}

struct InstanceGuard {
    instance: NonNull<c_void>,
    destroy: PfnVkDestroyInstance,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        // SAFETY: `self.instance` was created by `vkCreateInstance` and is destroyed once.
        unsafe { (self.destroy)(self.instance.as_ptr(), ptr::null()) };
    }
}

unsafe fn supports_portability_enumeration(get_proc: PfnVkGetInstanceProcAddr) -> bool {
    let Some(enum_inst_ext) = (unsafe {
        load_instance_fn::<PfnVkEnumerateInstanceExtensionProperties>(
            get_proc,
            ptr::null_mut(),
            c"vkEnumerateInstanceExtensionProperties",
        )
    }) else {
        return false;
    };
    let mut count = 0u32;
    if unsafe { enum_inst_ext(ptr::null(), &raw mut count, ptr::null_mut()) } != VK_SUCCESS
        || count == 0
    {
        return false;
    }
    let mut exts = vec![
        VkExtensionProperties {
            extension_name: [0; 256],
            spec_version: 0,
        };
        count as usize
    ];
    let res = unsafe { enum_inst_ext(ptr::null(), &raw mut count, exts.as_mut_ptr()) };
    if res != VK_SUCCESS && res != VK_INCOMPLETE {
        return false;
    }
    exts[..count as usize]
        .iter()
        .any(|e| c_char_buf_to_string(&e.extension_name) == "VK_KHR_portability_enumeration")
}

unsafe fn create_probe_instance(get_proc: PfnVkGetInstanceProcAddr) -> Option<InstanceGuard> {
    let create_instance = unsafe {
        load_instance_fn::<PfnVkCreateInstance>(get_proc, ptr::null_mut(), c"vkCreateInstance")
    }?;
    let has_portability = unsafe { supports_portability_enumeration(get_proc) };
    let portability_ext = c"VK_KHR_portability_enumeration".as_ptr();

    let api_candidates = [
        vk_make_api_version(0, 1, 3, 0),
        vk_make_api_version(0, 1, 2, 0),
        vk_make_api_version(0, 1, 1, 0),
        vk_make_api_version(0, 1, 0, 0),
    ];

    let mut raw_instance: VkInstance = ptr::null_mut();
    for api_version in api_candidates {
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: c"siphon-vulkan-probe".as_ptr(),
            application_version: 1,
            p_engine_name: c"siphon".as_ptr(),
            engine_version: 1,
            api_version,
        };
        let (flags, ext_count, ext_ptr) = if has_portability {
            (
                VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR,
                1u32,
                &raw const portability_ext,
            )
        } else {
            (0u32, 0u32, ptr::null())
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags,
            p_application_info: &raw const app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: ext_count,
            pp_enabled_extension_names: ext_ptr,
        };
        let res =
            unsafe { create_instance(&raw const create_info, ptr::null(), &raw mut raw_instance) };
        if res == VK_SUCCESS && !raw_instance.is_null() {
            break;
        }
        raw_instance = ptr::null_mut();
    }

    let instance_nn = NonNull::new(raw_instance)?;
    let destroy = unsafe {
        load_instance_fn::<PfnVkDestroyInstance>(
            get_proc,
            instance_nn.as_ptr(),
            c"vkDestroyInstance",
        )
    }?;
    Some(InstanceGuard {
        instance: instance_nn,
        destroy,
    })
}

unsafe fn inspect_physical_device(
    idx: usize,
    phys: VkPhysicalDevice,
    loaded_lib_name: &str,
    get_props: PfnVkGetPhysicalDeviceProperties,
    enum_dev_ext: Option<PfnVkEnumerateDeviceExtensionProperties>,
) -> VulkanDeviceInfo {
    let mut props = VkPhysicalDevicePropertiesBuf {
        api_version: 0,
        driver_version: 0,
        vendor_id: 0,
        device_id: 0,
        device_type: 0,
        device_name: [0; 256],
        pipeline_cache_uuid: [0; 16],
        _limits_and_sparse_pad: [0; 1024],
    };
    unsafe { get_props(phys, &raw mut props) };

    let mut supports_cooperative_matrix = false;
    let mut supports_float16_int8 = false;
    let mut supports_8bit_storage = false;
    let mut supports_subgroup_size_control = false;

    if let Some(enum_ext_fn) = enum_dev_ext {
        let mut ext_count = 0u32;
        if unsafe { enum_ext_fn(phys, ptr::null(), &raw mut ext_count, ptr::null_mut()) }
            == VK_SUCCESS
            && ext_count > 0
        {
            let mut exts = vec![
                VkExtensionProperties {
                    extension_name: [0; 256],
                    spec_version: 0,
                };
                ext_count as usize
            ];
            let ext_res =
                unsafe { enum_ext_fn(phys, ptr::null(), &raw mut ext_count, exts.as_mut_ptr()) };
            if ext_res == VK_SUCCESS || ext_res == VK_INCOMPLETE {
                for ext in &exts[..ext_count as usize] {
                    match c_char_buf_to_string(&ext.extension_name).as_str() {
                        "VK_KHR_cooperative_matrix" => supports_cooperative_matrix = true,
                        "VK_KHR_shader_float16_int8" => supports_float16_int8 = true,
                        "VK_KHR_8bit_storage" => supports_8bit_storage = true,
                        "VK_EXT_subgroup_size_control" => supports_subgroup_size_control = true,
                        _ => {}
                    }
                }
            }
        }
    }

    let device_name = c_char_buf_to_string(&props.device_name);
    let vendor = VulkanVendor::classify(props.vendor_id, &device_name);
    VulkanDeviceInfo {
        device_index: idx,
        device_name,
        vendor,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type: VulkanDeviceType::from_vk(props.device_type),
        api_version: format_api_version(props.api_version),
        api_version_raw: props.api_version,
        driver_version: props.driver_version,
        loaded_library: loaded_lib_name.to_owned(),
        supports_cooperative_matrix,
        supports_float16_int8,
        supports_8bit_storage,
        supports_subgroup_size_control,
        recommended_subgroup_size: vendor.recommended_subgroup_size(),
    }
}

/// Loads the platform Vulkan ICD loader once per process and keeps it resident.
///
/// Unloading `libvulkan.so.1` via `dlclose` while vendor ICDs (NVIDIA / Mesa RADV / MoltenVK)
/// hold thread-local state or concurrent threads hold Vulkan instances can SIGSEGV; keeping a
/// single `OnceLock` handle avoids repeated `dlopen`/`dlclose` churn and is thread-safe.
pub(crate) fn load_vulkan_library() -> Option<(&'static Library, &'static str)> {
    static VULKAN_LIB: OnceLock<Option<(Library, &'static str)>> = OnceLock::new();
    VULKAN_LIB
        .get_or_init(|| {
            for &candidate in vulkan_icd_candidates() {
                // SAFETY: `Library::new` probes well-known platform Vulkan ICD library names via `dlopen`.
                if let Ok(lib) = unsafe { Library::new(candidate) } {
                    return Some((lib, candidate));
                }
            }
            None
        })
        .as_ref()
        .map(|(lib, name)| (lib, *name))
}

/// Serializes Vulkan loader instance/ICD lifecycle calls (`vkCreateInstance` /
/// `vkDestroyInstance` / `vkEnumeratePhysicalDevices`), which are not thread-safe across
/// mixed NVIDIA + Mesa RADV ICDs in `libvulkan.so.1`.
pub(crate) fn vulkan_lifecycle_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Probes all Vulkan physical devices exposed by the host's Vulkan ICD loader via `dlopen`.
///
/// Returns `Ok(Vec::new())` cleanly when no Vulkan ICD library or physical device is present.
pub fn probe_vulkan_devices() -> Result<Vec<VulkanDeviceInfo>> {
    let _guard = vulkan_lifecycle_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some((lib, loaded_lib_name)) = load_vulkan_library() else {
        return Ok(Vec::new());
    };

    // SAFETY: `vkGetInstanceProcAddr` is the standard Vulkan loader bootstrap symbol.
    let Ok(get_proc_sym): Result<Symbol<'_, PfnVkGetInstanceProcAddr>, _> =
        (unsafe { lib.get(b"vkGetInstanceProcAddr\0") })
    else {
        return Ok(Vec::new());
    };
    let get_proc = *get_proc_sym;

    // SAFETY: `get_proc` was loaded from the Vulkan ICD loader above.
    let Some(instance_guard) = (unsafe { create_probe_instance(get_proc) }) else {
        return Ok(Vec::new());
    };
    let inst = instance_guard.instance.as_ptr();

    let Some(enum_phys) = (unsafe {
        load_instance_fn::<PfnVkEnumeratePhysicalDevices>(
            get_proc,
            inst,
            c"vkEnumeratePhysicalDevices",
        )
    }) else {
        return Ok(Vec::new());
    };
    let Some(get_props) = (unsafe {
        load_instance_fn::<PfnVkGetPhysicalDeviceProperties>(
            get_proc,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }) else {
        return Ok(Vec::new());
    };
    let enum_dev_ext = unsafe {
        load_instance_fn::<PfnVkEnumerateDeviceExtensionProperties>(
            get_proc,
            inst,
            c"vkEnumerateDeviceExtensionProperties",
        )
    };

    let mut dev_count = 0u32;
    let res = unsafe { enum_phys(inst, &raw mut dev_count, ptr::null_mut()) };
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) || dev_count == 0 {
        return Ok(Vec::new());
    }

    let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
    let res = unsafe { enum_phys(inst, &raw mut dev_count, phys_devs.as_mut_ptr()) };
    if res != VK_SUCCESS && res != VK_INCOMPLETE {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(dev_count as usize);
    for (idx, &phys) in phys_devs[..dev_count as usize].iter().enumerate() {
        if !phys.is_null() {
            out.push(unsafe {
                inspect_physical_device(idx, phys, loaded_lib_name, get_props, enum_dev_ext)
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendor_classification_and_subgroup_defaults() {
        assert_eq!(
            VulkanVendor::classify(0x8086, "Intel(R) Arc(tm) B580"),
            VulkanVendor::Intel
        );
        assert_eq!(VulkanVendor::Intel.recommended_subgroup_size(), 16);
        assert_eq!(
            VulkanVendor::classify(0x1002, "AMD Radeon RX 9070 XT"),
            VulkanVendor::Amd
        );
        assert_eq!(VulkanVendor::Amd.recommended_subgroup_size(), 32);
        assert_eq!(
            VulkanVendor::classify(0x10DE, "NVIDIA GeForce RTX 5090"),
            VulkanVendor::Nvidia
        );
        assert_eq!(
            VulkanVendor::classify(0x106B, "Apple M4 Max"),
            VulkanVendor::AppleMoltenVk
        );
        assert_eq!(
            VulkanVendor::classify(0x9999, "MoltenVK Apple M3"),
            VulkanVendor::AppleMoltenVk
        );
    }

    #[test]
    fn probe_vulkan_devices_never_panics() {
        let devices = probe_vulkan_devices().expect("probe must not fail when Vulkan is absent");
        let json = serde_json::to_string_pretty(&devices).expect("VulkanDeviceInfo serializes");
        println!(
            "[siphon-vulkan probe] found {} device(s):\n{json}",
            devices.len()
        );
    }
}
