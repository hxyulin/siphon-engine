//! Zero-dependency `dlopen` Vulkan 1.3/1.4 compute command-buffer runner.
//!
//! Dynamically loads `libvulkan.so.1` / `libMoltenVK.dylib` via `libloading` and dispatches
//! compiled SPIR-V compute shaders (both Siphon's built-in GLSL 4.60 kernels and
//! Laminar-compiled `.spv` shaders) on NVIDIA, AMD (RADV), Intel (ANV/Xe), and MoltenVK GPUs
//! without linking against a Vulkan SDK at build time.

use std::{
    ffi::{CStr, c_char, c_void},
    ptr::{self, NonNull},
};

use anyhow::{Context as _, Result, bail, ensure};
use libloading::Symbol;

use crate::{
    glsl::SPIRV_MAGIC,
    probe::{VulkanDeviceInfo, load_vulkan_library, probe_vulkan_devices, vulkan_lifecycle_lock},
};

// -- Minimal Vulkan 1.3 C ABI declarations --

type VkResult = i32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkPipelineCache = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkFence = u64;
type PfnVkVoidFunction = Option<unsafe extern "system" fn()>;

const VK_SUCCESS: VkResult = 0;
const VK_INCOMPLETE: VkResult = 5;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1_000_082_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1_000_083_000;

const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: u32 = 0x0000_0001;
const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;
const VK_COMMAND_POOL_CREATE_TRANSIENT_BIT: u32 = 0x0000_0001;
const VK_WHOLE_SIZE: u64 = u64::MAX;

const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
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

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkPhysicalDevice16BitStorageFeatures {
    s_type: u32,
    p_next: *mut c_void,
    storage_buffer_16bit_access: u32,
    uniform_and_storage_buffer_16bit_access: u32,
    storage_push_constant_16: u32,
    storage_input_output_16: u32,
}

#[repr(C)]
struct VkPhysicalDeviceShaderFloat16Int8Features {
    s_type: u32,
    p_next: *mut c_void,
    shader_float16: u32,
    shader_int8: u32,
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *mut c_void,
    features: [u32; 55],
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
#[expect(
    clippy::struct_field_names,
    reason = "Mirrors exact Vulkan C ABI VkPhysicalDeviceMemoryProperties field names"
)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    descriptor_type: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const u64,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

// -- Function pointer types --

type PfnVkGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> PfnVkVoidFunction;
type PfnVkGetDeviceProcAddr =
    unsafe extern "system" fn(VkDevice, *const c_char) -> PfnVkVoidFunction;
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
type PfnVkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PfnVkGetPhysicalDeviceMemoryProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PfnVkGetPhysicalDeviceFeatures2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
type PfnVkCreateDevice = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
type PfnVkDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
type PfnVkGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
type PfnVkCreateBuffer = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type PfnVkDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
type PfnVkGetBufferMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PfnVkAllocateMemory = unsafe extern "system" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type PfnVkFreeMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnVkBindBufferMemory =
    unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> VkResult;
type PfnVkMapMemory = unsafe extern "system" fn(
    VkDevice,
    VkDeviceMemory,
    u64,
    u64,
    u32,
    *mut *mut c_void,
) -> VkResult;
type PfnVkUnmapMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
type PfnVkCreateShaderModule = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type PfnVkDestroyShaderModule = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
type PfnVkCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type PfnVkDestroyDescriptorSetLayout =
    unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type PfnVkCreatePipelineLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type PfnVkDestroyPipelineLayout =
    unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
type PfnVkCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type PfnVkDestroyPipeline = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
type PfnVkCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type PfnVkDestroyDescriptorPool =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
type PfnVkAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type PfnVkUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PfnVkCreateCommandPool = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type PfnVkDestroyCommandPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
type PfnVkAllocateCommandBuffers = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type PfnVkFreeCommandBuffers =
    unsafe extern "system" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
type PfnVkBeginCommandBuffer =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PfnVkEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
type PfnVkCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
type PfnVkCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type PfnVkCmdPushConstants =
    unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void);
type PfnVkCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
type PfnVkQueueSubmit =
    unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type PfnVkQueueWaitIdle = unsafe extern "system" fn(VkQueue) -> VkResult;

unsafe fn load_instance_fn<T: Copy>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &CStr,
) -> Result<T> {
    // SAFETY: Caller passes a valid `vkGetInstanceProcAddr` and matching `extern "system" fn` type `T`.
    let raw = unsafe { get_proc(instance, name.as_ptr()) }
        .with_context(|| format!("missing Vulkan instance function {name:?}"))?;
    let raw_ptr: unsafe extern "system" fn() = raw;
    // SAFETY: `T` is a Vulkan `extern "system" fn` pointer of identical size to `raw_ptr`.
    Ok(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&raw_ptr) })
}

unsafe fn load_device_fn<T: Copy>(
    get_dev_proc: PfnVkGetDeviceProcAddr,
    device: VkDevice,
    name: &CStr,
) -> Result<T> {
    // SAFETY: Caller passes a valid `vkGetDeviceProcAddr` and matching `extern "system" fn` type `T`.
    let raw = unsafe { get_dev_proc(device, name.as_ptr()) }
        .with_context(|| format!("missing Vulkan device function {name:?}"))?;
    let raw_ptr: unsafe extern "system" fn() = raw;
    // SAFETY: `T` is a Vulkan `extern "system" fn` pointer of identical size to `raw_ptr`.
    Ok(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&raw_ptr) })
}

fn c_char_buf_to_string(buf: &[c_char]) -> String {
    let nul = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..nul]
        .iter()
        .map(|&c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn check_vk(res: VkResult, op: &str) -> Result<()> {
    ensure!(
        res == VK_SUCCESS,
        "Vulkan call {op} failed with VkResult={res}"
    );
    Ok(())
}

/// Device-level Vulkan compute function table.
struct DeviceFns {
    destroy_device: PfnVkDestroyDevice,
    create_buffer: PfnVkCreateBuffer,
    destroy_buffer: PfnVkDestroyBuffer,
    get_buffer_memory_requirements: PfnVkGetBufferMemoryRequirements,
    allocate_memory: PfnVkAllocateMemory,
    free_memory: PfnVkFreeMemory,
    bind_buffer_memory: PfnVkBindBufferMemory,
    map_memory: PfnVkMapMemory,
    unmap_memory: PfnVkUnmapMemory,
    create_shader_module: PfnVkCreateShaderModule,
    destroy_shader_module: PfnVkDestroyShaderModule,
    create_descriptor_set_layout: PfnVkCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: PfnVkDestroyDescriptorSetLayout,
    create_pipeline_layout: PfnVkCreatePipelineLayout,
    destroy_pipeline_layout: PfnVkDestroyPipelineLayout,
    create_compute_pipelines: PfnVkCreateComputePipelines,
    destroy_pipeline: PfnVkDestroyPipeline,
    create_descriptor_pool: PfnVkCreateDescriptorPool,
    destroy_descriptor_pool: PfnVkDestroyDescriptorPool,
    allocate_descriptor_sets: PfnVkAllocateDescriptorSets,
    update_descriptor_sets: PfnVkUpdateDescriptorSets,
    destroy_command_pool: PfnVkDestroyCommandPool,
    allocate_command_buffers: PfnVkAllocateCommandBuffers,
    free_command_buffers: PfnVkFreeCommandBuffers,
    begin_command_buffer: PfnVkBeginCommandBuffer,
    end_command_buffer: PfnVkEndCommandBuffer,
    cmd_bind_pipeline: PfnVkCmdBindPipeline,
    cmd_bind_descriptor_sets: PfnVkCmdBindDescriptorSets,
    cmd_push_constants: PfnVkCmdPushConstants,
    cmd_dispatch: PfnVkCmdDispatch,
    queue_submit: PfnVkQueueSubmit,
    queue_wait_idle: PfnVkQueueWaitIdle,
}

/// A single SSBO binding passed to [`VulkanComputeContext::dispatch_spirv`].
pub enum StorageBufferArg<'a> {
    /// Read-only storage buffer uploaded to the GPU prior to dispatch.
    ReadOnly(&'a [u8]),
    /// Read-write (or write-only) storage buffer uploaded prior to dispatch and read back afterward.
    ReadWrite(&'a mut [u8]),
}

impl StorageBufferArg<'_> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::ReadOnly(b) => b,
            Self::ReadWrite(b) => b,
        }
    }

    fn as_bytes_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::ReadOnly(_) => None,
            Self::ReadWrite(b) => Some(b),
        }
    }
}

/// Live zero-dependency Vulkan 1.3/1.4 compute execution context for one physical device.
pub struct VulkanComputeContext {
    device_info: VulkanDeviceInfo,
    command_pool: VkCommandPool,
    queue: VkQueue,
    device: NonNull<c_void>,
    instance: NonNull<c_void>,
    destroy_instance: PfnVkDestroyInstance,
    fns: DeviceFns,
    mem_props: VkPhysicalDeviceMemoryProperties,
    supports_fp16_storage: bool,
}

impl Drop for VulkanComputeContext {
    fn drop(&mut self) {
        let _guard = vulkan_lifecycle_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: All handles belong to this context and are destroyed in reverse creation order
        // while the process-wide Vulkan loader library remains loaded.
        unsafe {
            let _ = (self.fns.queue_wait_idle)(self.queue);
            if self.command_pool != 0 {
                (self.fns.destroy_command_pool)(
                    self.device.as_ptr(),
                    self.command_pool,
                    ptr::null(),
                );
            }
            (self.fns.destroy_device)(self.device.as_ptr(), ptr::null());
            (self.destroy_instance)(self.instance.as_ptr(), ptr::null());
        }
    }
}

#[derive(Clone, Copy)]
struct BufferAlloc {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    byte_len: usize,
}

impl VulkanComputeContext {
    /// Initializes a live Vulkan 1.3/1.4 compute device and queue for `device_index`.
    #[expect(
        clippy::too_many_lines,
        reason = "Vulkan instance, physical device, feature negotiation, logical device, and queue setup"
    )]
    pub fn new(device_index: usize) -> Result<Self> {
        let probed = probe_vulkan_devices()?;
        let device_info = probed
            .into_iter()
            .find(|d| d.device_index == device_index)
            .with_context(|| {
                format!(
                    "VulkanComputeContext: physical device index {device_index} not found on {}/{}",
                    std::env::consts::OS,
                    std::env::consts::ARCH
                )
            })?;

        let (lib, _loaded_name) =
            load_vulkan_library().context("failed to dlopen Vulkan ICD loader library")?;
        let _lifecycle_guard = vulkan_lifecycle_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // SAFETY: `vkGetInstanceProcAddr` is the standard Vulkan bootstrap symbol.
        let get_proc: PfnVkGetInstanceProcAddr = unsafe {
            let sym: Symbol<'_, PfnVkGetInstanceProcAddr> = lib
                .get(b"vkGetInstanceProcAddr\0")
                .context("Vulkan loader missing vkGetInstanceProcAddr")?;
            *sym
        };

        let create_instance: PfnVkCreateInstance =
            unsafe { load_instance_fn(get_proc, ptr::null_mut(), c"vkCreateInstance") }?;
        let has_portability = unsafe { supports_portability(get_proc) };
        let portability_ext = c"VK_KHR_portability_enumeration".as_ptr();

        let mut raw_instance: VkInstance = ptr::null_mut();
        for api_version in [
            vk_make_api_version(0, 1, 3, 0),
            vk_make_api_version(0, 1, 2, 0),
            vk_make_api_version(0, 1, 1, 0),
        ] {
            let app_info = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: ptr::null(),
                p_application_name: c"siphon-vulkan-compute".as_ptr(),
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
            let inst_ci = VkInstanceCreateInfo {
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
                unsafe { create_instance(&raw const inst_ci, ptr::null(), &raw mut raw_instance) };
            if res == VK_SUCCESS && !raw_instance.is_null() {
                break;
            }
            raw_instance = ptr::null_mut();
        }
        let instance =
            NonNull::new(raw_instance).context("vkCreateInstance failed for Vulkan 1.1..1.3")?;
        let destroy_instance: PfnVkDestroyInstance =
            unsafe { load_instance_fn(get_proc, instance.as_ptr(), c"vkDestroyInstance") }?;

        // Enumerate physical devices and pick `device_index`.
        let enum_phys: PfnVkEnumeratePhysicalDevices = unsafe {
            load_instance_fn(get_proc, instance.as_ptr(), c"vkEnumeratePhysicalDevices")
        }?;
        let mut dev_count = 0u32;
        let res = unsafe { enum_phys(instance.as_ptr(), &raw mut dev_count, ptr::null_mut()) };
        if (res != VK_SUCCESS && res != VK_INCOMPLETE) || dev_count == 0 {
            unsafe { destroy_instance(instance.as_ptr(), ptr::null()) };
            bail!("vkEnumeratePhysicalDevices returned no devices (VkResult={res})");
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        let res = unsafe {
            enum_phys(
                instance.as_ptr(),
                &raw mut dev_count,
                phys_devs.as_mut_ptr(),
            )
        };
        if (res != VK_SUCCESS && res != VK_INCOMPLETE) || device_index >= dev_count as usize {
            unsafe { destroy_instance(instance.as_ptr(), ptr::null()) };
            bail!("physical device index {device_index} out of range (count={dev_count})");
        }
        let phys = phys_devs[device_index];

        // Find a compute-capable queue family.
        let get_qf: PfnVkGetPhysicalDeviceQueueFamilyProperties = unsafe {
            load_instance_fn(
                get_proc,
                instance.as_ptr(),
                c"vkGetPhysicalDeviceQueueFamilyProperties",
            )
        }?;
        let mut qf_count = 0u32;
        unsafe { get_qf(phys, &raw mut qf_count, ptr::null_mut()) };
        let mut qfs = vec![
            VkQueueFamilyProperties {
                queue_flags: 0,
                queue_count: 0,
                timestamp_valid_bits: 0,
                min_image_transfer_granularity: [0; 3],
            };
            qf_count as usize
        ];
        unsafe { get_qf(phys, &raw mut qf_count, qfs.as_mut_ptr()) };
        let Some(queue_family_index) = qfs
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            .map(|(i, _)| u32::try_from(i).unwrap_or(0))
        else {
            unsafe { destroy_instance(instance.as_ptr(), ptr::null()) };
            bail!(
                "Vulkan device {} has no compute-capable queue family",
                device_info.device_name
            );
        };

        // Query memory properties.
        let get_mem_props: PfnVkGetPhysicalDeviceMemoryProperties = unsafe {
            load_instance_fn(
                get_proc,
                instance.as_ptr(),
                c"vkGetPhysicalDeviceMemoryProperties",
            )
        }?;
        let mut mem_props = VkPhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [VkMemoryType::default(); 32],
            memory_heap_count: 0,
            memory_heaps: [VkMemoryHeap::default(); 16],
        };
        unsafe { get_mem_props(phys, &raw mut mem_props) };

        // Probe optional FP16 + 16-bit storage features (needed for Laminar's FP16 shaders).
        let mut feat_16bit = VkPhysicalDevice16BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer_16bit_access: 0,
            uniform_and_storage_buffer_16bit_access: 0,
            storage_push_constant_16: 0,
            storage_input_output_16: 0,
        };
        let mut feat_f16i8 = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: (&raw mut feat_16bit).cast(),
            shader_float16: 0,
            shader_int8: 0,
        };
        if let Ok(get_feat2) = unsafe {
            load_instance_fn::<PfnVkGetPhysicalDeviceFeatures2>(
                get_proc,
                instance.as_ptr(),
                c"vkGetPhysicalDeviceFeatures2",
            )
        } {
            let mut feats2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: (&raw mut feat_f16i8).cast(),
                features: [0; 55],
            };
            unsafe { get_feat2(phys, &raw mut feats2) };
        }
        let supports_fp16_storage =
            feat_f16i8.shader_float16 != 0 && feat_16bit.storage_buffer_16bit_access != 0;

        let mut enable_16bit = VkPhysicalDevice16BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer_16bit_access: u32::from(supports_fp16_storage),
            uniform_and_storage_buffer_16bit_access: 0,
            storage_push_constant_16: 0,
            storage_input_output_16: 0,
        };
        let enable_f16i8 = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: (&raw mut enable_16bit).cast(),
            shader_float16: u32::from(supports_fp16_storage),
            shader_int8: u32::from(feat_f16i8.shader_int8 != 0),
        };
        let dev_p_next = if supports_fp16_storage {
            (&raw const enable_f16i8).cast()
        } else {
            ptr::null()
        };

        let priority = 1.0_f32;
        let queue_ci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index,
            queue_count: 1,
            p_queue_priorities: &raw const priority,
        };
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: dev_p_next,
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &raw const queue_ci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };

        let create_device: PfnVkCreateDevice =
            unsafe { load_instance_fn(get_proc, instance.as_ptr(), c"vkCreateDevice") }?;
        let mut raw_device: VkDevice = ptr::null_mut();
        let res =
            unsafe { create_device(phys, &raw const dev_ci, ptr::null(), &raw mut raw_device) };
        if res != VK_SUCCESS || raw_device.is_null() {
            unsafe { destroy_instance(instance.as_ptr(), ptr::null()) };
            bail!(
                "vkCreateDevice failed on {} (VkResult={res})",
                device_info.device_name
            );
        }
        let device = NonNull::new(raw_device).context("vkCreateDevice returned null handle")?;

        let get_dev_proc: PfnVkGetDeviceProcAddr =
            unsafe { load_instance_fn(get_proc, instance.as_ptr(), c"vkGetDeviceProcAddr") }?;
        let get_device_queue: PfnVkGetDeviceQueue =
            unsafe { load_device_fn(get_dev_proc, device.as_ptr(), c"vkGetDeviceQueue") }?;
        let create_command_pool: PfnVkCreateCommandPool =
            unsafe { load_device_fn(get_dev_proc, device.as_ptr(), c"vkCreateCommandPool") }?;

        let fns = unsafe {
            DeviceFns {
                destroy_device: load_device_fn(get_dev_proc, device.as_ptr(), c"vkDestroyDevice")?,
                create_buffer: load_device_fn(get_dev_proc, device.as_ptr(), c"vkCreateBuffer")?,
                destroy_buffer: load_device_fn(get_dev_proc, device.as_ptr(), c"vkDestroyBuffer")?,
                get_buffer_memory_requirements: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkGetBufferMemoryRequirements",
                )?,
                allocate_memory: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkAllocateMemory",
                )?,
                free_memory: load_device_fn(get_dev_proc, device.as_ptr(), c"vkFreeMemory")?,
                bind_buffer_memory: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkBindBufferMemory",
                )?,
                map_memory: load_device_fn(get_dev_proc, device.as_ptr(), c"vkMapMemory")?,
                unmap_memory: load_device_fn(get_dev_proc, device.as_ptr(), c"vkUnmapMemory")?,
                create_shader_module: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCreateShaderModule",
                )?,
                destroy_shader_module: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkDestroyShaderModule",
                )?,
                create_descriptor_set_layout: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCreateDescriptorSetLayout",
                )?,
                destroy_descriptor_set_layout: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkDestroyDescriptorSetLayout",
                )?,
                create_pipeline_layout: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCreatePipelineLayout",
                )?,
                destroy_pipeline_layout: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkDestroyPipelineLayout",
                )?,
                create_compute_pipelines: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCreateComputePipelines",
                )?,
                destroy_pipeline: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkDestroyPipeline",
                )?,
                create_descriptor_pool: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCreateDescriptorPool",
                )?,
                destroy_descriptor_pool: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkDestroyDescriptorPool",
                )?,
                allocate_descriptor_sets: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkAllocateDescriptorSets",
                )?,
                update_descriptor_sets: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkUpdateDescriptorSets",
                )?,
                destroy_command_pool: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkDestroyCommandPool",
                )?,
                allocate_command_buffers: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkAllocateCommandBuffers",
                )?,
                free_command_buffers: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkFreeCommandBuffers",
                )?,
                begin_command_buffer: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkBeginCommandBuffer",
                )?,
                end_command_buffer: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkEndCommandBuffer",
                )?,
                cmd_bind_pipeline: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCmdBindPipeline",
                )?,
                cmd_bind_descriptor_sets: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCmdBindDescriptorSets",
                )?,
                cmd_push_constants: load_device_fn(
                    get_dev_proc,
                    device.as_ptr(),
                    c"vkCmdPushConstants",
                )?,
                cmd_dispatch: load_device_fn(get_dev_proc, device.as_ptr(), c"vkCmdDispatch")?,
                queue_submit: load_device_fn(get_dev_proc, device.as_ptr(), c"vkQueueSubmit")?,
                queue_wait_idle: load_device_fn(get_dev_proc, device.as_ptr(), c"vkQueueWaitIdle")?,
            }
        };

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { get_device_queue(device.as_ptr(), queue_family_index, 0, &raw mut queue) };

        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            queue_family_index,
        };
        let mut command_pool: VkCommandPool = 0;
        let cp_res = unsafe {
            create_command_pool(
                device.as_ptr(),
                &raw const cp_ci,
                ptr::null(),
                &raw mut command_pool,
            )
        };
        if cp_res != VK_SUCCESS {
            unsafe {
                (fns.destroy_device)(device.as_ptr(), ptr::null());
                destroy_instance(instance.as_ptr(), ptr::null());
            }
            bail!("vkCreateCommandPool failed (VkResult={cp_res})");
        }

        Ok(Self {
            device_info,
            command_pool,
            queue,
            device,
            instance,
            destroy_instance,
            fns,
            mem_props,
            supports_fp16_storage,
        })
    }

    /// Metadata of the physical device backing this compute context.
    #[must_use]
    pub const fn device_info(&self) -> &VulkanDeviceInfo {
        &self.device_info
    }

    /// Whether 16-bit FP16 arithmetic and `storageBuffer16BitAccess` were negotiated.
    #[must_use]
    pub const fn supports_fp16_storage(&self) -> bool {
        self.supports_fp16_storage
    }

    fn find_host_coherent_memory_type(&self, type_bits: u32) -> Result<u32> {
        let desired = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for i in 0..self.mem_props.memory_type_count.min(32) {
            if (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memory_types[i as usize].property_flags & desired) == desired
            {
                return Ok(i);
            }
        }
        bail!("no HOST_VISIBLE | HOST_COHERENT memory type matching bits 0x{type_bits:x}");
    }

    fn alloc_host_storage_buffer(&self, init_bytes: &[u8]) -> Result<BufferAlloc> {
        let alloc_len = init_bytes.len().max(16);
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_len as u64,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        check_vk(
            unsafe {
                (self.fns.create_buffer)(
                    self.device.as_ptr(),
                    &raw const buf_ci,
                    ptr::null(),
                    &raw mut buffer,
                )
            },
            "vkCreateBuffer",
        )?;

        let mut req = VkMemoryRequirements::default();
        unsafe {
            (self.fns.get_buffer_memory_requirements)(self.device.as_ptr(), buffer, &raw mut req);
        }
        let mem_idx = match self.find_host_coherent_memory_type(req.memory_type_bits) {
            Ok(i) => i,
            Err(e) => {
                unsafe { (self.fns.destroy_buffer)(self.device.as_ptr(), buffer, ptr::null()) };
                return Err(e);
            }
        };

        let alloc_ci = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        if let Err(e) = check_vk(
            unsafe {
                (self.fns.allocate_memory)(
                    self.device.as_ptr(),
                    &raw const alloc_ci,
                    ptr::null(),
                    &raw mut memory,
                )
            },
            "vkAllocateMemory",
        ) {
            unsafe { (self.fns.destroy_buffer)(self.device.as_ptr(), buffer, ptr::null()) };
            return Err(e);
        }

        if let Err(e) = check_vk(
            unsafe { (self.fns.bind_buffer_memory)(self.device.as_ptr(), buffer, memory, 0) },
            "vkBindBufferMemory",
        ) {
            unsafe {
                (self.fns.free_memory)(self.device.as_ptr(), memory, ptr::null());
                (self.fns.destroy_buffer)(self.device.as_ptr(), buffer, ptr::null());
            }
            return Err(e);
        }

        if !init_bytes.is_empty() {
            let mut mapped: *mut c_void = ptr::null_mut();
            check_vk(
                unsafe {
                    (self.fns.map_memory)(
                        self.device.as_ptr(),
                        memory,
                        0,
                        VK_WHOLE_SIZE,
                        0,
                        &raw mut mapped,
                    )
                },
                "vkMapMemory (upload)",
            )?;
            unsafe {
                ptr::copy_nonoverlapping(
                    init_bytes.as_ptr(),
                    mapped.cast::<u8>(),
                    init_bytes.len(),
                );
                (self.fns.unmap_memory)(self.device.as_ptr(), memory);
            }
        }

        Ok(BufferAlloc {
            buffer,
            memory,
            byte_len: init_bytes.len(),
        })
    }

    fn free_buffer(&self, alloc: BufferAlloc) {
        unsafe {
            (self.fns.destroy_buffer)(self.device.as_ptr(), alloc.buffer, ptr::null());
            (self.fns.free_memory)(self.device.as_ptr(), alloc.memory, ptr::null());
        }
    }

    /// Dispatches a compiled SPIR-V compute shader (`main` entrypoint) on this Vulkan GPU.
    ///
    /// - `spirv_bytes`: raw SPIR-V bytecode (length divisible by 4, little-endian magic `0x07230203`).
    /// - `buffers`: SSBO bindings `0..buffers.len()` in descriptor set 0.
    /// - `push_constants`: raw push-constant bytes (empty if the shader uses no push constants).
    /// - `workgroups`: `[x, y, z]` dispatch grid dimensions.
    #[expect(
        clippy::too_many_lines,
        reason = "Self-contained Vulkan compute dispatch lifecycle with deterministic cleanup"
    )]
    pub fn dispatch_spirv(
        &self,
        spirv_bytes: &[u8],
        buffers: &mut [StorageBufferArg<'_>],
        push_constants: &[u8],
        workgroups: [u32; 3],
    ) -> Result<()> {
        ensure!(
            spirv_bytes.len() >= 20 && spirv_bytes.len().is_multiple_of(4),
            "invalid SPIR-V byte length {}",
            spirv_bytes.len()
        );
        let words: Vec<u32> = spirv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        ensure!(
            words[0] == SPIRV_MAGIC,
            "invalid SPIR-V magic 0x{:08x} (expected 0x{SPIRV_MAGIC:08x})",
            words[0]
        );
        ensure!(
            !buffers.is_empty(),
            "dispatch_spirv requires at least one SSBO binding"
        );

        // 1. Allocate and upload host-coherent SSBOs.
        let mut allocs = Vec::with_capacity(buffers.len());
        for arg in buffers.iter() {
            match self.alloc_host_storage_buffer(arg.as_bytes()) {
                Ok(a) => allocs.push(a),
                Err(e) => {
                    for a in allocs {
                        self.free_buffer(a);
                    }
                    return Err(e);
                }
            }
        }

        let dev = self.device.as_ptr();
        let mut shader_module: VkShaderModule = 0;
        let mut dsl: VkDescriptorSetLayout = 0;
        let mut pipeline_layout: VkPipelineLayout = 0;
        let mut pipeline: VkPipeline = 0;
        let mut desc_pool: VkDescriptorPool = 0;
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();

        let run_result: Result<()> = (|| {
            // 2. Shader module.
            let sm_ci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: spirv_bytes.len(),
                p_code: words.as_ptr(),
            };
            check_vk(
                unsafe {
                    (self.fns.create_shader_module)(
                        dev,
                        &raw const sm_ci,
                        ptr::null(),
                        &raw mut shader_module,
                    )
                },
                "vkCreateShaderModule",
            )?;

            // 3. Descriptor set layout (set 0, bindings 0..N as STORAGE_BUFFER).
            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..allocs.len())
                .map(|idx| VkDescriptorSetLayoutBinding {
                    binding: u32::try_from(idx).unwrap_or(0),
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                })
                .collect();
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: u32::try_from(bindings.len()).unwrap_or(0),
                p_bindings: bindings.as_ptr(),
            };
            check_vk(
                unsafe {
                    (self.fns.create_descriptor_set_layout)(
                        dev,
                        &raw const dsl_ci,
                        ptr::null(),
                        &raw mut dsl,
                    )
                },
                "vkCreateDescriptorSetLayout",
            )?;

            // 4. Pipeline layout (with optional push constants).
            let pc_range = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: u32::try_from(push_constants.len()).unwrap_or(0),
            };
            let (pc_count, pc_ptr) = if push_constants.is_empty() {
                (0u32, ptr::null())
            } else {
                (1u32, &raw const pc_range)
            };
            let pl_ci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &raw const dsl,
                push_constant_range_count: pc_count,
                p_push_constant_ranges: pc_ptr,
            };
            check_vk(
                unsafe {
                    (self.fns.create_pipeline_layout)(
                        dev,
                        &raw const pl_ci,
                        ptr::null(),
                        &raw mut pipeline_layout,
                    )
                },
                "vkCreatePipelineLayout",
            )?;

            // 5. Compute pipeline.
            let cp_ci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: shader_module,
                    p_name: c"main".as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: pipeline_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            check_vk(
                unsafe {
                    (self.fns.create_compute_pipelines)(
                        dev,
                        0,
                        1,
                        &raw const cp_ci,
                        ptr::null(),
                        &raw mut pipeline,
                    )
                },
                "vkCreateComputePipelines",
            )?;

            // 6. Descriptor pool & descriptor set.
            let pool_size = VkDescriptorPoolSize {
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: u32::try_from(allocs.len()).unwrap_or(1),
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 1,
                p_pool_sizes: &raw const pool_size,
            };
            check_vk(
                unsafe {
                    (self.fns.create_descriptor_pool)(
                        dev,
                        &raw const dp_ci,
                        ptr::null(),
                        &raw mut desc_pool,
                    )
                },
                "vkCreateDescriptorPool",
            )?;

            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: &raw const dsl,
            };
            let mut desc_set: VkDescriptorSet = 0;
            check_vk(
                unsafe {
                    (self.fns.allocate_descriptor_sets)(dev, &raw const ds_ai, &raw mut desc_set)
                },
                "vkAllocateDescriptorSets",
            )?;

            let buf_infos: Vec<VkDescriptorBufferInfo> = allocs
                .iter()
                .map(|a| VkDescriptorBufferInfo {
                    buffer: a.buffer,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                })
                .collect();
            let writes: Vec<VkWriteDescriptorSet> = buf_infos
                .iter()
                .enumerate()
                .map(|(idx, bi)| VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: desc_set,
                    dst_binding: u32::try_from(idx).unwrap_or(0),
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: bi,
                    p_texel_buffer_view: ptr::null(),
                })
                .collect();
            unsafe {
                (self.fns.update_descriptor_sets)(
                    dev,
                    u32::try_from(writes.len()).unwrap_or(0),
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }

            // 7. Record and submit compute command buffer.
            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: self.command_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            check_vk(
                unsafe {
                    (self.fns.allocate_command_buffers)(dev, &raw const cb_ai, &raw mut cmd_buf)
                },
                "vkAllocateCommandBuffers",
            )?;
            let begin_info = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: ptr::null(),
            };
            check_vk(
                unsafe { (self.fns.begin_command_buffer)(cmd_buf, &raw const begin_info) },
                "vkBeginCommandBuffer",
            )?;
            unsafe {
                (self.fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                (self.fns.cmd_bind_descriptor_sets)(
                    cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline_layout,
                    0,
                    1,
                    &raw const desc_set,
                    0,
                    ptr::null(),
                );
                if !push_constants.is_empty() {
                    (self.fns.cmd_push_constants)(
                        cmd_buf,
                        pipeline_layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        u32::try_from(push_constants.len()).unwrap_or(0),
                        push_constants.as_ptr().cast(),
                    );
                }
                (self.fns.cmd_dispatch)(
                    cmd_buf,
                    workgroups[0].max(1),
                    workgroups[1].max(1),
                    workgroups[2].max(1),
                );
            }
            check_vk(
                unsafe { (self.fns.end_command_buffer)(cmd_buf) },
                "vkEndCommandBuffer",
            )?;

            let submit_info = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &raw const cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            check_vk(
                unsafe { (self.fns.queue_submit)(self.queue, 1, &raw const submit_info, 0) },
                "vkQueueSubmit",
            )?;
            check_vk(
                unsafe { (self.fns.queue_wait_idle)(self.queue) },
                "vkQueueWaitIdle",
            )?;

            // 8. Download ReadWrite buffers back to host slices.
            for (alloc, arg) in allocs.iter().zip(buffers.iter_mut()) {
                if let Some(dst) = arg.as_bytes_mut()
                    && alloc.byte_len > 0
                {
                    let mut mapped: *mut c_void = ptr::null_mut();
                    check_vk(
                        unsafe {
                            (self.fns.map_memory)(
                                dev,
                                alloc.memory,
                                0,
                                VK_WHOLE_SIZE,
                                0,
                                &raw mut mapped,
                            )
                        },
                        "vkMapMemory (readback)",
                    )?;
                    unsafe {
                        ptr::copy_nonoverlapping(
                            mapped.cast::<u8>(),
                            dst.as_mut_ptr(),
                            alloc.byte_len,
                        );
                        (self.fns.unmap_memory)(dev, alloc.memory);
                    }
                }
            }
            Ok(())
        })();

        // Deterministic resource cleanup regardless of success or error.
        unsafe {
            if !cmd_buf.is_null() {
                (self.fns.free_command_buffers)(dev, self.command_pool, 1, &raw const cmd_buf);
            }
            if desc_pool != 0 {
                (self.fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
            }
            if pipeline != 0 {
                (self.fns.destroy_pipeline)(dev, pipeline, ptr::null());
            }
            if pipeline_layout != 0 {
                (self.fns.destroy_pipeline_layout)(dev, pipeline_layout, ptr::null());
            }
            if dsl != 0 {
                (self.fns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
            }
            if shader_module != 0 {
                (self.fns.destroy_shader_module)(dev, shader_module, ptr::null());
            }
        }
        for a in allocs {
            self.free_buffer(a);
        }

        run_result
    }
}

unsafe fn supports_portability(get_proc: PfnVkGetInstanceProcAddr) -> bool {
    let Ok(enum_inst_ext) = (unsafe {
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

/// Converts a slice of `f32` values into raw little-endian bytes for Vulkan SSBO upload.
#[must_use]
pub fn f32_slice_to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Converts raw little-endian bytes read back from a Vulkan SSBO into `Vec<f32>`.
pub fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "byte slice len {} is not a multiple of 4",
        bytes.len()
    );
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::glsl::{ShaderKind, VulkanKernelConfig, compile_or_cache_shader};

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff).cast_signed() - 127 + 15;
        let mant = (bits >> 13) & 0x3ff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            let exp_u16 = u16::try_from(exp).unwrap_or(0);
            sign | (exp_u16 << 10) | (mant as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = (u32::from(h) & 0x8000) << 16;
        let exp = (u32::from(h) >> 10) & 0x1f;
        let mant = u32::from(h) & 0x3ff;
        let u = if exp == 0 {
            sign
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(u)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Live Vulkan compute test validating both Siphon RmsNorm and Laminar FP16 Q4 SPIR-V across all GPUs"
    )]
    fn live_vulkan_dispatch_rmsnorm_and_laminar_spirv_if_available() {
        let devices = probe_vulkan_devices().unwrap_or_default();
        if devices.is_empty() {
            println!("[siphon-vulkan compute] no Vulkan ICD on host; skipping live GPU dispatch");
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "siphon_vulkan_live_dispatch_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        for dev in &devices {
            let ctx = VulkanComputeContext::new(dev.device_index).unwrap();
            let cfg = VulkanKernelConfig::for_device(dev);
            let shader = compile_or_cache_shader(ShaderKind::RmsNorm, &cfg, Some(&tmp)).unwrap();
            let Some(spv) = shader.spirv_bytes.as_deref() else {
                println!(
                    "[siphon-vulkan compute] no glslc/glslangValidator for {}; skipping",
                    dev.device_name
                );
                continue;
            };

            // 1. Live GPU RMSNorm dispatch across 4 rows x hidden 64.
            let rows = 4usize;
            let hidden = 64usize;
            let eps = 1e-6_f32;
            let input_x: Vec<f32> = (0..rows * hidden)
                .map(|i| ((i as f32) * 0.13).sin() * 1.7)
                .collect();
            let weight: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32) * 0.01).collect();
            let x_bytes = f32_slice_to_bytes(&input_x);
            let w_bytes = f32_slice_to_bytes(&weight);
            let mut y_bytes = vec![0u8; rows * hidden * 4];

            let mut pc = Vec::with_capacity(12);
            pc.extend_from_slice(&(hidden as u32).to_le_bytes());
            pc.extend_from_slice(&eps.to_le_bytes());
            pc.extend_from_slice(&0u32.to_le_bytes());

            let mut args = [
                StorageBufferArg::ReadOnly(&x_bytes),
                StorageBufferArg::ReadOnly(&w_bytes),
                StorageBufferArg::ReadWrite(&mut y_bytes),
            ];
            ctx.dispatch_spirv(spv, &mut args, &pc, [rows as u32, 1, 1])
                .unwrap();

            let gpu_y = bytes_to_f32_vec(&y_bytes).unwrap();
            let mut max_err = 0.0_f32;
            for r in 0..rows {
                let row = &input_x[r * hidden..(r + 1) * hidden];
                let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / (hidden as f32);
                let inv_rms = 1.0 / (mean_sq + eps).sqrt();
                for c in 0..hidden {
                    let ref_v = row[c] * inv_rms * weight[c];
                    max_err = max_err.max((gpu_y[r * hidden + c] - ref_v).abs());
                }
            }
            println!(
                "[siphon-vulkan live] {} ({}, fp16_storage={}): RmsNorm max_err={max_err:.3e}",
                dev.device_name,
                dev.vendor,
                ctx.supports_fp16_storage()
            );
            assert!(
                max_err < 1e-5,
                "Vulkan RmsNorm mismatch on {}: max_err={max_err}",
                dev.device_name
            );

            // 2. If Laminar's compiled `stdlib_q4_g64_affine_gemv.spv` is present via env var,
            // execute it live on this Vulkan GPU and verify exact FP16 numerical parity!
            if let Ok(spv_path) = std::env::var("SIPHON_LAMINAR_Q4_SPV")
                && ctx.supports_fp16_storage()
            {
                let lam_spv = fs::read(&spv_path).expect("read SIPHON_LAMINAR_Q4_SPV");
                let out_rows = 32usize;
                let in_cols = 128usize;
                let groups = in_cols / 64;
                let words_per_row = groups * 8;

                // Deterministic packed Q4 weights, FP16 scales/biases, and FP16 activations.
                let mut w_q4 = vec![0u32; out_rows * words_per_row];
                for (i, w_word) in w_q4.iter_mut().enumerate() {
                    let mut wd = 0u32;
                    for ni in 0..8u32 {
                        let nib = ((i as u32 * 7 + ni * 3 + 1) % 15) & 0xf;
                        wd |= nib << (ni * 4);
                    }
                    *w_word = wd;
                }
                let scales_h: Vec<u16> = (0..out_rows * groups)
                    .map(|i| f32_to_f16_bits(0.05 + ((i % 7) as f32) * 0.01))
                    .collect();
                let biases_h: Vec<u16> = (0..out_rows * groups)
                    .map(|i| f32_to_f16_bits(-0.2 + ((i % 5) as f32) * 0.08))
                    .collect();
                let x_h: Vec<u16> = (0..in_cols)
                    .map(|i| f32_to_f16_bits(((i as f32) * 0.07).cos() * 0.5))
                    .collect();

                let w_q4_bytes: Vec<u8> = w_q4.iter().flat_map(|w| w.to_le_bytes()).collect();
                let scales_bytes: Vec<u8> = scales_h.iter().flat_map(|h| h.to_le_bytes()).collect();
                let biases_bytes: Vec<u8> = biases_h.iter().flat_map(|h| h.to_le_bytes()).collect();
                let x_h_bytes: Vec<u8> = x_h.iter().flat_map(|h| h.to_le_bytes()).collect();
                let mut out_bytes = vec![0u8; out_rows * 2];

                let mut lam_pc = Vec::with_capacity(8);
                lam_pc.extend_from_slice(&(i32::try_from(out_rows).unwrap()).to_le_bytes());
                lam_pc.extend_from_slice(&(i32::try_from(in_cols).unwrap()).to_le_bytes());

                let mut lam_args = [
                    StorageBufferArg::ReadOnly(&w_q4_bytes),
                    StorageBufferArg::ReadOnly(&scales_bytes),
                    StorageBufferArg::ReadOnly(&biases_bytes),
                    StorageBufferArg::ReadOnly(&x_h_bytes),
                    StorageBufferArg::ReadWrite(&mut out_bytes),
                ];
                let wg_x = (out_rows as u32).div_ceil(4);
                ctx.dispatch_spirv(&lam_spv, &mut lam_args, &lam_pc, [wg_x, 1, 1])
                    .unwrap();

                let mut lam_max_err = 0.0_f32;
                for row in 0..out_rows {
                    let mut ref_sum = 0.0_f32;
                    for grp in 0..groups {
                        let sc = f16_bits_to_f32(scales_h[row * groups + grp]);
                        let bs = f16_bits_to_f32(biases_h[row * groups + grp]);
                        for wi in 0..8 {
                            let wd = w_q4[row * words_per_row + grp * 8 + wi];
                            for ni in 0..8 {
                                let q_val = ((wd >> (ni * 4)) & 0xf) as f32;
                                let xv = f16_bits_to_f32(x_h[grp * 64 + wi * 8 + ni]);
                                ref_sum += (q_val * sc + bs) * xv;
                            }
                        }
                    }
                    let got_h = u16::from_le_bytes([out_bytes[row * 2], out_bytes[row * 2 + 1]]);
                    let got = f16_bits_to_f32(got_h);
                    lam_max_err = lam_max_err.max((got - ref_sum).abs());
                }
                println!(
                    "[siphon-vulkan live] {} ({}): Laminar stdlib_q4_g64_affine_gemv.spv max_err={lam_max_err:.3e}",
                    dev.device_name, dev.vendor
                );
                assert!(
                    lam_max_err < 2e-2,
                    "Laminar Q4 GEMV SPIR-V mismatch on {}: max_err={lam_max_err}",
                    dev.device_name
                );
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
