#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

// Push-constant bump arena for MTL4ArgumentTable (64K+ dispatches per command buffer).
static constexpr size_t kMtl4PushBufBytes = 8u * 1024u * 1024u;

struct SiphonResidencyState {
    std::mutex mtx;
    bool enabled = false;
    bool dirty = false;
    id res_set = nil;  // id<MTLResidencySet> on macOS 15+
};

struct SiphonMetalDevice {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    bool mtl4_enabled = false;
    id queue4 = nil;         // id<MTL4CommandQueue>
    id alloc4 = nil;         // id<MTL4CommandAllocator>
    id cb4 = nil;            // id<MTL4CommandBuffer>
    id arg_table = nil;      // id<MTL4ArgumentTable>
    id<MTLBuffer> push_buf = nil;
    id<MTLSharedEvent> sync_event = nil;
    uint64_t sync_value = 0;
    std::shared_ptr<SiphonResidencyState> residency;
    std::atomic<bool> cmd4_busy{false};
};

struct SiphonMetalLibrary {
    id<MTLLibrary> library;
    bool is_metal4;
};

struct SiphonMetalPipeline {
    id<MTLComputePipelineState> pipeline;
};

struct SiphonMetalBuffer {
    id<MTLBuffer> buffer;
    std::shared_ptr<SiphonResidencyState> residency;
};

struct SiphonMetalCmd {
    SiphonMetalDevice* dev = nullptr;
    bool is_mtl4 = false;
    bool is_concurrent = false;
    // Metal 3 path
    id<MTLCommandBuffer> cmd_buf = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    // Metal 4 path
    id encoder4 = nil;  // id<MTL4ComputeCommandEncoder>
    size_t push_offset = 0;
    id<MTLComputePipelineState> bound_pso = nil;
};

static void write_err(char* err_buf, size_t err_cap, NSString* msg) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    const char* cstr = msg ? [msg UTF8String] : "unknown Metal error";
    if (!cstr) {
        cstr = "unknown Metal error";
    }
    size_t n = std::strlen(cstr);
    if (n >= err_cap) {
        n = err_cap - 1;
    }
    std::memcpy(err_buf, cstr, n);
    err_buf[n] = '\0';
}

extern "C" {

SiphonMetalDevice* siphon_metal_device_create(char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            write_err(err_buf, err_cap, @"MTLCreateSystemDefaultDevice returned nil");
            return nullptr;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            write_err(err_buf, err_cap, @"newCommandQueue returned nil");
            return nullptr;
        }
        auto* handle = new SiphonMetalDevice();
        handle->device = dev;
        handle->queue = queue;
        handle->residency = std::make_shared<SiphonResidencyState>();

        // Enable native Metal 4 command encoding (MTL4CommandQueue + MTL4ComputeCommandEncoder +
        // MTL4ArgumentTable + MTLResidencySet) on macOS 26+ unless `SIPHON_METAL4=0` or `SIPHON_METAL3=1`.
        const char* env_m4 = std::getenv("SIPHON_METAL4");
        const char* env_m3 = std::getenv("SIPHON_METAL3");
        const bool allow_m4 =
            (env_m4 == nullptr || std::strcmp(env_m4, "0") != 0) &&
            (env_m3 == nullptr || std::strcmp(env_m3, "1") != 0);
        if (allow_m4) {
            if (@available(macOS 26.0, *)) {
                NSError* err4 = nil;
                id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
                id<MTL4CommandAllocator> a4 = [dev newCommandAllocator];
                id<MTL4CommandBuffer> c4 = [dev newCommandBuffer];
                MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
                atd.maxBufferBindCount = 31;
                id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err4];
                MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
                rsd.initialCapacity = 4096;
                id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err4];
                id<MTLBuffer> pbuf = [dev newBufferWithLength:kMtl4PushBufBytes
                                                      options:MTLResourceStorageModeShared];
                id<MTLSharedEvent> sev = [dev newSharedEvent];
                if (q4 && a4 && c4 && at && rs && pbuf && sev) {
                    [rs addAllocation:pbuf];
                    [rs commit];
                    [q4 addResidencySet:rs];
                    handle->mtl4_enabled = true;
                    handle->queue4 = q4;
                    handle->alloc4 = a4;
                    handle->cb4 = c4;
                    handle->arg_table = at;
                    handle->push_buf = pbuf;
                    handle->sync_event = sev;
                    handle->residency->enabled = true;
                    handle->residency->dirty = false;
                    handle->residency->res_set = rs;
                }
            }
        }
        return handle;
    }
}

void siphon_metal_device_destroy(SiphonMetalDevice* dev) {
    @autoreleasepool {
        delete dev;
    }
}

size_t siphon_metal_device_name(const SiphonMetalDevice* dev, char* out_buf, size_t out_cap) {
    @autoreleasepool {
        if (!dev || !out_buf || out_cap == 0) {
            return 0;
        }
        const char* name = [[dev->device name] UTF8String];
        if (!name) {
            out_buf[0] = '\0';
            return 0;
        }
        size_t n = std::strlen(name);
        if (n >= out_cap) {
            n = out_cap - 1;
        }
        std::memcpy(out_buf, name, n);
        out_buf[n] = '\0';
        return n;
    }
}

uint64_t siphon_metal_device_recommended_working_set_bytes(const SiphonMetalDevice* dev) {
    @autoreleasepool {
        if (!dev) {
            return 0;
        }
        return static_cast<uint64_t>([dev->device recommendedMaxWorkingSetSize]);
    }
}

SiphonMetalLibrary* siphon_metal_compile_source(
    const SiphonMetalDevice* dev,
    const char* src,
    size_t src_len,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!dev || !src) {
            write_err(err_buf, err_cap, @"null device or source");
            return nullptr;
        }
        NSString* ns_src = [[NSString alloc] initWithBytes:src
                                                    length:src_len
                                                  encoding:NSUTF8StringEncoding];
        if (!ns_src) {
            write_err(err_buf, err_cap, @"source is not valid UTF-8");
            return nullptr;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        // Prefer Metal 4.0 on Apple10+ (M5+ Neural Accelerators) when source opts into
        // `__METAL_VERSION__ >= 400`, with automatic fallback to MSL 3.1 on M1-M4 / older macOS.
        const char* force_m3 = std::getenv("SIPHON_METAL3");
        const bool allow_m4 = (force_m3 == nullptr || std::strcmp(force_m3, "1") != 0);
        bool used_m4 = false;
        if (allow_m4 && std::strstr(src, "__METAL_VERSION__ >= 400") != nullptr &&
            [dev->device supportsFamily:static_cast<MTLGPUFamily>(1010)]) {
            opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 0u);
            lib = [dev->device newLibraryWithSource:ns_src options:opts error:&err];
            if (lib) {
                used_m4 = true;
            }
        }
        if (!lib) {
            err = nil;
            opts.languageVersion = MTLLanguageVersion3_1;
            lib = [dev->device newLibraryWithSource:ns_src options:opts error:&err];
        }
        if (!lib) {
            write_err(err_buf, err_cap, err ? [err localizedDescription] : @"newLibraryWithSource failed");
            return nullptr;
        }
        auto* handle = new SiphonMetalLibrary();
        handle->library = lib;
        handle->is_metal4 = used_m4;
        return handle;
    }
}

bool siphon_metal_library_is_metal4(const SiphonMetalLibrary* lib) {
    return lib ? lib->is_metal4 : false;
}

void siphon_metal_library_destroy(SiphonMetalLibrary* lib) {
    @autoreleasepool {
        delete lib;
    }
}

SiphonMetalPipeline* siphon_metal_pipeline_create(
    const SiphonMetalDevice* dev,
    const SiphonMetalLibrary* lib,
    const char* fn_name,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!dev || !lib || !fn_name) {
            write_err(err_buf, err_cap, @"null argument to pipeline_create");
            return nullptr;
        }
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib->library newFunctionWithName:name];
        if (!fn) {
            write_err(err_buf, err_cap, [NSString stringWithFormat:@"Metal function '%@' not found", name]);
            return nullptr;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            write_err(err_buf, err_cap, err ? [err localizedDescription] : @"newComputePipelineStateWithFunction failed");
            return nullptr;
        }
        auto* handle = new SiphonMetalPipeline();
        handle->pipeline = pso;
        return handle;
    }
}

void siphon_metal_pipeline_destroy(SiphonMetalPipeline* pso) {
    @autoreleasepool {
        delete pso;
    }
}

static void residency_add(const std::shared_ptr<SiphonResidencyState>& res, id<MTLBuffer> buf) {
    if (!res || !res->enabled || !buf) {
        return;
    }
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(res->mtx);
        id<MTLResidencySet> rs = res->res_set;
        [rs addAllocation:buf];
        res->dirty = true;
    }
}

static void residency_remove(const std::shared_ptr<SiphonResidencyState>& res, id<MTLBuffer> buf) {
    if (!res || !res->enabled || !buf) {
        return;
    }
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(res->mtx);
        id<MTLResidencySet> rs = res->res_set;
        [rs removeAllocation:buf];
        res->dirty = true;
    }
}

SiphonMetalBuffer* siphon_metal_buffer_alloc(
    const SiphonMetalDevice* dev,
    size_t bytes,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!dev) {
            write_err(err_buf, err_cap, @"null device");
            return nullptr;
        }
        size_t alloc_bytes = bytes == 0 ? 16 : bytes;
        id<MTLBuffer> buf = [dev->device newBufferWithLength:alloc_bytes
                                                     options:MTLResourceStorageModeShared];
        if (!buf) {
            write_err(err_buf, err_cap, [NSString stringWithFormat:@"failed to allocate %zu-byte MTLBuffer", alloc_bytes]);
            return nullptr;
        }
        residency_add(dev->residency, buf);
        auto* handle = new SiphonMetalBuffer();
        handle->buffer = buf;
        handle->residency = dev->residency;
        return handle;
    }
}

SiphonMetalBuffer* siphon_metal_buffer_wrap_nocopy(
    const SiphonMetalDevice* dev,
    void* ptr,
    size_t aligned_len,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!dev || !ptr || aligned_len == 0) {
            write_err(err_buf, err_cap, @"null device/ptr or zero aligned_len for buffer_wrap_nocopy");
            return nullptr;
        }
        id<MTLBuffer> buf = [dev->device newBufferWithBytesNoCopy:ptr
                                                           length:aligned_len
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
        if (!buf) {
            write_err(
                err_buf,
                err_cap,
                [NSString stringWithFormat:@"newBufferWithBytesNoCopy failed for ptr=%p len=%zu", ptr, aligned_len]
            );
            return nullptr;
        }
        residency_add(dev->residency, buf);
        auto* handle = new SiphonMetalBuffer();
        handle->buffer = buf;
        handle->residency = dev->residency;
        return handle;
    }
}

void siphon_metal_buffer_destroy(SiphonMetalBuffer* buf) {
    @autoreleasepool {
        if (buf) {
            residency_remove(buf->residency, buf->buffer);
            delete buf;
        }
    }
}

void* siphon_metal_buffer_contents(const SiphonMetalBuffer* buf) {
    if (!buf) {
        return nullptr;
    }
    return [buf->buffer contents];
}

size_t siphon_metal_buffer_length(const SiphonMetalBuffer* buf) {
    if (!buf) {
        return 0;
    }
    return static_cast<size_t>([buf->buffer length]);
}

SiphonMetalCmd* siphon_metal_cmd_begin(
    const SiphonMetalDevice* dev,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!dev) {
            write_err(err_buf, err_cap, @"null device");
            return nullptr;
        }
        id<MTLCommandBuffer> cmd_buf = [dev->queue commandBufferWithUnretainedReferences];
        if (!cmd_buf) {
            write_err(err_buf, err_cap, @"commandBufferWithUnretainedReferences returned nil");
            return nullptr;
        }
        id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoder];
        if (!enc) {
            write_err(err_buf, err_cap, @"computeCommandEncoder returned nil");
            return nullptr;
        }
        auto* handle = new SiphonMetalCmd();
        handle->cmd_buf = cmd_buf;
        handle->encoder = enc;
        handle->is_concurrent = false;
        return handle;
    }
}

SiphonMetalCmd* siphon_metal_cmd_begin_concurrent(
    const SiphonMetalDevice* dev_const,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!dev_const) {
            write_err(err_buf, err_cap, @"null device");
            return nullptr;
        }
        auto* dev = const_cast<SiphonMetalDevice*>(dev_const);
        if (dev->mtl4_enabled) {
            bool expected = false;
            if (dev->cmd4_busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
                if (@available(macOS 26.0, *)) {
                    id<MTL4CommandAllocator> alloc4 = dev->alloc4;
                    id<MTL4CommandBuffer> cb4 = dev->cb4;
                    id<MTL4ArgumentTable> at = dev->arg_table;
                    [alloc4 reset];
                    [cb4 beginCommandBufferWithAllocator:alloc4];
                    id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
                    if (enc4) {
                        [enc4 setArgumentTable:at];
                        auto* handle = new SiphonMetalCmd();
                        handle->dev = dev;
                        handle->is_mtl4 = true;
                        handle->is_concurrent = true;
                        handle->encoder4 = enc4;
                        handle->push_offset = 0;
                        return handle;
                    }
                    [cb4 endCommandBuffer];
                }
                dev->cmd4_busy.store(false, std::memory_order_release);
            }
        }
        id<MTLCommandBuffer> cmd_buf = [dev->queue commandBufferWithUnretainedReferences];
        if (!cmd_buf) {
            write_err(err_buf, err_cap, @"commandBufferWithUnretainedReferences returned nil");
            return nullptr;
        }
        id<MTLComputeCommandEncoder> enc =
            [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) {
            write_err(err_buf, err_cap, @"computeCommandEncoderWithDispatchType:Concurrent returned nil");
            return nullptr;
        }
        auto* handle = new SiphonMetalCmd();
        handle->dev = dev;
        handle->cmd_buf = cmd_buf;
        handle->encoder = enc;
        handle->is_concurrent = true;
        return handle;
    }
}

void siphon_metal_cmd_memory_barrier(SiphonMetalCmd* cmd) {
    if (!cmd || !cmd->is_concurrent) {
        return;
    }
    if (cmd->is_mtl4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4ComputeCommandEncoder> enc4 = cmd->encoder4;
            if (enc4) {
                [enc4 barrierAfterEncoderStages:(MTLStageDispatch | MTLStageBlit)
                            beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)
                              visibilityOptions:MTL4VisibilityOptionDevice];
            }
        }
        return;
    }
    if (!cmd->encoder) {
        return;
    }
    [cmd->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void siphon_metal_cmd_dispatch(
    SiphonMetalCmd* cmd,
    const SiphonMetalPipeline* pso,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t tg_x,
    uint32_t tg_y,
    uint32_t tg_z,
    const SiphonMetalBuffer* const* buffers,
    const uint64_t* offsets,
    uint32_t num_buffers,
    const void* push_bytes,
    uint32_t push_len,
    uint32_t push_index
) {
    if (!cmd || !pso) {
        return;
    }
    if (cmd->is_mtl4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4ComputeCommandEncoder> enc4 = cmd->encoder4;
            id<MTL4ArgumentTable> at = cmd->dev->arg_table;
            if (cmd->bound_pso != pso->pipeline) {
                [enc4 setComputePipelineState:pso->pipeline];
                cmd->bound_pso = pso->pipeline;
            }
            for (uint32_t i = 0; i < num_buffers; ++i) {
                const SiphonMetalBuffer* b = buffers[i];
                uint64_t off = offsets ? offsets[i] : 0;
                MTLGPUAddress addr = b ? ([b->buffer gpuAddress] + off) : 0;
                [at setAddress:addr atIndex:i];
            }
            if (push_bytes && push_len > 0) {
                size_t aligned = (static_cast<size_t>(push_len) + 15u) & ~static_cast<size_t>(15u);
                if (cmd->push_offset + aligned <= kMtl4PushBufBytes) {
                    uint8_t* dst = static_cast<uint8_t*>([cmd->dev->push_buf contents]) + cmd->push_offset;
                    std::memcpy(dst, push_bytes, push_len);
                    [at setAddress:([cmd->dev->push_buf gpuAddress] + cmd->push_offset) atIndex:push_index];
                    cmd->push_offset += aligned;
                }
            }
            MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
            MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
            [enc4 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        return;
    }
    id<MTLComputeCommandEncoder> enc = cmd->encoder;
    if (cmd->bound_pso != pso->pipeline) {
        [enc setComputePipelineState:pso->pipeline];
        cmd->bound_pso = pso->pipeline;
    }
    for (uint32_t i = 0; i < num_buffers; ++i) {
        const SiphonMetalBuffer* b = buffers[i];
        uint64_t off = offsets ? offsets[i] : 0;
        [enc setBuffer:(b ? b->buffer : nil) offset:static_cast<NSUInteger>(off) atIndex:i];
    }
    if (push_bytes && push_len > 0) {
        [enc setBytes:push_bytes length:push_len atIndex:push_index];
    }
    MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
    MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void siphon_metal_cmd_copy_buffer(
    SiphonMetalCmd* cmd,
    const SiphonMetalBuffer* src,
    uint64_t src_offset,
    const SiphonMetalBuffer* dst,
    uint64_t dst_offset,
    uint64_t size
) {
    @autoreleasepool {
        if (!cmd || !src || !dst || size == 0) {
            return;
        }
        if (cmd->is_mtl4) {
            if (@available(macOS 26.0, *)) {
                id<MTL4ComputeCommandEncoder> enc4 = cmd->encoder4;
                [enc4 copyFromBuffer:src->buffer
                        sourceOffset:static_cast<NSUInteger>(src_offset)
                            toBuffer:dst->buffer
                   destinationOffset:static_cast<NSUInteger>(dst_offset)
                                size:static_cast<NSUInteger>(size)];
            }
            return;
        }
        [cmd->encoder endEncoding];
        id<MTLBlitCommandEncoder> blit = [cmd->cmd_buf blitCommandEncoder];
        [blit copyFromBuffer:src->buffer
                sourceOffset:static_cast<NSUInteger>(src_offset)
                    toBuffer:dst->buffer
           destinationOffset:static_cast<NSUInteger>(dst_offset)
                        size:static_cast<NSUInteger>(size)];
        [blit endEncoding];
        cmd->encoder = cmd->is_concurrent
            ? [cmd->cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cmd->cmd_buf computeCommandEncoder];
        cmd->bound_pso = nil;
    }
}

int32_t siphon_metal_cmd_commit_and_wait_timed(
    SiphonMetalCmd* cmd,
    double* out_gpu_secs,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!cmd) {
            write_err(err_buf, err_cap, @"null command handle");
            return -1;
        }
        if (cmd->is_mtl4) {
            int32_t rc = 0;
            if (@available(macOS 26.0, *)) {
                SiphonMetalDevice* dev = cmd->dev;
                id<MTL4ComputeCommandEncoder> enc4 = cmd->encoder4;
                id<MTL4CommandBuffer> cb4 = dev->cb4;
                id<MTL4CommandQueue> q4 = dev->queue4;
                [enc4 endEncoding];
                [cb4 endCommandBuffer];

                {
                    std::lock_guard<std::mutex> lk(dev->residency->mtx);
                    if (dev->residency->dirty) {
                        id<MTLResidencySet> rs = dev->residency->res_set;
                        [rs commit];
                        dev->residency->dirty = false;
                    }
                }

                if (out_gpu_secs) {
                    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                    __block double gpu_secs = 0.0;
                    __block NSError* fb_err = nil;
                    MTL4CommitOptions* copts = [[MTL4CommitOptions alloc] init];
                    [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                        if (fb.error) {
                            fb_err = fb.error;
                        } else if (fb.GPUEndTime > fb.GPUStartTime) {
                            gpu_secs = fb.GPUEndTime - fb.GPUStartTime;
                        }
                        dispatch_semaphore_signal(sem);
                    }];
                    [q4 commit:&cb4 count:1 options:copts];
                    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                    if (fb_err) {
                        write_err(err_buf, err_cap, [fb_err localizedDescription]);
                        rc = -1;
                    } else {
                        *out_gpu_secs = gpu_secs;
                    }
                } else {
                    uint64_t val = ++dev->sync_value;
                    [q4 commit:&cb4 count:1];
                    [q4 signalEvent:dev->sync_event value:val];
                    if (![dev->sync_event waitUntilSignaledValue:val timeoutMS:60000]) {
                        write_err(err_buf, err_cap, @"MTL4SharedEvent wait timed out after 60s");
                        rc = -1;
                    }
                }
                dev->cmd4_busy.store(false, std::memory_order_release);
            }
            delete cmd;
            return rc;
        }
        [cmd->encoder endEncoding];
        [cmd->cmd_buf commit];
        [cmd->cmd_buf waitUntilCompleted];
        int32_t rc = 0;
        if ([cmd->cmd_buf status] == MTLCommandBufferStatusError) {
            NSError* err = [cmd->cmd_buf error];
            write_err(err_buf, err_cap, err ? [err localizedDescription] : @"MTLCommandBuffer execution failed");
            rc = -1;
        } else if (out_gpu_secs) {
            double start = [cmd->cmd_buf GPUStartTime];
            double end = [cmd->cmd_buf GPUEndTime];
            *out_gpu_secs = (end > start) ? (end - start) : 0.0;
        }
        delete cmd;
        return rc;
    }
}

int32_t siphon_metal_cmd_commit_and_wait(
    SiphonMetalCmd* cmd,
    char* err_buf,
    size_t err_cap
) {
    return siphon_metal_cmd_commit_and_wait_timed(cmd, nullptr, err_buf, err_cap);
}

}  // extern "C"
