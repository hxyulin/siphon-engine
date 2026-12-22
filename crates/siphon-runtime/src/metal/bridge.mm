#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

struct SiphonMetalDevice {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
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
};

struct SiphonMetalCmd {
    id<MTLCommandBuffer> cmd_buf;
    id<MTLComputeCommandEncoder> encoder;
    bool is_concurrent;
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
        auto* handle = new SiphonMetalBuffer();
        handle->buffer = buf;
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
        auto* handle = new SiphonMetalBuffer();
        handle->buffer = buf;
        return handle;
    }
}

void siphon_metal_buffer_destroy(SiphonMetalBuffer* buf) {
    @autoreleasepool {
        delete buf;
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
        id<MTLComputeCommandEncoder> enc =
            [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) {
            write_err(err_buf, err_cap, @"computeCommandEncoderWithDispatchType:Concurrent returned nil");
            return nullptr;
        }
        auto* handle = new SiphonMetalCmd();
        handle->cmd_buf = cmd_buf;
        handle->encoder = enc;
        handle->is_concurrent = true;
        return handle;
    }
}

void siphon_metal_cmd_memory_barrier(SiphonMetalCmd* cmd) {
    if (!cmd || !cmd->encoder || !cmd->is_concurrent) {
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
    id<MTLComputeCommandEncoder> enc = cmd->encoder;
    [enc setComputePipelineState:pso->pipeline];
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
