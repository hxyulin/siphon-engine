#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[256];
    uint64_t max_buffer_length;
    uint64_t recommended_max_working_set_size;
    uint32_t has_unified_memory;
    uint32_t max_threads_per_threadgroup;
} SiphonMetalDeviceInfo;

typedef struct {
    void *command_buffer;
    void *encoder;
    int encoding_ended;
} SiphonMetalCmd;

static void write_err(char *err_buf, size_t err_cap, NSString *msg) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    const char *utf8 = msg ? [msg UTF8String] : "unknown Metal error";
    if (!utf8) {
        utf8 = "unknown Metal error";
    }
    size_t len = strlen(utf8);
    if (len >= err_cap) {
        len = err_cap - 1;
    }
    memcpy(err_buf, utf8, len);
    err_buf[len] = '\0';
}

void *siphon_metal_create_default_device(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return NULL;
        }
        return (void *)CFBridgingRetain(dev);
    }
}

void siphon_metal_release(void *handle) {
    if (!handle) {
        return;
    }
    @autoreleasepool {
        CFBridgingRelease(handle);
    }
}

int siphon_metal_device_info(void *device_handle, SiphonMetalDeviceInfo *out_info) {
    if (!device_handle || !out_info) {
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_handle;
        memset(out_info, 0, sizeof(SiphonMetalDeviceInfo));

        const char *name_utf8 = [[dev name] UTF8String];
        if (name_utf8) {
            strncpy(out_info->name, name_utf8, sizeof(out_info->name) - 1);
            out_info->name[sizeof(out_info->name) - 1] = '\0';
        }
        out_info->max_buffer_length = (uint64_t)[dev maxBufferLength];
        out_info->recommended_max_working_set_size = (uint64_t)[dev recommendedMaxWorkingSetSize];
        out_info->has_unified_memory = [dev hasUnifiedMemory] ? 1u : 0u;
        MTLSize max_tg = [dev maxThreadsPerThreadgroup];
        out_info->max_threads_per_threadgroup = (uint32_t)max_tg.width;
        return 0;
    }
}

void *siphon_metal_new_command_queue(void *device_handle) {
    if (!device_handle) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_handle;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            return NULL;
        }
        return (void *)CFBridgingRetain(queue);
    }
}

void *siphon_metal_compile_library(
    void *device_handle,
    const char *msl_src,
    char *err_buf,
    size_t err_cap
) {
    if (!device_handle || !msl_src) {
        write_err(err_buf, err_cap, @"null device or MSL source");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_handle;
        NSString *src = [NSString stringWithUTF8String:msl_src];
        if (!src) {
            write_err(err_buf, err_cap, @"MSL source is not valid UTF-8");
            return NULL;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&error];
        if (!lib) {
            write_err(err_buf, err_cap, error ? [error localizedDescription] : @"MSL compile failed");
            return NULL;
        }
        return (void *)CFBridgingRetain(lib);
    }
}

void *siphon_metal_new_pipeline(
    void *device_handle,
    void *library_handle,
    const char *fn_name,
    char *err_buf,
    size_t err_cap
) {
    if (!device_handle || !library_handle || !fn_name) {
        write_err(err_buf, err_cap, @"null handle or function name");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_handle;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library_handle;
        NSString *name = [NSString stringWithUTF8String:fn_name];
        if (!name) {
            write_err(err_buf, err_cap, @"function name is not valid UTF-8");
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            write_err(
                err_buf,
                err_cap,
                [NSString stringWithFormat:@"Metal function '%@' not found in library", name]
            );
            return NULL;
        }
        MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        desc.maxTotalThreadsPerThreadgroup = 256;
        NSError *error = nil;
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithDescriptor:desc
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:&error];
        if (!pso) {
            write_err(
                err_buf,
                err_cap,
                error ? [error localizedDescription] : @"pipeline creation failed"
            );
            return NULL;
        }
        return (void *)CFBridgingRetain(pso);
    }
}

void *siphon_metal_new_buffer(void *device_handle, size_t bytes) {
    if (!device_handle) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_handle;
        size_t alloc_bytes = bytes > 0 ? bytes : 16;
        id<MTLBuffer> buf = [dev newBufferWithLength:alloc_bytes
                                             options:MTLResourceStorageModeShared];
        if (!buf) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void *siphon_metal_buffer_contents(void *buffer_handle) {
    if (!buffer_handle) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer_handle;
        return [buf contents];
    }
}

static void *siphon_metal_cmd_begin_impl(void *queue_handle, MTLDispatchType dispatch_type) {
    if (!queue_handle) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_handle;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) {
            return NULL;
        }
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:dispatch_type];
        if (!enc) {
            return NULL;
        }
        SiphonMetalCmd *cmd = (SiphonMetalCmd *)calloc(1, sizeof(SiphonMetalCmd));
        if (!cmd) {
            [enc endEncoding];
            return NULL;
        }
        cmd->command_buffer = (void *)CFBridgingRetain(cb);
        cmd->encoder = (void *)CFBridgingRetain(enc);
        cmd->encoding_ended = 0;
        return cmd;
    }
}

void *siphon_metal_cmd_begin(void *queue_handle) {
    return siphon_metal_cmd_begin_impl(queue_handle, MTLDispatchTypeSerial);
}

void *siphon_metal_cmd_begin_concurrent(void *queue_handle) {
    return siphon_metal_cmd_begin_impl(queue_handle, MTLDispatchTypeConcurrent);
}

void siphon_metal_cmd_dispatch(
    void *cmd_handle,
    void *pipeline_handle,
    void *const *bufs,
    const size_t *offsets,
    uint32_t num_bufs,
    const void *const_bytes,
    size_t const_len,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t tg_x,
    uint32_t tg_y,
    uint32_t tg_z
) {
    if (!cmd_handle || !pipeline_handle) {
        return;
    }
    @autoreleasepool {
        SiphonMetalCmd *cmd = (SiphonMetalCmd *)cmd_handle;
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->encoder;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pipeline_handle;

        [enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < num_bufs; i++) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)bufs[i];
            [enc setBuffer:buf offset:offsets[i] atIndex:i];
        }
        if (const_bytes && const_len > 0) {
            [enc setBytes:const_bytes length:const_len atIndex:num_bufs];
        }
        MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
        MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

void siphon_metal_cmd_barrier(void *cmd_handle) {
    if (!cmd_handle) {
        return;
    }
    @autoreleasepool {
        SiphonMetalCmd *cmd = (SiphonMetalCmd *)cmd_handle;
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->encoder;
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

double siphon_metal_cmd_commit_wait(void *cmd_handle, char *err_buf, size_t err_cap) {
    if (!cmd_handle) {
        write_err(err_buf, err_cap, @"null command handle");
        return -1.0;
    }
    @autoreleasepool {
        SiphonMetalCmd *cmd = (SiphonMetalCmd *)cmd_handle;
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->encoder;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd->command_buffer;

        if (!cmd->encoding_ended) {
            [enc endEncoding];
            cmd->encoding_ended = 1;
        }

        CFTimeInterval t0 = CFAbsoluteTimeGetCurrent();
        [cb commit];
        [cb waitUntilCompleted];
        CFTimeInterval t1 = CFAbsoluteTimeGetCurrent();

        double elapsed = t1 - t0;
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError *err = [cb error];
            write_err(err_buf, err_cap, err ? [err localizedDescription] : @"Metal command buffer failed");
            elapsed = -1.0;
        } else {
            double gpu_start = [cb GPUStartTime];
            double gpu_end = [cb GPUEndTime];
            if (gpu_end > gpu_start) {
                elapsed = gpu_end - gpu_start;
            }
        }

        CFBridgingRelease(cmd->encoder);
        CFBridgingRelease(cmd->command_buffer);
        free(cmd);
        return elapsed;
    }
}

void siphon_metal_cmd_abort(void *cmd_handle) {
    if (!cmd_handle) {
        return;
    }
    @autoreleasepool {
        SiphonMetalCmd *cmd = (SiphonMetalCmd *)cmd_handle;
        if (!cmd->encoding_ended && cmd->encoder) {
            id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->encoder;
            [enc endEncoding];
            cmd->encoding_ended = 1;
        }
        if (cmd->encoder) {
            CFBridgingRelease(cmd->encoder);
        }
        if (cmd->command_buffer) {
            CFBridgingRelease(cmd->command_buffer);
        }
        free(cmd);
    }
}
