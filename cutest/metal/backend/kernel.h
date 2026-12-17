#pragma once

#import <Metal/Metal.h>

#include "cutest/metal/backend/device.h"
#include "cutest/metal/backend/tensor.h"

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cutest::metal {

// Compiles one MSL compute kernel and runs it on the default Metal device.
// Buffers bind to slots 0..n-1 in list order; optional parameter bytes bind to slot n.
class Kernel {
public:
    Kernel(std::string_view source, std::string_view name) {
        id<MTLDevice> device = detail::default_device();
        NSString* src = [[NSString alloc] initWithBytes:source.data()
                                                 length:source.size()
                                               encoding:NSUTF8StringEncoding];
        if (!src) throw std::invalid_argument("Metal shader source is not valid UTF-8");

        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:src options:nil error:&error];
        if (!library) detail::throw_ns_error("Metal shader compilation failed", error);

        NSString* function_name = [[NSString alloc] initWithBytes:name.data()
                                                           length:name.size()
                                                         encoding:NSUTF8StringEncoding];
        if (!function_name) throw std::invalid_argument("Metal kernel name is not valid UTF-8");
        id<MTLFunction> function = [library newFunctionWithName:function_name];
        if (!function) throw std::runtime_error("Metal kernel not found: " + std::string(name));

        pipeline_ = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline_) detail::throw_ns_error("Metal pipeline creation failed", error);
        queue_ = [device newCommandQueue];
        if (!queue_) throw std::runtime_error("Metal command queue creation failed");
    }

    // Synchronous dispatch: encodes, commits, waits, and throws on failure.
    // A zero-sized thread grid returns without encoding work.
    void dispatch(MTLSize threads, MTLSize threadgroup,
                  std::initializer_list<id<MTLBuffer>> buffers,
                  const void* params = nullptr, std::size_t param_bytes = 0) const {
        if (threads.width == 0 || threads.height == 0 || threads.depth == 0) return;
        if (threadgroup.width == 0 || threadgroup.height == 0 || threadgroup.depth == 0)
            throw std::invalid_argument("Metal threadgroup size must be non-zero");
        if ((params == nullptr) != (param_bytes == 0))
            throw std::invalid_argument("Metal params pointer and byte count must be set together");
        if (param_bytes > 4096)
            throw std::invalid_argument("Metal inline params exceed 4 KB");

        const NSUInteger max_threads = [pipeline_ maxTotalThreadsPerThreadgroup];
        NSUInteger total = 1;
        for (NSUInteger dim : {threadgroup.width, threadgroup.height, threadgroup.depth}) {
            if (dim > max_threads / total)
                throw std::invalid_argument("Metal threadgroup exceeds pipeline thread limit");
            total *= dim;
        }

        id<MTLCommandBuffer> command = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline_];

        NSUInteger index = 0;
        for (id<MTLBuffer> buffer : buffers) {
            if (!buffer) throw std::invalid_argument("Metal buffer must not be nil");
            [encoder setBuffer:buffer offset:0 atIndex:index++];
        }
        if (params) [encoder setBytes:params length:param_bytes atIndex:index];

        [encoder dispatchThreads:threads threadsPerThreadgroup:threadgroup];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if ([command error]) detail::throw_ns_error("Metal kernel dispatch failed", [command error]);
    }

    id<MTLComputePipelineState> pipeline() const { return pipeline_; }

private:
    id<MTLComputePipelineState> pipeline_ = nil;
    id<MTLCommandQueue> queue_ = nil;
};

} // namespace cutest::metal
