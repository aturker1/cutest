#pragma once

#import <Metal/Metal.h>

#include <stdexcept>
#include <string>

namespace cutest::metal::detail {

inline id<MTLDevice> default_device() {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("Metal device unavailable");
    return device;
}

[[noreturn]] inline void throw_ns_error(const char* what, NSError* error) {
    const char* message = error ? [[error localizedDescription] UTF8String] : nullptr;
    throw std::runtime_error(std::string(what) + ": " + (message ? message : "unknown error"));
}

} // namespace cutest::metal::detail
