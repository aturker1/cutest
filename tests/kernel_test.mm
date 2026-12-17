#include "cutest/metal/backend/kernel.h"

#include <cassert>
#include <cstdint>
#include <cstdio>

using cutest::metal::Kernel;
using cutest::metal::Tensor;

namespace {

struct AddParams {
    unsigned int n;
};

constexpr std::size_t kCount = 100;  // Not a multiple of the 32-thread group.

const char* kMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

struct AddParams { unsigned int n; };

kernel void add_f32(device const float* a    [[buffer(0)]],
                    device const float* b    [[buffer(1)]],
                    device float* out        [[buffer(2)]],
                    constant AddParams* p    [[buffer(3)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= p->n) return;
    out[gid] = a[gid] + b[gid];
}
)msl";

} // namespace

int main() {
    @autoreleasepool {
        auto a = Tensor::zeros({kCount});
        auto b = Tensor::zeros({kCount});
        auto out = Tensor::zeros({kCount});

        auto* ap = static_cast<float*>(a.buffer().contents);
        auto* bp = static_cast<float*>(b.buffer().contents);
        for (std::size_t i = 0; i < kCount; ++i) {
            ap[i] = static_cast<float>(i);
            bp[i] = static_cast<float>(2 * i);
        }

        Kernel add(kMsl, "add_f32");
        AddParams p{static_cast<unsigned int>(kCount)};
        add.dispatch(MTLSizeMake(kCount, 1, 1), MTLSizeMake(32, 1, 1),
                     {a.buffer(), b.buffer(), out.buffer()}, &p, sizeof(p));

        const auto* result = static_cast<const float*>(out.buffer().contents);
        for (std::size_t i = 0; i < kCount; ++i) {
            assert(result[i] == static_cast<float>(3 * i));
        }
        std::puts("PASS: Metal kernel add_f32 with tail threads and inline params");
    }
}
