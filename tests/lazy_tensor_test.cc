#include "cutest/tensor.h"

#include <cassert>
#include <cstdio>

using cutest::LazyTensor;

int main() {
    const auto check = [](const LazyTensor& t, LazyTensor::Shape shape,
                          LazyTensor::Stride stride) {
        assert(t.shape() == shape);
        assert(t.stride() == stride);
    };

    check(LazyTensor(1), {1, 1, 1, 1}, {1, 1, 1, 1});
    check(LazyTensor(5), {1, 1, 1, 5}, {5, 5, 5, 1});
    check(LazyTensor(4, 5), {1, 1, 4, 5}, {20, 20, 5, 1});
    check(LazyTensor(3, 4, 5), {1, 3, 4, 5}, {60, 20, 5, 1});
    check(LazyTensor(2, 3, 4, 5), {2, 3, 4, 5}, {60, 20, 5, 1});
    check(LazyTensor(7, 11, 13), {1, 7, 11, 13}, {1001, 143, 13, 1});
    check(LazyTensor(2, 1, 4, 5), {2, 1, 4, 5}, {20, 20, 5, 1});
    check(LazyTensor(0, 2, 3, 4), {0, 2, 3, 4}, {24, 12, 4, 1});

    std::puts("PASS: lazy tensor 1-4 dims, shape, and stride");
}
