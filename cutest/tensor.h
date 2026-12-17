#pragma once

#include "cutest/op.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cutest {

// Shape-only lazy tensor: 4D shape/stride metadata and its graph node
// (operation plus input tensors). No runtime data is stored.
class LazyTensor {
public:
    static constexpr std::size_t kDims = cutest::kDims;
    using Shape = cutest::Shape;
    using Stride = std::array<std::size_t, kDims>;

    template <typename... Dims,
              std::enable_if_t<(sizeof...(Dims) >= 1 && sizeof...(Dims) <= kDims &&
                                (std::is_integral_v<Dims> && ...)), int> = 0>
    explicit LazyTensor(Dims... dims)
        : shape_(padded({static_cast<std::size_t>(dims)...})),
          stride_(contiguous_strides(shape_)),
          op_(std::make_shared<InputOp>()) {}

    const Shape& shape() const { return shape_; }
    const Stride& stride() const { return stride_; }
    const Op& op() const { return *op_; }
    const std::vector<LazyTensor>& inputs() const { return inputs_; }

    friend LazyTensor operator+(const LazyTensor& a, const LazyTensor& b) {
        return LazyTensor(a, b, cutest::add);
    }
    friend LazyTensor operator-(const LazyTensor& a, const LazyTensor& b) {
        return LazyTensor(a, b, cutest::sub);
    }
    friend LazyTensor operator*(const LazyTensor& a, const LazyTensor& b) {
        return LazyTensor(a, b, cutest::mul);
    }
    friend LazyTensor operator/(const LazyTensor& a, const LazyTensor& b) {
        return LazyTensor(a, b, cutest::div);
    }

private:
    LazyTensor(const LazyTensor& a, const LazyTensor& b, const BinaryOp& op)
        : shape_(op.forward_shape(a.shape_, b.shape_)),
          stride_(contiguous_strides(shape_)),
          op_(std::make_shared<BinaryOp>(op.name())),
          inputs_({a, b}) {}

    static Shape padded(std::initializer_list<std::size_t> dims) {
        Shape shape;
        shape.fill(1);
        std::size_t i = kDims - dims.size();
        for (std::size_t dim : dims) shape[i++] = dim;
        return shape;
    }

    static Stride contiguous_strides(const Shape& shape) {
        Stride stride{};
        std::size_t acc = 1;
        for (std::size_t i = kDims; i-- > 0;) {
            stride[i] = acc;
            acc *= shape[i];
        }
        return stride;
    }

    Shape shape_;
    Stride stride_;
    std::shared_ptr<const Op> op_;
    std::vector<LazyTensor> inputs_;
};

} // namespace cutest
