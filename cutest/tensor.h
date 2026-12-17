#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <type_traits>

namespace cutest {

// Shape-only lazy tensor: 4D shape/stride metadata, no data.
// Missing leading dimensions are padded with 1.
class LazyTensor {
public:
    static constexpr std::size_t kDims = 4;
    using Shape = std::array<std::size_t, kDims>;
    using Stride = std::array<std::size_t, kDims>;

    template <typename... Dims,
              std::enable_if_t<(sizeof...(Dims) >= 1 && sizeof...(Dims) <= kDims &&
                                (std::is_integral_v<Dims> && ...)), int> = 0>
    explicit LazyTensor(Dims... dims)
        : LazyTensor(padded({static_cast<std::size_t>(dims)...})) {}

    const Shape& shape() const { return shape_; }
    const Stride& stride() const { return stride_; }

private:
    explicit LazyTensor(Shape shape)
        : shape_(shape), stride_(contiguous_strides(shape)) {}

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
};

} // namespace cutest
