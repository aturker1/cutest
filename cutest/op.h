#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace cutest {

inline constexpr std::size_t kDims = 4;
using Shape = std::array<std::size_t, kDims>;

class Op {
public:
    explicit Op(std::string name) : name_(std::move(name)) {}
    virtual ~Op() = default;

    const std::string& name() const { return name_; }
    virtual Shape forward_shape(const Shape& a, const Shape& b) const = 0;

private:
    std::string name_;
};

// Input/source operation: creates a leaf lazy tensor with no inputs.
class InputOp final : public Op {
public:
    InputOp() : Op("input") {}

    Shape forward_shape(const Shape& a, const Shape&) const override {
        return a;
    }
};

// Binary operation identified by its name, e.g. "add" or "mul".
class BinaryOp final : public Op {
public:
    explicit BinaryOp(std::string name) : Op(std::move(name)) {}

    Shape forward_shape(const Shape& a, const Shape& b) const override {
        Shape out{};
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (a[i] == b[i] || b[i] == 1)
                out[i] = a[i];
            else if (a[i] == 1)
                out[i] = b[i];
            else
                throw std::invalid_argument("Binary op shape mismatch");
        }
        return out;
    }
};

inline const BinaryOp add{"add"};
inline const BinaryOp sub{"sub"};
inline const BinaryOp mul{"mul"};
inline const BinaryOp div{"div"};

} // namespace cutest
