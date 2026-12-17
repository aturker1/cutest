#pragma once

#include <string>
#include <utility>

namespace cutest {

class Op {
public:
    explicit Op(std::string name) : name_(std::move(name)) {}
    virtual ~Op() = default;

    const std::string& name() const { return name_; }

private:
    std::string name_;
};

// Input/source operation: creates a leaf lazy tensor with no inputs.
class InputOp final : public Op {
public:
    InputOp() : Op("input") {}
};

// Binary operation identified by its name, e.g. "add" or "mul".
class BinaryOp final : public Op {
public:
    explicit BinaryOp(std::string name) : Op(std::move(name)) {}
};

inline const BinaryOp add{"add"};
inline const BinaryOp sub{"sub"};
inline const BinaryOp mul{"mul"};
inline const BinaryOp div{"div"};

} // namespace cutest
