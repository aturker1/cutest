#include "cutest/op.h"
#include "cutest/tensor.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>

using cutest::BinaryOp;
using cutest::InputOp;
using cutest::LazyTensor;

template <typename F>
static bool throws_invalid(F&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    LazyTensor a(2, 3);

    assert((a.shape() == LazyTensor::Shape{1, 1, 2, 3}));
    assert((a.stride() == LazyTensor::Stride{6, 6, 3, 1}));
    assert(a.op().name() == "input");
    assert(dynamic_cast<const InputOp*>(&a.op()) != nullptr);
    assert(a.inputs().empty());

    assert(dynamic_cast<const BinaryOp*>(&cutest::add) != nullptr);
    assert(cutest::add.name() == "add");
    assert(cutest::sub.name() == "sub");
    assert(cutest::mul.name() == "mul");
    assert(cutest::div.name() == "div");

    LazyTensor same(2, 3);
    auto sum = a + same;
    assert(sum.shape() == a.shape());
    assert(sum.stride() == a.stride());
    assert(sum.op().name() == "add");
    assert(dynamic_cast<const BinaryOp*>(&sum.op()) != nullptr);
    assert(sum.inputs().size() == 2);
    assert(sum.inputs()[0].shape() == a.shape());
    assert(sum.inputs()[1].shape() == same.shape());
    assert((a - same).op().name() == "sub");
    assert((a * same).op().name() == "mul");
    assert((a / same).op().name() == "div");

    LazyTensor row(2, 1);
    assert((a + row).shape() == (LazyTensor::Shape{1, 1, 2, 3}));
    assert((row + a).shape() == (LazyTensor::Shape{1, 1, 2, 3}));

    auto chain = sum * a;
    assert(chain.op().name() == "mul");
    assert(chain.inputs()[0].op().name() == "add");
    LazyTensor other(4, 5);
    assert(throws_invalid([&] { (void)(a + other); }));

    LazyTensor copy = a;
    assert(copy.inputs().empty());
    assert(copy.shape() == a.shape());

    std::puts("PASS: LazyTensor holds shape, stride, input op, and inputs");
}
