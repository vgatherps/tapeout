#pragma once

#include <tapeout/node.hpp>

namespace tapeout {

struct RuntimeConstantF32 {
    static RuntimeConstantF32 init(Param<float, "value"> value, Out<float, "output"> output) {
        output.set(*value);
        return {};
    }
    using tapeout_methods = methods<TAPEOUT_METHOD(init, RuntimeConstantF32, init)>;
};

struct RuntimeConstantF64 {
    static RuntimeConstantF64 init(Param<double, "value"> value, Out<double, "output"> output) {
        output.set(*value);
        return {};
    }
    using tapeout_methods = methods<TAPEOUT_METHOD(init, RuntimeConstantF64, init)>;
};

template <float Value>
struct ConstantF32 {
    static constexpr ConstantF32 init(ConstOut<float, "output"> output) {
        output.set(Value);
        return {};
    }
    using tapeout_methods = methods<TAPEOUT_METHOD(init, ConstantF32, init)>;
};

template <double Value>
struct ConstantF64 {
    static constexpr ConstantF64 init(ConstOut<double, "output"> output) {
        output.set(Value);
        return {};
    }
    using tapeout_methods = methods<TAPEOUT_METHOD(init, ConstantF64, init)>;
};

}  // namespace tapeout

TAPEOUT_TYPE(tapeout::RuntimeConstantF32, "tapeout/constant.hpp");
TAPEOUT_TYPE(tapeout::RuntimeConstantF64, "tapeout/constant.hpp");
TAPEOUT_TEMPLATE(tapeout::ConstantF32, "tapeout/constant.hpp", tapeout::Nttp<float, "value">);
TAPEOUT_TEMPLATE(tapeout::ConstantF64, "tapeout/constant.hpp", tapeout::Nttp<double, "value">);
