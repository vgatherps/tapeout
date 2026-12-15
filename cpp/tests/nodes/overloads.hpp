#pragma once

#include "sample.hpp"

#include <tapeout/node.hpp>

namespace overloads {

struct Adjust {
    using Initial = tapeout::Param<double, "initial">;
    using Input = tapeout::In<Sample, "input">;
    using Output = tapeout::Out<double, "result">;

    double bias;
    static Adjust zero(Initial initial) { return {*initial}; }
    static Adjust zero() { return {}; }
    void apply(Input, Output out) & { out.set(-1); }
    void apply(Input input, Output out) const & noexcept {
        if (const auto* sample = input.valid_ref()) {
            out.set(sample->value + bias);
        } else {
            out.invalidate();
        }
    }

    using tapeout_methods = tapeout::methods<
        TAPEOUT_OVERLOAD(init, Adjust, zero, Adjust (*)(Initial)),
        TAPEOUT_OVERLOAD(compute, Adjust, apply, void (Adjust::*)(Input, Output) const & noexcept)>;
};

}  // namespace overloads

TAPEOUT_TYPE(overloads::Adjust, "nodes/overloads.hpp");
