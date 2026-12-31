#pragma once

#include <tapeout/algebraic.hpp>
#include <tapeout/node.hpp>

#include <cmath>

namespace tapeout_test {

struct AlgebraicAdd {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "out"> out) {
        out.set(tapeout::Algebraic(*a) + *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AlgebraicAdd, compute)>;
};

struct AlgebraicSubtract {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "out"> out) {
        TAPEOUT_ALGEBRAIC
        out.set(*a - *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AlgebraicSubtract, compute)>;
};

struct OrderedAdd {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "out"> out) {
        out.set(*a + *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, OrderedAdd, compute)>;
};

struct CheckNumber {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "input_ok"> input_ok,
                        tapeout::Out<double, "result_ok"> result_ok) {
        TAPEOUT_ALGEBRAIC
        input_ok.set(x.is_valid());
        result_ok.set(!std::isnan(*x * 2.0));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CheckNumber, compute)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::AlgebraicAdd, "nodes/algebraic.hpp");
TAPEOUT_TYPE(tapeout_test::AlgebraicSubtract, "nodes/algebraic.hpp");
TAPEOUT_TYPE(tapeout_test::OrderedAdd, "nodes/algebraic.hpp");
TAPEOUT_TYPE(tapeout_test::CheckNumber, "nodes/algebraic.hpp");
