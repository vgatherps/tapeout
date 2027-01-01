#pragma once

#include <tapeout/node.hpp>

namespace bench {

struct Add {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "result"> result) {
        result.set(*a + *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Add, compute)>;
};

struct AddOutOfLine {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "result"> result);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AddOutOfLine, compute)>;
};

}  // namespace bench

TAPEOUT_TYPE(bench::Add, "nodes.hpp");
TAPEOUT_TYPE(bench::AddOutOfLine, "nodes.hpp");
