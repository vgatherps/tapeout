#pragma once

#include <tapeout/node.hpp>

namespace dup_first {

struct Pass {
    static void compute(tapeout::In<double, "input"> input, tapeout::Out<double, "output"> output) {
        output.set(*input);
    }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Pass, compute)>;
};

}  // namespace dup_first

namespace dup_second {

struct Pass {
    static void compute(tapeout::In<double, "input"> input, tapeout::Out<double, "output"> output) {
        output.set(*input);
    }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Pass, compute)>;
};

}  // namespace dup_second

TAPEOUT_TYPE(dup_first::Pass, "nodes/duplicate.hpp");
TAPEOUT_TYPE(dup_second::Pass, "nodes/duplicate.hpp");
