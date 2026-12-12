#include <tapeout/registry.hpp>

namespace dup_first {

struct Pass {
    static void compute(tapeout::In<double, "input"> input, tapeout::Out<double, "output"> output) {
        output.set(*input);
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&Pass::compute>>;
};

}  // namespace dup_first

namespace dup_second {

struct Pass {
    static void compute(tapeout::In<double, "input"> input, tapeout::Out<double, "output"> output) {
        output.set(*input);
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&Pass::compute>>;
};

}  // namespace dup_second

static const tapeout::Register<dup_first::Pass> first;
static const tapeout::Register<dup_second::Pass> second;
