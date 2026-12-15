#include <tapeout/node_rules.hpp>

namespace cf {

struct Gain {
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::In<double, "input">, tapeout::In<double, "gain">, tapeout::Out<double, "output">);
#else
    static void compute(tapeout::In<double, "input">, double, tapeout::Out<double, "output">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Gain, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Gain, "fixture.hpp");

static_assert(tapeout::check_node<cf::Gain>());
