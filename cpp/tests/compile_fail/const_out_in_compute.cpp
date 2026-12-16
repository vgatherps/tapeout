#include <tapeout/node_rules.hpp>

namespace cf {

template <double K>
struct BadConstOut {
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::Out<double, "output">);
#else
    static void compute(tapeout::ConstOut<double, "output">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, BadConstOut, compute)>;
};

}  // namespace cf

TAPEOUT_TEMPLATE(cf::BadConstOut, "fixture.hpp", tapeout::Nttp<double, "k">);

static_assert(tapeout::check_node<cf::BadConstOut<0.0>>());
