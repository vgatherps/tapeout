#include <tapeout/node_rules.hpp>

namespace cf {

template <double A, double B>
struct DupNttp {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) {
        y.set(*x * A + B);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DupNttp, compute)>;
};

}  // namespace cf

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TEMPLATE(cf::DupNttp, "fixture.hpp", tapeout::Nttp<double, "a">, tapeout::Nttp<double, "b">);
#else
TAPEOUT_TEMPLATE(cf::DupNttp, "fixture.hpp", tapeout::Nttp<double, "a">, tapeout::Nttp<double, "a">);
#endif

static_assert(tapeout::check_node<cf::DupNttp<1.0, 2.0>>());
