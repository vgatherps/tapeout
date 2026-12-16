#include <tapeout/node_rules.hpp>

namespace cf {

template <double Gain>
struct CollidingNttp {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) {
        y.set(*x * Gain);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CollidingNttp, compute)>;
};

}  // namespace cf

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TEMPLATE(cf::CollidingNttp, "fixture.hpp", tapeout::Nttp<double, "gain">);
#else
TAPEOUT_TEMPLATE(cf::CollidingNttp, "fixture.hpp", tapeout::Nttp<double, "x">);
#endif

static_assert(tapeout::check_node<cf::CollidingNttp<1.0>>());
