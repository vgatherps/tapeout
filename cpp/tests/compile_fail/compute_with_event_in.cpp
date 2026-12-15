#include <tapeout/node_rules.hpp>

namespace cf {

struct Latch {
    double held;
    void on_set(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
#ifdef TAPEOUT_CF_CONTROL
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "doubled">);
#else
    void compute(tapeout::EventIn<double, "set">, tapeout::Out<double, "doubled">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Latch, on_set), TAPEOUT_METHOD(compute, Latch, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Latch, "fixture.hpp");

static_assert(tapeout::check_node<cf::Latch>());
