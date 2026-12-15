#include <tapeout/node_rules.hpp>

namespace cf {

struct Latch {
    double held;

#ifdef TAPEOUT_CF_CONTROL
    void on_set(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
#else
    void on_set(tapeout::In<double, "set">, tapeout::Out<double, "value">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Latch, on_set)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Latch, "fixture.hpp");

static_assert(tapeout::check_node<cf::Latch>());
