#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
#ifdef TAPEOUT_CF_CONTROL
    static Node init(tapeout::Out<double, "value">);
    static void compute(tapeout::Out<double, "value">);
#else
    static Node init(tapeout::EphemeralOut<double, "value">);
    static void compute(tapeout::EphemeralOut<double, "value">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init), TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
