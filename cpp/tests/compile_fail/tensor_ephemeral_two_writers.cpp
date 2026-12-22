#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    using Samples = tapeout::Vector<double, 2>;
    static Node init(tapeout::EphemeralOut<Samples, "value">);
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::EphemeralOut<Samples, "other">);
#else
    static void compute(tapeout::EphemeralOut<Samples, "value">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init), TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
