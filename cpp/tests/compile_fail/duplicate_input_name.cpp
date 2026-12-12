#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::In<double, "a">, tapeout::In<double, "b">, tapeout::In<double, "c">);
#else
    static void compute(tapeout::In<double, "a">, tapeout::In<double, "b">, tapeout::In<double, "a">);
#endif
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
