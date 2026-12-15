#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
#else
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute), TAPEOUT_METHOD(compute, Node, compute)>;
#endif
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
