#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(cf::Node, "fixture.hpp");
#else
TAPEOUT_TYPE(cf::Nodes, "fixture.hpp");
#endif

static_assert(tapeout::check_node<cf::Node>());
