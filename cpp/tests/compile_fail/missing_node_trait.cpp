#include <tapeout/node_rules.hpp>

struct Node {
    static void compute();
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(Node, "fixture.hpp");
#endif

static_assert(tapeout::check_node<Node>());
