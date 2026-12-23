#include <tapeout/node_rules.hpp>

struct Node {
    static Node init(tapeout::ListIn<double, "xs", 3>);
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::ListIn<double, "xs", 3>);
#else
    static void compute(tapeout::ListIn<double, "xs", 4>);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init), TAPEOUT_METHOD(compute, Node, compute)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
