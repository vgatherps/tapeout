#include <tapeout/node_rules.hpp>

struct Node {
    static void compute(tapeout::Out<tapeout::Vector<double>, "y">, tapeout::Out<tapeout::Vector<double>, "z">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
#ifdef TAPEOUT_CF_CONTROL
    using Second = tapeout::Shape<"z", "nodes.second">;
#else
    using Second = tapeout::Shape<"y", "nodes.second">;
#endif
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "nodes.first">, Second>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
