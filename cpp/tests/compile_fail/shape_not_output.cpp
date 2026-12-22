#include <tapeout/node_rules.hpp>

struct Node {
    static void compute(tapeout::In<tapeout::Vector<double>, "samples">, tapeout::Out<tapeout::Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "nodes.like_x">>;
#else
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"samples", "nodes.like_x">>;
#endif
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
