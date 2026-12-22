#include <tapeout/node_rules.hpp>

struct Node {
    static void compute(tapeout::Out<tapeout::Vector<double>, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
    using Size = tapeout::Shape<"y", "nodes.size">;
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_shapes = tapeout::shapes<Size>;
#else
    using tapeout_shapes = Size;
#endif
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
