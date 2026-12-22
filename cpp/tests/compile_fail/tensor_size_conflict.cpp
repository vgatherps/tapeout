#include <tapeout/node_rules.hpp>

struct Node {
    static void compute(tapeout::Out<tapeout::Matrix<double, 2, 3>, "y">);
#ifdef TAPEOUT_CF_CONTROL
    using Shape = tapeout::Matrix<double, 2, 3>;
#else
    using Shape = tapeout::Matrix<double, 3, 2>;
#endif
    static void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::Out<Shape, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute), TAPEOUT_METHOD(event, Node, on_tick)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
