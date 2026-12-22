#include <tapeout/node_rules.hpp>

struct Node {
    static void compute(tapeout::In<tapeout::Vector<double, 4>, "x">);
#ifdef TAPEOUT_CF_CONTROL
    using Shape = tapeout::Vector<double, 4>;
#else
    using Shape = tapeout::Matrix<double, 4, 1>;
#endif
    static void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::In<Shape, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute), TAPEOUT_METHOD(event, Node, on_tick)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
