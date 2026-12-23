#include <tapeout/node_rules.hpp>

struct Node {
    static void compute(tapeout::ListIn<double, "xs">);
#ifdef TAPEOUT_CF_CONTROL
    using Input = tapeout::ListIn<double, "xs">;
#else
    using Input = tapeout::In<double, "xs">;
#endif
    static void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, Input);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute), TAPEOUT_METHOD(event, Node, on_tick)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
