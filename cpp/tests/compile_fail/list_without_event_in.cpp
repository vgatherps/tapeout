#include <tapeout/node_rules.hpp>

struct Node {
#ifdef TAPEOUT_CF_CONTROL
    static void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::ListIn<double, "xs">);
#else
    static void on_tick(tapeout::ListIn<double, "xs">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Node, on_tick)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
