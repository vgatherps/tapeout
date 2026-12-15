#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double held;
    using Set = tapeout::EventIn<double, "set">;
    using Reset = tapeout::EventIn<double, "reset">;
    using Value = tapeout::Out<double, "value">;

    void on(Set, Value);
#ifdef TAPEOUT_CF_CONTROL
    void on_reset(Reset, Value);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Node, on), TAPEOUT_METHOD(event, Node, on_reset)>;
#else
    void on(Reset, Value);
    using tapeout_methods = tapeout::methods<TAPEOUT_OVERLOAD(event, Node, on, void (Node::*)(Set, Value)),
                                             TAPEOUT_OVERLOAD(event, Node, on, void (Node::*)(Reset, Value))>;
#endif
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
