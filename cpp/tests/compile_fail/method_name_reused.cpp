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
    using tapeout_methods = tapeout::methods<tapeout::event<&Node::on>, tapeout::event<&Node::on_reset>>;
#else
    void on(Reset, Value);
    using tapeout_methods = tapeout::methods<tapeout::event<static_cast<void (Node::*)(Set, Value)>(&Node::on)>,
                                             tapeout::event<static_cast<void (Node::*)(Reset, Value)>(&Node::on)>>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
