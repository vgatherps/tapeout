#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double held;
    void on_set(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
#ifdef TAPEOUT_CF_CONTROL
    void on_add(tapeout::EventIn<double, "add">, tapeout::Out<double, "value">);
#else
    void on_add(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
#endif
    using tapeout_methods = tapeout::methods<tapeout::event<&Node::on_set>, tapeout::event<&Node::on_add>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
