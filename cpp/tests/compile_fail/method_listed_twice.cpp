#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double held;
    void on_set(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<tapeout::event<&Node::on_set>>;
#else
    using tapeout_methods = tapeout::methods<tapeout::event<&Node::on_set>, tapeout::event<&Node::on_set>>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
