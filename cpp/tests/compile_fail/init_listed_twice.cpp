#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double held;
    static Node init(tapeout::Out<double, "value">);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
#else
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>, tapeout::init<&Node::init>>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
