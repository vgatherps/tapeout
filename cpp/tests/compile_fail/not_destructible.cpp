#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double value;
#ifndef TAPEOUT_CF_CONTROL
    ~Node() = delete;
#endif
    static Node init(tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
