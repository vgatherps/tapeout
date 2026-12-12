#include <tapeout/node_rules.hpp>

namespace cf {

struct Settings {
#ifdef TAPEOUT_CF_CONTROL
    double initial;
#else
    double lambda;
#endif
};

struct Node {
    double value;
    static Node init(tapeout::Param<Settings, "settings">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
