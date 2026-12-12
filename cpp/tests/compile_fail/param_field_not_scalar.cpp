#include <tapeout/node_rules.hpp>

#include <cstdint>

namespace cf {

struct Settings {
    double initial;
#ifdef TAPEOUT_CF_CONTROL
    std::int64_t steps;
#else
    int steps;
#endif
};

struct Node {
    double value;
    static Node init(tapeout::Param<Settings, "settings">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
