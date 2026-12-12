#include <tapeout/node_rules.hpp>

namespace my {

#ifdef TAPEOUT_CF_CONTROL
struct lambda_settings {
#else
struct lambda {
#endif
    double x;
};

#ifdef TAPEOUT_CF_CONTROL
using Settings = lambda_settings;
#else
using Settings = lambda;
#endif

struct Node {
    double value;
    static Node init(tapeout::Param<Settings, "settings">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
};

}  // namespace my

static_assert(tapeout::check_node<my::Node>());
