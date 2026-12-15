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
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

}  // namespace my

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(my::lambda_settings, "fixture.hpp");
#else
TAPEOUT_TYPE(my::lambda, "fixture.hpp");
#endif
TAPEOUT_TYPE(my::Node, "fixture.hpp");

static_assert(tapeout::check_node<my::Node>());
