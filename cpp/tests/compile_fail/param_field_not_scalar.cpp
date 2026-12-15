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
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Settings, "fixture.hpp");
TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
