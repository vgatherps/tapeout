#include <tapeout/node_rules.hpp>

namespace cf {

struct Settings {
    double initial;
};

struct Node {
    static Node init(tapeout::Param<Settings, "settings">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

}  // namespace cf

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(cf::Settings, "fixture.hpp");
#endif
TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
