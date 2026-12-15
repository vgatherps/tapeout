#include <tapeout/node_rules.hpp>

struct Settings {
    double gain;
#ifdef TAPEOUT_CF_CONTROL
    double threshold;
#else
    double& threshold;
#endif
};
TAPEOUT_TYPE(Settings, "fixture.hpp");

struct Node {
    static Node init(tapeout::Param<Settings, "params">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};
TAPEOUT_TYPE(Node, "fixture.hpp");

static_assert(tapeout::check_node<Node>());
