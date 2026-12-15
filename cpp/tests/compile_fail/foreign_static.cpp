#include <tapeout/node_rules.hpp>

namespace cf {

struct Other {
    static void step();
};

struct Node {
    static void step();
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, step)>;
#else
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Other, step)>;
#endif
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
