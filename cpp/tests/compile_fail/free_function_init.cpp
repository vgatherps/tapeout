#include <tapeout/node_rules.hpp>

namespace cf {

struct Node;

Node make(tapeout::Out<double, "value">);

struct Node {
    double value;
    static Node init(tapeout::Out<double, "value">);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
#else
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, make)>;
#endif
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
