#include <tapeout/node_rules.hpp>

namespace cf {

struct Base {
    double count;
    void compute();
};

struct Node : Base {
#ifdef TAPEOUT_CF_CONTROL
    void compute();
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
