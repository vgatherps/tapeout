#include <tapeout/node_rules.hpp>

namespace cf {

#ifdef TAPEOUT_CF_CONTROL
#define NODE Pass
#else
#define NODE pass
#endif

struct NODE {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, NODE, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::NODE, "fixture.hpp");

static_assert(tapeout::check_node<cf::NODE>());
