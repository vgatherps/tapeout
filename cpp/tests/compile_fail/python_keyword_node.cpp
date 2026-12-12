#include <tapeout/node_rules.hpp>

namespace cf {

#ifdef TAPEOUT_CF_CONTROL
#define NODE Pass
#else
#define NODE pass
#endif

struct NODE {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&NODE::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::NODE>());
