#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
#else
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">) const;
#endif
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
