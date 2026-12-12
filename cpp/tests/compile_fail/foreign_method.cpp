#include <tapeout/node_rules.hpp>

namespace cf {

struct Other {
    double gain;
    void step(tapeout::In<double, "input">, tapeout::Out<double, "output">);
};

struct Node {
    double gain;
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
#else
    using tapeout_methods = tapeout::methods<tapeout::compute<&Other::step>>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
