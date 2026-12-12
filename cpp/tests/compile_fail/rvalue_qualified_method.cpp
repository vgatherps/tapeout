#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double gain;
#ifdef TAPEOUT_CF_CONTROL
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">) &;
#else
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">) &&;
#endif
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
