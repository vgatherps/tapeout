#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double gain;
#ifdef TAPEOUT_CF_CONTROL
    void compute(tapeout::In<double, "input">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
#else
    void operator[](tapeout::In<double, "input">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::operator[]>>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
