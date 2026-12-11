#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
#else
    using tapeout_methods = tapeout::methods<tapeout::compute<static_cast<decltype(&Node::compute)>(nullptr)>>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
