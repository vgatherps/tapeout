#include <tapeout/node_rules.hpp>

#ifdef TAPEOUT_CF_CONTROL
namespace cf {
#else
namespace {
#endif

struct Node {
    static void compute(tapeout::In<double, "input"> input, tapeout::Out<double, "output"> output) {
        output.set(*input);
    }
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace

#ifdef TAPEOUT_CF_CONTROL
using cf::Node;
#endif

static_assert(tapeout::check_node<Node>());
