#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double gain;
    static Node init(tapeout::Param<double, "gain">, tapeout::Out<double, "output">);
#ifdef TAPEOUT_CF_CONTROL
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
#else
    void compute(tapeout::In<double, "gain">, tapeout::Out<double, "output">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init), TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
