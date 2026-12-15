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
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
#else
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Other, step)>;
#endif
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
