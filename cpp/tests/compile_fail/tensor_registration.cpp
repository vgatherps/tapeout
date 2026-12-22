#include <tapeout/registry.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Input = double;
#else
using Input = tapeout::Vector<double, 2>;
#endif

struct Node {
    static void compute(tapeout::In<Input, "x">) {}
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
tapeout::Register<Node> registration;
