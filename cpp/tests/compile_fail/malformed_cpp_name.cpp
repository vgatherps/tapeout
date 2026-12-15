#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

template <class T>
struct Box {};
using BoxInt = Box<int>;
#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(BoxInt, "fixture.hpp");
#else
TAPEOUT_TYPE(Box<int>, "fixture.hpp");
#endif
TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
