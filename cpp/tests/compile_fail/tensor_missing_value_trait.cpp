#include "value_name_two_ports.hpp"

struct Price {
    double value;
};

template <>
struct tapeout::ValueSpec<Price> : cf::PriceSpec<Price> {};

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(Price, "fixture.hpp");
#endif

struct Node {
    static void compute(tapeout::In<tapeout::Vector<Price, 2>, "x">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
