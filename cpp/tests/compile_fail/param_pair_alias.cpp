#include <tapeout/node_rules.hpp>

#include <utility>

namespace cf {

struct PairStruct {
    double first;
    double second;
};

#ifdef TAPEOUT_CF_CONTROL
using Pair = PairStruct;
#else
using Pair = std::pair<double, double>;
#endif

}  // namespace cf

TAPEOUT_TYPE(cf::Pair, "fixture.hpp");

namespace cf {

struct Node {
    double value;
    static Node init(tapeout::Param<Pair, "pair">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
