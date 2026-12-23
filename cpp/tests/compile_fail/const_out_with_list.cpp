#include <tapeout/node_rules.hpp>

struct Node {
#ifdef TAPEOUT_CF_CONTROL
    static constexpr Node init(tapeout::ConstOut<double, "out"> out) {
#else
    static constexpr Node init(tapeout::ListIn<double, "xs">, tapeout::ConstOut<double, "out"> out) {
#endif
        out.set(1.0);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
