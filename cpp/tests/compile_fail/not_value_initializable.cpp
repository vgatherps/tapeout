#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
#ifndef TAPEOUT_CF_CONTROL
    explicit Node(double initial) : total(initial) {}
#endif
    double total;
    void on_input(tapeout::EventIn<double, "input">, tapeout::Out<double, "output">);
    using OnInput = TAPEOUT_METHOD(event, Node, on_input);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<OnInput>;
#else
    // Initialization fails first. Don't diagnose the duplicate during cross-method checks.
    using tapeout_methods = tapeout::methods<OnInput, OnInput>;
#endif
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
