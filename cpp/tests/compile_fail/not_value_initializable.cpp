#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
#ifndef TAPEOUT_CF_CONTROL
    explicit Node(double initial) : total(initial) {}
#endif
    double total;
    void on_input(tapeout::EventIn<double, "input">, tapeout::Out<double, "output">);
    using OnInput = tapeout::event<&Node::on_input>;
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<OnInput>;
#else
    // Initialization fails first. Don't diagnose the duplicate during cross-method checks.
    using tapeout_methods = tapeout::methods<OnInput, OnInput>;
#endif
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
