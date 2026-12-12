#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    double held;
    void compute(tapeout::In<double, "input">, tapeout::Out<double, "v">);
#ifdef TAPEOUT_CF_CONTROL
    void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::Out<double, "v">);
#else
    void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::EventOut<double, "v">);
#endif
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>, tapeout::event<&Node::on_tick>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
