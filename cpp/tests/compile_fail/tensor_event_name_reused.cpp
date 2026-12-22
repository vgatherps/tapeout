#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    using Samples = tapeout::Vector<double>;
    static void on_set(tapeout::EventIn<Samples, "set">);
#ifdef TAPEOUT_CF_CONTROL
    static void on_add(tapeout::EventIn<Samples, "add">);
#else
    static void on_add(tapeout::EventIn<Samples, "set">);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Node, on_set), TAPEOUT_METHOD(event, Node, on_add)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
