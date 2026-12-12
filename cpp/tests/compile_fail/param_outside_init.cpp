#include <tapeout/node_rules.hpp>

namespace cf {

struct Scale {
#ifdef TAPEOUT_CF_CONTROL
    static void compute(tapeout::In<double, "factor">, tapeout::In<double, "input">, tapeout::Out<double, "output">);
#else
    static void compute(tapeout::Param<double, "factor">, tapeout::In<double, "input">, tapeout::Out<double, "output">);
#endif
    using tapeout_methods = tapeout::methods<tapeout::compute<&Scale::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Scale>());
