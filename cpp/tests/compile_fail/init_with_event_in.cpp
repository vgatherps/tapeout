#include <tapeout/node_rules.hpp>

namespace cf {

struct Latch {
    double held;
#ifdef TAPEOUT_CF_CONTROL
    static Latch init(tapeout::Out<double, "value">);
#else
    static Latch init(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
#endif
    void on_set(tapeout::EventIn<double, "set">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<tapeout::init<&Latch::init>, tapeout::event<&Latch::on_set>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Latch>());
