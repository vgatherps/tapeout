#include <tapeout/node_rules.hpp>

struct Gains { double gain; };
#ifdef TAPEOUT_CF_CONTROL
using Settings = Gains;
#else
struct Settings : Gains {};
#endif
TAPEOUT_TYPE(Settings, "settings.hpp");

struct Scale {
    static Scale init(tapeout::Param<Settings, "settings">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Scale, init)>;
};
TAPEOUT_TYPE(Scale, "scale.hpp");

static_assert(tapeout::check_node<Scale>());
