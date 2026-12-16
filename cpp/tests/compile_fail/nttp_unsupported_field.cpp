#include <tapeout/node_rules.hpp>

namespace cf {

struct BadNttpStruct {
#ifdef TAPEOUT_CF_CONTROL
    std::int64_t count;
#else
    int count;
#endif
};

template <BadNttpStruct Cfg>
struct UsesNttpStruct {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) {
        y.set(*x + static_cast<double>(Cfg.count));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, UsesNttpStruct, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::BadNttpStruct, "fixture.hpp");
TAPEOUT_TEMPLATE(cf::UsesNttpStruct, "fixture.hpp", tapeout::Nttp<cf::BadNttpStruct, "cfg">);

static_assert(tapeout::check_node<cf::UsesNttpStruct<cf::BadNttpStruct{}>>());
