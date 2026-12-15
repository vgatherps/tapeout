#include <tapeout/node_rules.hpp>

#include <limits>
#include <type_traits>

namespace cf {

struct Cup {
#ifdef TAPEOUT_CF_CONTROL
    double cafe;
#else
    double café;
#endif
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::Cup> {
    static cf::Cup invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(cf::Cup& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Cup&) noexcept { return true; }
};

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(cf::Cup, "fixture.hpp", TAPEOUT_FIELD(cf::Cup, cafe));
#else
TAPEOUT_TYPE(cf::Cup, "fixture.hpp", TAPEOUT_FIELD(cf::Cup, café));
#endif

namespace cf {

struct Node {
    static void compute(tapeout::Out<Cup, "cup">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
