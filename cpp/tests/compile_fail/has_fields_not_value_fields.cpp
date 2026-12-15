#include <tapeout/node_rules.hpp>

#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>

namespace cf {

struct Tagged {
    std::string_view tag;
    double value;
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::Tagged> {
    static cf::Tagged invalid() noexcept { return {"", std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(cf::Tagged& v) noexcept { v.value = std::numeric_limits<double>::quiet_NaN(); }
    static bool is_valid(const cf::Tagged& v) noexcept { return !std::isnan(v.value); }
};

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(cf::Tagged, "fixture.hpp");
#else
TAPEOUT_TYPE(cf::Tagged, "fixture.hpp", TAPEOUT_FIELD(cf::Tagged, tag), TAPEOUT_FIELD(cf::Tagged, value));
#endif

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<Tagged, "tagged">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
