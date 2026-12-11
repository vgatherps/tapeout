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

#ifndef TAPEOUT_CF_CONTROL
template <>
struct tapeout::Fields<cf::Tagged> : std::true_type {};
#endif

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<Tagged, "tagged">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
