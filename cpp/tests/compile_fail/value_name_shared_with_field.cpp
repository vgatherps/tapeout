#include <tapeout/node_rules.hpp>

#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>

namespace cf {

struct Price {
    double value;
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::Price> {
#ifndef TAPEOUT_CF_CONTROL
    static constexpr std::string_view name = "F64";
#endif
    static cf::Price invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(cf::Price& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Price& v) noexcept { return !std::isnan(v.value); }
};

TAPEOUT_TYPE(cf::Price, "fixture.hpp", TAPEOUT_FIELD(cf::Price, value));

namespace cf {

struct Node {
    static void compute(tapeout::Out<Price, "price">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
