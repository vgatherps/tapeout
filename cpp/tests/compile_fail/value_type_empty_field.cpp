#include <tapeout/node_rules.hpp>

#include <cmath>
#include <limits>
#include <type_traits>

namespace cf {

struct HasUnit {
    double x;
#ifdef TAPEOUT_CF_CONTROL
    double y;
#else
    tapeout::Unit u;
#endif
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::HasUnit> {
    static cf::HasUnit invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN(), {}}; }
    static void invalidate(cf::HasUnit& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::HasUnit& v) noexcept { return !std::isnan(v.x); }
};

template <>
struct tapeout::Fields<cf::HasUnit> : std::true_type {};

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<HasUnit, "sample">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
