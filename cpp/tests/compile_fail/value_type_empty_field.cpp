#include <tapeout/node_rules.hpp>

#include <cmath>
#include <limits>
#include <type_traits>

namespace cf {

struct HasUnit {
    double x;
#ifdef TAPEOUT_CF_CONTROL
    double u;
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

TAPEOUT_TYPE(cf::HasUnit, "fixture.hpp", TAPEOUT_FIELD(cf::HasUnit, x), TAPEOUT_FIELD(cf::HasUnit, u));

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<HasUnit, "sample">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
