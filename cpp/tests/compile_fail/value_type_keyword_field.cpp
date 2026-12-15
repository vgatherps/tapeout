#include <tapeout/node_rules.hpp>

#include <cmath>
#include <limits>
#include <type_traits>

namespace cf {

struct Inner {
    double amount;
};

struct Sample {
#ifdef TAPEOUT_CF_CONTROL
    Inner inner;
#else
    Inner from;
#endif
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::Inner> {
    static cf::Inner invalid() noexcept { return {std::numeric_limits<double>::quiet_NaN()}; }
    static void invalidate(cf::Inner& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Inner& i) noexcept { return !std::isnan(i.amount); }
};

template <>
struct tapeout::ValueSpec<cf::Sample> {
    static cf::Sample invalid() noexcept { return {}; }
    static void invalidate(cf::Sample& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Sample&) noexcept { return true; }
};

TAPEOUT_TYPE(cf::Inner, "fixture.hpp", TAPEOUT_FIELD(cf::Inner, amount));
#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(cf::Sample, "fixture.hpp", TAPEOUT_FIELD(cf::Sample, inner));
#else
TAPEOUT_TYPE(cf::Sample, "fixture.hpp", TAPEOUT_FIELD(cf::Sample, from));
#endif

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<Sample, "sample">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
