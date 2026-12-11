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

template <>
struct tapeout::Fields<cf::Inner> : std::true_type {};
template <>
struct tapeout::Fields<cf::Sample> : std::true_type {};

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<Sample, "sample">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
