#include <tapeout/node_rules.hpp>

#include <cstdint>

namespace cf {

union Bits {
    double real;
    std::uint64_t raw;
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::Bits> {
    static cf::Bits invalid() noexcept { return {.raw = 0}; }
    static void invalidate(cf::Bits& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Bits& v) noexcept { return v.raw != 0; }
};

#ifndef TAPEOUT_CF_CONTROL
template <>
inline constexpr std::string_view tapeout::cpp_name<cf::Bits> = "cf::Bitz";
#endif

namespace cf {

struct Node {
    static void compute(tapeout::Out<Bits, "bits">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
