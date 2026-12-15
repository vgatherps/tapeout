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

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(cf::Bits, "fixture.hpp");
#endif

namespace cf {

struct Node {
    static void compute(tapeout::Out<Bits, "bits">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
