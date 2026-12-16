#include <tapeout/describe.hpp>
#include <tapeout/node.hpp>

#include <cstddef>

namespace cf_alias_alt {

template <std::size_t N>
struct F {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        out.set(*x + static_cast<double>(N));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, F, compute)>;
};

}  // namespace cf_alias_alt

TAPEOUT_TEMPLATE(cf_alias_alt::F, "f.hpp", tapeout::Nttp<std::size_t, "n">);

#ifndef TAPEOUT_CF_CONTROL
namespace cf_alias_alt {
using FixedAlt = F<3>;
}  // namespace cf_alias_alt
TAPEOUT_TYPE(cf_alias_alt::FixedAlt, "f.hpp");
#endif

void check() { (void)tapeout::describe_family<cf_alias_alt::F>(); }
