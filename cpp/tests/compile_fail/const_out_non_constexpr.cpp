#include <tapeout/node_rules.hpp>

namespace cf {

template <double K>
struct NonConstexprConstOut {
#ifdef TAPEOUT_CF_CONTROL
    static constexpr NonConstexprConstOut init(tapeout::ConstOut<double, "output"> out);
#else
    static NonConstexprConstOut init(tapeout::ConstOut<double, "output"> out);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, NonConstexprConstOut, init)>;
};

#ifdef TAPEOUT_CF_CONTROL
template <double K>
constexpr NonConstexprConstOut<K> NonConstexprConstOut<K>::init(tapeout::ConstOut<double, "output"> out) {
    out.set(K);
    return {};
}
#else
template <double K>
NonConstexprConstOut<K> NonConstexprConstOut<K>::init(tapeout::ConstOut<double, "output"> out) {
    out.set(K);
    return {};
}
#endif

}  // namespace cf

TAPEOUT_TEMPLATE(cf::NonConstexprConstOut, "fixture.hpp", tapeout::Nttp<double, "k">);

static_assert(tapeout::check_node<cf::NonConstexprConstOut<0.0>>());
