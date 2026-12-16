#include <tapeout/node_rules.hpp>

namespace cf {

template <double K>
struct MixedConstOut {
#ifdef TAPEOUT_CF_CONTROL
    static constexpr MixedConstOut init(tapeout::ConstOut<double, "output"> out);
#else
    static constexpr MixedConstOut init(tapeout::Param<double, "p"> p,
                                        tapeout::ConstOut<double, "output"> out);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, MixedConstOut, init)>;
};

#ifdef TAPEOUT_CF_CONTROL
template <double K>
constexpr MixedConstOut<K> MixedConstOut<K>::init(tapeout::ConstOut<double, "output"> out) {
    out.set(K);
    return {};
}
#else
template <double K>
constexpr MixedConstOut<K> MixedConstOut<K>::init(tapeout::Param<double, "p"> p,
                                                  tapeout::ConstOut<double, "output"> out) {
    out.set(*p + K);
    return {};
}
#endif

}  // namespace cf

TAPEOUT_TEMPLATE(cf::MixedConstOut, "fixture.hpp", tapeout::Nttp<double, "k">);

static_assert(tapeout::check_node<cf::MixedConstOut<0.0>>());
