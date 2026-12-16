#include <tapeout/node_rules.hpp>

namespace cf {

template <float K>
struct MismatchedNttp {
    static constexpr MismatchedNttp init(tapeout::ConstOut<float, "output"> out);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, MismatchedNttp, init)>;
};

template <float K>
constexpr MismatchedNttp<K> MismatchedNttp<K>::init(tapeout::ConstOut<float, "output"> out) {
    out.set(K);
    return {};
}

}  // namespace cf

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TEMPLATE(cf::MismatchedNttp, "fixture.hpp", tapeout::Nttp<float, "k">);
#else
TAPEOUT_TEMPLATE(cf::MismatchedNttp, "fixture.hpp", tapeout::Nttp<double, "k">);
#endif

static_assert(tapeout::check_node<cf::MismatchedNttp<0.0f>>());
