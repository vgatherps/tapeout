#include <tapeout/node_rules.hpp>

namespace cf {

template <double K>
struct ConstOutPlusCompute {
    static constexpr ConstOutPlusCompute init(tapeout::ConstOut<double, "output"> out);
#ifdef TAPEOUT_CF_CONTROL
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstOutPlusCompute, init)>;
#else
    static void compute(tapeout::In<double, "x">, tapeout::Out<double, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstOutPlusCompute, init),
                                             TAPEOUT_METHOD(compute, ConstOutPlusCompute, compute)>;
#endif
};

template <double K>
constexpr ConstOutPlusCompute<K> ConstOutPlusCompute<K>::init(tapeout::ConstOut<double, "output"> out) {
    out.set(K);
    return {};
}

}  // namespace cf

TAPEOUT_TEMPLATE(cf::ConstOutPlusCompute, "fixture.hpp", tapeout::Nttp<double, "k">);

static_assert(tapeout::check_node<cf::ConstOutPlusCompute<0.0>>());
