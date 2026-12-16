#include <tapeout/node_rules.hpp>

namespace cf {

template <double K>
struct StatefulConst {
#ifndef TAPEOUT_CF_CONTROL
    double state;
#endif
    static constexpr StatefulConst init(tapeout::ConstOut<double, "output"> out);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, StatefulConst, init)>;
};

template <double K>
constexpr StatefulConst<K> StatefulConst<K>::init(tapeout::ConstOut<double, "output"> out) {
    out.set(K);
    return {};
}

}  // namespace cf

TAPEOUT_TEMPLATE(cf::StatefulConst, "fixture.hpp", tapeout::Nttp<double, "k">);

static_assert(tapeout::check_node<cf::StatefulConst<0.0>>());
