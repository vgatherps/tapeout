#include <tapeout/node_rules.hpp>

#include <array>

namespace cf {

struct PairStruct {
    double first;
    double second;
};

#ifdef TAPEOUT_CF_CONTROL
using Pair = PairStruct;
#else
using Pair = std::array<double, 2>;
#endif

}  // namespace cf

#ifndef TAPEOUT_CF_CONTROL
template <>
inline constexpr std::string_view tapeout::cpp_name<cf::Pair> = "Pair";
#endif

namespace cf {

struct Node {
    double value;
    static Node init(tapeout::Param<Pair, "pair">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
