#include <tapeout/node_rules.hpp>

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<double, "output">);
    using tapeout_methods = tapeout::methods<tapeout::compute<&Node::compute>>;
};

}  // namespace cf

#ifndef TAPEOUT_CF_CONTROL
template <>
inline constexpr std::string_view tapeout::cpp_name<cf::Node> = "cf::Node<>";
#endif

static_assert(tapeout::check_node<cf::Node>());
