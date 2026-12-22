#include "value_name_two_ports.hpp"

namespace a {
struct S { double value; };
}
namespace b {
struct S { double value; };
}

template <>
struct tapeout::ValueSpec<a::S> : cf::PriceSpec<a::S> {};
template <>
struct tapeout::ValueSpec<b::S> : cf::PriceSpec<b::S> {
#ifdef TAPEOUT_CF_CONTROL
    static constexpr std::string_view name = "Other";
#endif
};

TAPEOUT_TYPE(a::S, "fixture.hpp");
TAPEOUT_TYPE(b::S, "fixture.hpp");

struct Node {
    static void compute(tapeout::In<tapeout::Vector<a::S, 2>, "x">, tapeout::Out<b::S, "y">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
