#include <tapeout/node_rules.hpp>

#include <cstdint>

namespace cf {

#ifdef TAPEOUT_CF_CONTROL
using Steps = std::int64_t;
#else
using Steps = int;
#endif

struct Node {
    Steps steps;
    static Node init(tapeout::Param<Steps, "steps">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
