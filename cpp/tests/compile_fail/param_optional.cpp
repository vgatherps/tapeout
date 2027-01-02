#include <tapeout/node_rules.hpp>

#include <optional>

namespace cf {

#ifdef TAPEOUT_CF_CONTROL
struct Config {
    std::optional<double> limit;
};
#else
using Config = std::optional<double>;
#endif

struct Node {
    static Node init(tapeout::Param<Config, "config">, tapeout::Out<double, "value">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Node, init)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Config, "fixture.hpp");
TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
