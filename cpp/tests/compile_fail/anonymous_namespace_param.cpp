#include <tapeout/node_rules.hpp>

#ifdef TAPEOUT_CF_CONTROL
namespace cf {
#else
namespace {
#endif

struct Settings {
    double initial;
};

}  // namespace

namespace cf {

struct Node {
    double value;
    static Node init(tapeout::Param<Settings, "settings"> settings, tapeout::Out<double, "value"> value) {
        value.set(settings->initial);
        return {settings->initial};
    }
    using tapeout_methods = tapeout::methods<tapeout::init<&Node::init>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
