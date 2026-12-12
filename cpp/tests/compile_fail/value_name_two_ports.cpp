#include "value_name_two_ports.hpp"

namespace cf {

struct Node {
    static void on_bid(tapeout::EventIn<double, "bid_price">, tapeout::Out<bid::Price, "bid">);
    static void on_ask(tapeout::EventIn<double, "ask_price">, tapeout::Out<ask::Price, "ask">);
    using tapeout_methods = tapeout::methods<tapeout::event<&Node::on_bid>, tapeout::event<&Node::on_ask>>;
};

}  // namespace cf

static_assert(tapeout::check_node<cf::Node>());
