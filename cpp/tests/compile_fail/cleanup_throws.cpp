#include <tapeout/node_rules.hpp>

struct Node {
    int count;
    void compute();
#ifdef TAPEOUT_CF_CONTROL
    void cleanup() noexcept;
#else
    void cleanup();
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute),
                                             TAPEOUT_METHOD(cleanup, Node, cleanup)>;
};

TAPEOUT_TYPE(Node, "fixture.hpp");
static_assert(tapeout::check_node<Node>());
