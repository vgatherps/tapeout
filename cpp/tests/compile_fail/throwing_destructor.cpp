#include <tapeout/node_rules.hpp>

struct Counter {
    int count = 0;
#ifndef TAPEOUT_CF_CONTROL
    ~Counter() noexcept(false) {}
#endif
    void compute(tapeout::Out<double, "count">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Counter, compute)>;
};
TAPEOUT_TYPE(Counter, "fixture.hpp");

static_assert(tapeout::check_node<Counter>());
