#include "nodes/basic.hpp"

void call(tapeout::In<double, "a"> a, tapeout::Out<double, "output"> output) {
#ifdef TAPEOUT_CF_CONTROL
    const double b = 2.0;
    tapeout_test::Add::compute(a, tapeout::In<double, "b">{b}, output);
#else
    tapeout_test::Add::compute(a, output);
#endif
}
