#include "nodes/basic.hpp"

void call(tapeout::In<double, "a"> a, const double& b, tapeout::Out<double, "output"> output) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout_test::Add::compute(a, tapeout::In<double, "b">{b}, output);
#else
    tapeout_test::Add::compute(a, tapeout::In<double, "bb">{b}, output);
#endif
}
