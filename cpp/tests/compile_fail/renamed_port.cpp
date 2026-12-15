#include "nodes/basic.hpp"

void call(tapeout::In<double, "a"> a, const double& b, double& output) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout_test::Add::compute(a, tapeout::In<double, "b">{b}, tapeout::EphemeralOut<double, "output">{output});
#else
    tapeout_test::Add::compute(a, tapeout::In<double, "bb">{b}, tapeout::EphemeralOut<double, "output">{output});
#endif
}
