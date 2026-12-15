#include "nodes/basic.hpp"

void call(tapeout::In<double, "a"> a, double& output) {
#ifdef TAPEOUT_CF_CONTROL
    const double b = 2.0;
    tapeout_test::Add::compute(a, tapeout::In<double, "b">{b}, tapeout::EphemeralOut<double, "output">{output});
#else
    tapeout_test::Add::compute(a, tapeout::EphemeralOut<double, "output">{output});
#endif
}
