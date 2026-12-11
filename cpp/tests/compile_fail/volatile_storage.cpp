#include <tapeout/port.hpp>

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    double a = 1.0;
#else
    volatile double a = 1.0;
#endif
    tapeout::In<double, "a"> input = a;
    (void)input;
}
