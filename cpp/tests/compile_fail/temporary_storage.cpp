#include <tapeout/port.hpp>

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    const double a = 1.0;
    tapeout::In<double, "a"> input = a;
#else
    tapeout::In<double, "a"> input = 1.0;
#endif
    (void)input;
}
