#include <tapeout/port.hpp>

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    const double a = 1.0;
#else
    const float a = 1.0f;
#endif
    tapeout::In<double, "a"> input = a;
    (void)input;
}
