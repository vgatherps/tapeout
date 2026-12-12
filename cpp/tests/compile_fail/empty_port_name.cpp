#include <tapeout/port.hpp>

void wire() {
    const double a = 1.0;
#ifdef TAPEOUT_CF_CONTROL
    const tapeout::In<double, "a"> input{a};
#else
    const tapeout::In<double, ""> input{a};
#endif
    (void)input;
}
