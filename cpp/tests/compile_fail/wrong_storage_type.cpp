#include <tapeout/port.hpp>

struct Ports {
    tapeout::In<double> a;
};

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    const double a = 1.0;
#else
    const float a = 1.0f;
#endif
    const Ports ports{.a = a};
    (void)ports;
}
