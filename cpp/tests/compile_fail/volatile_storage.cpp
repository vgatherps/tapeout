#include <tapeout/port.hpp>

struct Ports {
    tapeout::In<double> a;
};

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    double a = 1.0;
#else
    volatile double a = 1.0;
#endif
    const Ports ports{.a = a};
    (void)ports;
}
