#include <tapeout/port.hpp>

struct Ports {
    tapeout::In<double> a;
};

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    const double a = 1.0;
    const Ports ports{.a = a};
#else
    const Ports ports{.a = 1.0};
#endif
    (void)ports;
}
