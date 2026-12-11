#include <tapeout/port.hpp>

#include <utility>

struct Ports {
    tapeout::In<double> a;
};

void wire() {
    const double stored = 1.0;
#ifdef TAPEOUT_CF_CONTROL
    const Ports ports{.a = stored};
#else
    const Ports ports{.a = std::move(stored)};
#endif
    (void)ports;
}
