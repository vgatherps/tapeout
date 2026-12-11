#include <tapeout/port.hpp>

#include <utility>

void wire() {
    const double stored = 1.0;
#ifdef TAPEOUT_CF_CONTROL
    tapeout::In<double, "a"> input = stored;
#else
    tapeout::In<double, "a"> input = std::move(stored);
#endif
    (void)input;
}
