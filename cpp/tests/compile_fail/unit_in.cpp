#include <tapeout/port.hpp>

void wire() {
    const tapeout::Unit tick{};
#ifdef TAPEOUT_CF_CONTROL
    const tapeout::EventIn<tapeout::Unit, "tick"> port = tick;
#else
    const tapeout::In<tapeout::Unit, "tick"> port = tick;
#endif
    (void)port;
}
