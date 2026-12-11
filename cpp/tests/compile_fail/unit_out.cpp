#include <tapeout/port.hpp>

void wire() {
    tapeout::Unit tick{};
#ifdef TAPEOUT_CF_CONTROL
    bool fired = false;
    tapeout::EventOut<tapeout::Unit, "tick"> port{tick, fired};
    port.trigger();
#else
    tapeout::Out<tapeout::Unit, "tick"> port = tick;
    port.invalidate();
#endif
}
