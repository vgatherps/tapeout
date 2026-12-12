#include <tapeout/port.hpp>

void wire() {
    double payload = 0.0;
    bool fired = false;
#ifdef TAPEOUT_CF_CONTROL
    tapeout::EventOut<double, "event"> out{payload, fired};
#else
    tapeout::EventOut<double, "event"> out{payload, {fired}};
#endif
    out.trigger();
}
