#include <tapeout/port.hpp>

void wire() {
    double payload = 0.0;
    bool fired = false;
#ifdef TAPEOUT_CF_CONTROL
    tapeout::EventOut<double> out{payload, fired};
#else
    tapeout::EventOut<double> out{payload, {fired}};
#endif
    out.trigger();
}
