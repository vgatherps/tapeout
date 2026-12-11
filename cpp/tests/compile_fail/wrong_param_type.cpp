#include <tapeout/port.hpp>

void wire() {
#ifdef TAPEOUT_CF_CONTROL
    const double initial = 1.0;
#else
    const float initial = 1.0f;
#endif
    const tapeout::Param<double, "gain"> param = initial;
    (void)param;
}
