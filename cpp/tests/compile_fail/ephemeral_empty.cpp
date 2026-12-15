#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using T = double;
#else
using T = tapeout::Unit;
#endif

void write(T& storage) {
    tapeout::EphemeralOut<T, "output"> output{storage};
    output.invalidate();
}
