#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Value = double;
#else
using Value = tapeout::Vector<double, 2>;
#endif

void compute(tapeout::EphemeralOut<Value, "y">) {}
