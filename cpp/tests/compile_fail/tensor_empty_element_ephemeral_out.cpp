#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Element = double;
#else
using Element = tapeout::Unit;
#endif

void compute(tapeout::EphemeralOut<tapeout::Matrix<Element, 2, 2>, "y">) {}
