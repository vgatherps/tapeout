#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Element = double;
#else
using Element = const double;
#endif

void compute(tapeout::EphemeralOut<tapeout::Matrix<Element>, "y">) {}
