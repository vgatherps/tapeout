#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Value = double;
#else
using Value = tapeout::Matrix<double>;
#endif

void compute(tapeout::EventOut<Value, "y">) {}
