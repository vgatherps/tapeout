#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Value = double;
#else
using Value = tapeout::Matrix<double, 2, 3>;
#endif

void init(tapeout::ConstOut<Value, "y">) {}
