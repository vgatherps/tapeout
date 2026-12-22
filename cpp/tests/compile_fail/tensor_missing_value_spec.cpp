#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Element = double;
#else
using Element = int;
#endif

void compute(tapeout::In<tapeout::Matrix<Element>, "x">) {}
