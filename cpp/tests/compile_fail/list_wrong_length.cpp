#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
void compute(tapeout::ListIn<double, "xs", 3>);
#else
void compute(tapeout::ListIn<double, "xs", 4>);
#endif

void wire(tapeout::ListIn<double, "xs", 3> xs) { compute(xs); }
