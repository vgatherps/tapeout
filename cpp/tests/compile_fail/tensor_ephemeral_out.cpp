#include "nodes/tensors.hpp"

#ifdef TAPEOUT_CF_CONTROL
using Element = double;
#else
using Element = tapeout_test::Vec<2>;
#endif

void compute(tapeout::EphemeralOut<tapeout::Vector<Element, 2>, "y">) {}
