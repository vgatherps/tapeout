#include <tapeout/port.hpp>

#include <utility>

using Matrix = tapeout::Matrix<double, 2, 3>;
#ifdef TAPEOUT_CF_CONTROL
using View = decltype(std::declval<Matrix>().col(0));
#else
using View = decltype(std::declval<Matrix>().row(0));
#endif

void compute(tapeout::In<View, "x">) {}
