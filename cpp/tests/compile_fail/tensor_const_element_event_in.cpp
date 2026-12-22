#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Element = float;
#else
using Element = const float;
#endif

void on_x(tapeout::EventIn<tapeout::Matrix<Element, 2>, "x">) {}
