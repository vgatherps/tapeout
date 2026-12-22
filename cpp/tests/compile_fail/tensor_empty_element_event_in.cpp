#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Element = float;
#else
using Element = tapeout::Unit;
#endif

void on_x(tapeout::EventIn<tapeout::Vector<Element, 2>, "x">) {}
