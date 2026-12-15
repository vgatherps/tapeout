#include <tapeout/type.hpp>

struct Point { double x, y; };

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(Point, "fixture.hpp", TAPEOUT_FIELD(Point, x), TAPEOUT_FIELD(Point, y));
#else
TAPEOUT_TYPE(Point, "fixture.hpp", TAPEOUT_FIELD(Point, x), TAPEOUT_FIELD(Point, x));
#endif
