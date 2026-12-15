#include <tapeout/type.hpp>

struct Point {
    double x;
    double length() const;
};

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(Point, "fixture.hpp", TAPEOUT_FIELD(Point, x));
#else
TAPEOUT_TYPE(Point, "fixture.hpp", TAPEOUT_FIELD(Point, length));
#endif
