#include <tapeout/type.hpp>

struct Settings { double initial; };
struct Other { double initial; };

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(Settings, "fixture.hpp", TAPEOUT_FIELD(Settings, initial));
#else
TAPEOUT_TYPE(Settings, "fixture.hpp", TAPEOUT_FIELD(Other, initial));
#endif
