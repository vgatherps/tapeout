#include <tapeout/type.hpp>

struct Value { double x; };

#ifdef TAPEOUT_CF_CONTROL
TAPEOUT_TYPE(Value, "nodes/value.hpp");
#else
TAPEOUT_TYPE(Value, "nodes/../value.hpp");
#endif
