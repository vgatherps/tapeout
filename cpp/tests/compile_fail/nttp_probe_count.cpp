#include <tapeout/type.hpp>

#ifdef TAPEOUT_CF_CONTROL
using Width = tapeout::Nttp<std::size_t, "width", 8, 16>;
#else
using Width = tapeout::Nttp<std::size_t, "width", 8>;
#endif

static_assert(sizeof(Width));
