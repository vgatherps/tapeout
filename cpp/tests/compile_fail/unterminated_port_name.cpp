#include <tapeout/port.hpp>

#ifdef TAPEOUT_CF_CONTROL
constexpr char name[] = "bid";
#else
constexpr char name[] = {'b', 'i', 'd'};
#endif

std::string_view registered_name() { return tapeout::In<double, name>::port_name; }
