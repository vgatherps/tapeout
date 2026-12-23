#include <tapeout/port.hpp>

#include <cstdint>

void wire(const double* base) {
#ifdef TAPEOUT_CF_CONTROL
    constexpr std::uint32_t at[4]{};
#else
    constexpr std::uint32_t at[3]{};
#endif
    (void)tapeout::ListIn<double, "xs", 4>{base, at};
}
