#include <tapeout/port.hpp>

struct Price {
    double value;
};

#ifdef TAPEOUT_CF_CONTROL
template <>
struct tapeout::ValueSpec<Price> {
    static Price invalid() noexcept { return {-1.0}; }
    static void invalidate(Price& v) noexcept { v = invalid(); }
    static bool is_valid(const Price& p) noexcept { return p.value >= 0.0; }
};
#endif

void wire() {
    const Price stored{1.0};
    const tapeout::In<Price, "price"> in = stored;
    (void)in;
}
