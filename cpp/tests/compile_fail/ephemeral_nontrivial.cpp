#include <tapeout/port.hpp>

struct Sample {
#ifdef TAPEOUT_CF_CONTROL
    double value;
#else
    double value = 0.0;
#endif
};

template <>
struct tapeout::ValueSpec<Sample> {
    static Sample invalid() noexcept { return {-1.0}; }
    static void invalidate(Sample& v) noexcept { v = invalid(); }
    static bool is_valid(const Sample& v) noexcept { return v.value >= 0.0; }
};

void write(tapeout::EphemeralOut<Sample, "sample"> output) { output.set({2.0}); }
