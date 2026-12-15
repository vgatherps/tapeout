#include <tapeout/port.hpp>

struct Sample {
    double value;
#ifndef TAPEOUT_CF_CONTROL
    Sample& operator=(const Sample&) = delete;
#endif
};

template <>
struct tapeout::ValueSpec<Sample> {
    static Sample invalid() noexcept { return {-1.0}; }
    static void invalidate(Sample& v) noexcept { v.value = -1.0; }
    static bool is_valid(const Sample& v) noexcept { return v.value >= 0.0; }
};

void write(tapeout::EphemeralOut<Sample, "sample"> output) { output.invalidate(); }
