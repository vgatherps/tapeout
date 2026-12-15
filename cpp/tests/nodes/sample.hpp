#pragma once

#include <tapeout/value.hpp>

namespace overloads {

struct Sample {
    double value;
    Sample& operator=(const Sample&) = delete;
};

}  // namespace overloads

TAPEOUT_TYPE(overloads::Sample, "nodes/sample.hpp");

template <>
struct tapeout::ValueSpec<overloads::Sample> {
    static overloads::Sample invalid() noexcept { return {-1}; }
    static void invalidate(overloads::Sample& v) noexcept { v.value = -1; }
    static bool is_valid(const overloads::Sample& v) noexcept { return v.value >= 0; }
};

