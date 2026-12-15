#pragma once

#include <tapeout/value.hpp>

#include <cstdint>

namespace describe_fixture {
using Count = std::int64_t;
}

template <>
struct tapeout::ValueSpec<describe_fixture::Count> {
    static std::int64_t invalid() noexcept { return -1; }
    static void invalidate(std::int64_t& v) noexcept { v = invalid(); }
    static bool is_valid(const std::int64_t& v) noexcept { return v >= 0; }
};

TAPEOUT_TYPE(describe_fixture::Count, "nodes/count.hpp");
