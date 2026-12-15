#pragma once

#include <tapeout/node_rules.hpp>

#include <string_view>
#include <type_traits>

namespace cf {

namespace bid {
struct Price {
    double value;
};
}  // namespace bid

namespace ask {
struct Price {
    double value;
};
}  // namespace ask

template <class Price>
struct PriceSpec {
    static Price invalid() noexcept { return {tapeout::Value<double>::invalid()}; }
    static void invalidate(Price& v) noexcept { v = invalid(); }
    static bool is_valid(const Price& v) noexcept { return tapeout::Value<double>::is_valid(v.value); }
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::bid::Price> : cf::PriceSpec<cf::bid::Price> {};
template <>
struct tapeout::ValueSpec<cf::ask::Price> : cf::PriceSpec<cf::ask::Price> {
#ifdef TAPEOUT_CF_CONTROL
    static constexpr std::string_view name = "AskPrice";
#endif
};

TAPEOUT_TYPE(cf::bid::Price, "fixture.hpp", TAPEOUT_FIELD(cf::bid::Price, value));
TAPEOUT_TYPE(cf::ask::Price, "fixture.hpp", TAPEOUT_FIELD(cf::ask::Price, value));
