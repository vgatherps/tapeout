#pragma once

#include <tapeout/node_rules.hpp>

#include <string_view>
#include <type_traits>

namespace cf {

struct Inner {
    double amount;
};

struct Sample {
    Inner inner;
};

}  // namespace cf

template <>
struct tapeout::ValueSpec<cf::Inner> {
    static cf::Inner invalid() noexcept { return {tapeout::Value<double>::invalid()}; }
    static void invalidate(cf::Inner& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Inner& v) noexcept { return tapeout::Value<double>::is_valid(v.amount); }
};

TAPEOUT_TYPE(cf::Inner, "fixture.hpp", TAPEOUT_FIELD(cf::Inner, amount));

template <>
struct tapeout::ValueSpec<cf::Sample> {
#ifndef TAPEOUT_CF_CONTROL
    static constexpr std::string_view name = cf::invalid_name;
#endif
    static cf::Sample invalid() noexcept { return {tapeout::Value<cf::Inner>::invalid()}; }
    static void invalidate(cf::Sample& v) noexcept { v = invalid(); }
    static bool is_valid(const cf::Sample& v) noexcept { return tapeout::Value<cf::Inner>::is_valid(v.inner); }
};

TAPEOUT_TYPE(cf::Sample, "fixture.hpp", TAPEOUT_FIELD(cf::Sample, inner));

namespace cf {

struct Node {
    static void compute(tapeout::In<double, "input">, tapeout::Out<Sample, "sample">);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Node, compute)>;
};

}  // namespace cf

TAPEOUT_TYPE(cf::Node, "fixture.hpp");

static_assert(tapeout::check_node<cf::Node>());
