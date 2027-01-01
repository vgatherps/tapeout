#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/value.hpp>

#include <limits>
#include <string_view>
#include <type_traits>

TEST_CASE_TEMPLATE("NaN is the only invalid float", T, double, float) {
    using traits = tapeout::Value<T>;
    using limits = std::numeric_limits<T>;
    CHECK_FALSE(traits::is_valid(limits::quiet_NaN()));
    CHECK_FALSE(traits::is_valid(-limits::quiet_NaN()));
    CHECK_FALSE(traits::is_valid(limits::signaling_NaN()));
    CHECK_FALSE(traits::is_valid(traits::invalid()));
    CHECK(traits::is_valid(T(0)));
    CHECK(traits::is_valid(T(-0.0)));
    CHECK(traits::is_valid(T(1.5)));
    CHECK(traits::is_valid(limits::max()));
    CHECK(traits::is_valid(limits::lowest()));
    CHECK(traits::is_valid(limits::denorm_min()));
    CHECK(traits::is_valid(limits::infinity()));
    CHECK(traits::is_valid(-limits::infinity()));
}

TEST_CASE("Unit is always valid") {
    using Unit = tapeout::Value<tapeout::Unit>;
    CHECK(Unit::is_valid(tapeout::Unit{}));
    CHECK(Unit::is_valid(Unit::invalid()));
}

TEST_CASE_TEMPLATE("a floating point invalidation leaves a readable NaN", T, double, float) {
    T storage = 1;
    tapeout::Value<T>::invalidate(storage);
    CHECK_FALSE(tapeout::Value<T>::is_valid(storage));
}

static_assert(tapeout::Value<double>::name == "F64" && tapeout::Value<float>::name == "F32");
static_assert(tapeout::Value<tapeout::Unit>::name == "Unit");
static_assert(tapeout::Value<double>::always_loadable && !tapeout::Value<double>::has_fields);
static_assert(tapeout::Value<tapeout::Unit>::always_loadable && !tapeout::Value<tapeout::Unit>::pass_by_value);
static_assert(tapeout::Value<double>::pass_by_value && tapeout::Value<float>::pass_by_value);

namespace value_fixture {

struct Reading { double sample; };
struct Quote { double bid, ask; };
struct LargeByValue { double a, b, c; };
struct NonTrivialByValue {
    double v;
    NonTrivialByValue() = default;
    NonTrivialByValue(const NonTrivialByValue& other) noexcept : v(other.v) {}
};
struct MoveOnlyByValue {
    double v;
    MoveOnlyByValue() = default;
    MoveOnlyByValue(const MoveOnlyByValue&) = delete;
    MoveOnlyByValue(MoveOnlyByValue&&) = default;
    MoveOnlyByValue& operator=(const MoveOnlyByValue&) = delete;
    MoveOnlyByValue& operator=(MoveOnlyByValue&&) = default;
};
struct RuntimeName {};
struct PointerName {};
struct BadOptIn {};
struct FinalSpec {};
struct ThrowingIsValid {};
struct ThrowingDestructor { ~ThrowingDestructor() noexcept(false) {} };
struct WithoutInvalidate {};
struct ByValueInvalidate {};

}  // namespace value_fixture

using namespace value_fixture;

template <>
struct tapeout::ValueSpec<Reading> {
    static Reading invalid() noexcept { return {-1}; }
    static void invalidate(Reading& v) noexcept { v = invalid(); }
    static bool is_valid(const Reading& v) noexcept { return v.sample >= 0; }
};

template <>
struct tapeout::ValueSpec<Quote> {
    static constexpr std::string_view name = "Top";
    static Quote invalid() noexcept { return {-1, -1}; }
    static void invalidate(Quote& v) noexcept { v = invalid(); }
    static bool is_valid(const Quote& v) noexcept { return v.bid >= 0 && v.ask >= v.bid; }
};

TAPEOUT_TYPE(value_fixture::Reading, "value_test.cpp");
TAPEOUT_TYPE(value_fixture::Quote, "value_test.cpp", TAPEOUT_FIELD(Quote, bid), TAPEOUT_FIELD(Quote, ask));

template <> struct tapeout::AlwaysLoadable<Quote> : std::true_type {};
template <> struct tapeout::PassByValue<Quote> : std::true_type {};

static_assert(tapeout::Value<Reading>::name == "Reading");
static_assert(!tapeout::Value<Reading>::always_loadable && !tapeout::Value<Reading>::has_fields &&
              !tapeout::Value<Reading>::pass_by_value);
static_assert(tapeout::Value<Quote>::name == "Top");
static_assert(tapeout::Value<Quote>::always_loadable && tapeout::Value<Quote>::has_fields &&
              tapeout::Value<Quote>::pass_by_value);

TEST_CASE("custom ValueSpec invalidation and validity work for opaque and capability-composed types") {
    Reading reading{42};
    CHECK(tapeout::Value<Reading>::is_valid(reading));
    tapeout::Value<Reading>::invalidate(reading);
    CHECK_FALSE(tapeout::Value<Reading>::is_valid(reading));
    CHECK_FALSE(tapeout::Value<Quote>::is_valid(tapeout::Value<Quote>::invalid()));
}

template <class T>
struct ValidSpec {
    static T invalid() noexcept { return {}; }
    static void invalidate(T&) noexcept {}
    static bool is_valid(const T&) noexcept { return true; }
};

template <> struct tapeout::ValueSpec<LargeByValue> : ValidSpec<LargeByValue> {};
template <> struct tapeout::PassByValue<LargeByValue> : std::true_type {};
template <> struct tapeout::ValueSpec<NonTrivialByValue> : ValidSpec<NonTrivialByValue> {};
template <> struct tapeout::PassByValue<NonTrivialByValue> : std::true_type {};
template <> struct tapeout::ValueSpec<MoveOnlyByValue> : ValidSpec<MoveOnlyByValue> {};
template <> struct tapeout::PassByValue<MoveOnlyByValue> : std::true_type {};

template <>
struct tapeout::ValueSpec<RuntimeName> : ValidSpec<RuntimeName> {
    static inline const std::string_view name = "RuntimeName";
};
template <>
struct tapeout::ValueSpec<PointerName> : ValidSpec<PointerName> {
    static constexpr const char* name = "PointerName";
};
template <> struct tapeout::ValueSpec<FinalSpec> final : ValidSpec<FinalSpec> {};
template <> struct tapeout::ValueSpec<BadOptIn> : ValidSpec<BadOptIn> {};
template <> struct tapeout::AlwaysLoadable<BadOptIn> : std::integral_constant<int, 1> {};
template <>
struct tapeout::ValueSpec<ThrowingIsValid> : ValidSpec<ThrowingIsValid> {
    static bool is_valid(const ThrowingIsValid&) { return true; }
};
template <> struct tapeout::ValueSpec<ThrowingDestructor> : ValidSpec<ThrowingDestructor> {};
template <>
struct tapeout::ValueSpec<WithoutInvalidate> {
    static WithoutInvalidate invalid() noexcept { return {}; }
    static bool is_valid(const WithoutInvalidate&) noexcept { return true; }
};
template <>
struct tapeout::ValueSpec<ByValueInvalidate> : ValidSpec<ByValueInvalidate> {
    static void invalidate(ByValueInvalidate) noexcept {}
};

struct Incomplete;
static_assert(!tapeout::ValueType<Incomplete>);
static_assert(!tapeout::ValueType<int>);
static_assert(!tapeout::ValueType<LargeByValue>);
static_assert(!tapeout::ValueType<NonTrivialByValue>);
static_assert(std::is_trivially_copyable_v<MoveOnlyByValue>);
static_assert(!tapeout::ValueType<MoveOnlyByValue>);
static_assert(!tapeout::ValueType<WithoutInvalidate>);
static_assert(!tapeout::ValueType<ThrowingIsValid>);
static_assert(!tapeout::ValueType<ThrowingDestructor>);
static_assert(!tapeout::ValueType<ByValueInvalidate>);
static_assert(!tapeout::ValueType<RuntimeName>);
static_assert(!tapeout::ValueType<PointerName>);
static_assert(!tapeout::ValueType<BadOptIn>);
static_assert(!tapeout::ValueType<FinalSpec>);
