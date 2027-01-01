#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/structs.hpp"

#include <tapeout/detail/verify_node.hpp>
#include <tapeout/port.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace port_fixture {

struct Reading { int count; };
struct SmallPoint { double x, y; };
struct HiddenAddress {
    double value;
    const HiddenAddress* operator&() const { return nullptr; }
    HiddenAddress* operator&() { return nullptr; }
};
struct MoveOnly { std::unique_ptr<int> value; };
struct ThrowingCopy { std::string text; };
struct CopyWithoutMove {
    double value;
    explicit CopyWithoutMove(double v) : value(v) {}
    explicit CopyWithoutMove(const CopyWithoutMove&) = default;
    CopyWithoutMove(CopyWithoutMove&&) = delete;
    CopyWithoutMove& operator=(const CopyWithoutMove&) = default;
};
struct Settings { double gain; std::string label; };
struct Flags { bool enabled : 1; bool verbose; };
struct Checked {
    double value;
    Checked() = default;
    explicit Checked(double v) : value(v) {
        if (v < 0.0) throw v;
    }
};

}  // namespace port_fixture

using namespace port_fixture;

template <>
struct tapeout::ValueSpec<Reading> {
    static Reading invalid() noexcept { return {-1}; }
    static void invalidate(Reading& v) noexcept { v = invalid(); }
    static bool is_valid(const Reading& r) noexcept { return r.count >= 0; }
};

template <>
struct tapeout::ValueSpec<SmallPoint> {
    static SmallPoint invalid() noexcept { return {-1.0, -1.0}; }
    static void invalidate(SmallPoint& v) noexcept { v.x = -1.0; }
    static bool is_valid(const SmallPoint& p) noexcept { return p.x >= 0.0 && p.y >= 0.0; }
};
template <> struct tapeout::PassByValue<SmallPoint> : std::true_type {};

template <>
struct tapeout::ValueSpec<Checked> {
    static Checked invalid() noexcept { return {}; }
    static void invalidate(Checked& v) noexcept { v.value = 0.0; }
    static bool is_valid(const Checked& v) noexcept { return v.value > 0.0; }
};

template <>
struct tapeout::ValueSpec<HiddenAddress> {
    static HiddenAddress invalid() noexcept { return {-1.0}; }
    static void invalidate(HiddenAddress& v) noexcept { v.value = -1.0; }
    static bool is_valid(const HiddenAddress& v) noexcept { return v.value >= 0.0; }
};
template <> struct tapeout::AlwaysLoadable<HiddenAddress> : std::true_type {};

template <>
struct tapeout::ValueSpec<MoveOnly> {
    static MoveOnly invalid() noexcept { return {}; }
    static void invalidate(MoveOnly& v) noexcept { v.value.reset(); }
    static bool is_valid(const MoveOnly& v) noexcept { return v.value != nullptr; }
};

template <>
struct tapeout::ValueSpec<ThrowingCopy> {
    static ThrowingCopy invalid() noexcept { return {}; }
    static void invalidate(ThrowingCopy& v) noexcept { v.text.clear(); }
    static bool is_valid(const ThrowingCopy& v) noexcept { return !v.text.empty(); }
};

template <>
struct tapeout::ValueSpec<CopyWithoutMove> {
    static CopyWithoutMove invalid() noexcept { return CopyWithoutMove{-1.0}; }
    static void invalidate(CopyWithoutMove& v) noexcept { v.value = -1.0; }
    static bool is_valid(const CopyWithoutMove& v) noexcept { return v.value >= 0.0; }
};

template <class P> concept HasGet = requires(P& p) { p.get(); };
template <class P> concept HasDeref = requires(P& p) { *p; };
template <class P> concept AllowsUncheckedRead = HasGet<P> || HasDeref<P>;
template <class P> concept HasValidCopy = requires(const P& p) { p.valid_copy(); };
template <class P, class T> concept HasSet = requires(P& p, const T& v) { p.set(v); };
template <class P, class T> concept HasEmplace = requires(P& p, const T& v) { p.emplace(v); };
enum class Side { bid, ask };
static_assert(!HasEmplace<tapeout::EphemeralOut<double, "price">, Side>);

// Exposing BBO's fields must not grant unchecked access to invalid books.
static_assert(!AllowsUncheckedRead<tapeout::In<tapeout_test::BBO, "bbo">>);
static_assert(!AllowsUncheckedRead<tapeout::EventIn<tapeout_test::BBO, "bbo">>);

static_assert(tapeout::In<double, "bid">::port_name == "bid");
static_assert(!std::is_convertible_v<tapeout::In<double, "bid">, tapeout::In<double, "ask">>);
static_assert(!std::is_convertible_v<tapeout::Out<double, "bid">, tapeout::Out<double, "ask">>);
static_assert(!std::is_convertible_v<tapeout::EventOut<double, "bid">, tapeout::EventOut<double, "ask">>);
static_assert(!std::is_convertible_v<tapeout::Param<double, "bid">, tapeout::Param<double, "ask">>);
static_assert(!std::is_convertible_v<double&, tapeout::In<double, "bid">>);
static_assert(!std::is_convertible_v<double&, tapeout::Out<double, "bid">>);
static_assert(!std::is_convertible_v<const double&, tapeout::Param<double, "bid">>);

static_assert(sizeof(tapeout::In<double, "input">) == sizeof(double) &&
              sizeof(tapeout::In<SmallPoint, "point">) == sizeof(SmallPoint) &&
              sizeof(tapeout::In<Reading, "input">) == sizeof(const Reading*));
static_assert(sizeof(tapeout::Out<double, "output">) == sizeof(double*) &&
              sizeof(tapeout::EphemeralOut<SmallPoint, "point">) == sizeof(SmallPoint*) &&
              sizeof(tapeout::EventOut<double, "event">) == sizeof(double*) + sizeof(bool*) &&
              sizeof(tapeout::Param<bool, "enabled">) == sizeof(bool));
static_assert(std::is_trivially_copy_constructible_v<tapeout::In<double, "input">> &&
              std::is_trivially_copy_constructible_v<tapeout::In<Reading, "input">> &&
              std::is_trivially_copy_constructible_v<tapeout::Out<double, "output">> &&
              std::is_trivially_copy_constructible_v<tapeout::EventOut<double, "event_out">>);
static_assert(!std::is_copy_assignable_v<tapeout::In<double, "input">> &&
              !std::is_copy_assignable_v<tapeout::Out<double, "output">> &&
              !std::is_copy_assignable_v<tapeout::EventOut<double, "event_out">>);

template <class P>
concept CanBorrowTemporary = requires { std::declval<P>().get(); } || requires { *std::declval<P>(); } ||
                             requires { std::declval<P>().valid_ref(); } || requires { std::declval<P>().operator->(); };

static_assert(!CanBorrowTemporary<tapeout::In<double, "input">>);
static_assert(!CanBorrowTemporary<const tapeout::EventIn<float, "event">>);
static_assert(!CanBorrowTemporary<tapeout::In<SmallPoint, "point">>);
static_assert(!CanBorrowTemporary<tapeout::Param<Settings, "settings">>);

template <class P> concept CanIndex = requires(const P& p) { p[0]; };
template <class P> concept CanCopyMember = requires(const P& p) { p.valid_copy(0); };
template <class P> concept CanIterate = requires(const P& p) { p.begin(); p.end(); };

using Prices = tapeout::ListIn<double, "prices">;
using ThreePrices = tapeout::ListIn<double, "prices", 3>;
using Vectors = tapeout::ListIn<tapeout::Vector<double>, "xs">;
using TwoVectors = tapeout::ListIn<tapeout::Vector<double>, "xs", 2>;
static_assert(std::ranges::input_range<const Vectors>);
static_assert(sizeof(ThreePrices) == 2 * sizeof(void*) && sizeof(TwoVectors) == 2 * sizeof(void*));
static_assert(std::is_trivially_copyable_v<ThreePrices> && std::is_trivially_copyable_v<Prices> &&
              std::is_trivially_copyable_v<TwoVectors> && std::is_trivially_copyable_v<Vectors>);
static_assert(!std::is_copy_assignable_v<ThreePrices> && !std::is_copy_assignable_v<Prices> &&
              !std::is_copy_assignable_v<TwoVectors> && !std::is_copy_assignable_v<Vectors>);
static_assert(!CanIterate<Prices> && !CanIndex<tapeout::ListIn<MoveOnly, "xs">>);
static_assert(!CanCopyMember<tapeout::ListIn<MoveOnly, "xs">> && !CanCopyMember<Vectors>);
static_assert(std::is_same_v<decltype(std::declval<Prices>()[0]), const double&>);
static_assert(std::is_same_v<decltype(std::declval<Vectors>()[0]), tapeout::In<tapeout::Vector<double>, "xs">>);
static_assert(tapeout::detail::port_matches<ThreePrices, Prices> && tapeout::detail::port_matches<TwoVectors, Vectors>);
static_assert(!tapeout::detail::port_matches<ThreePrices, tapeout::ListIn<double, "prices", 4>> &&
              !tapeout::detail::port_matches<Prices, ThreePrices>);

static_assert(noexcept(std::declval<tapeout::Out<double, "output">&>().set(1.0)));
static_assert(!noexcept(std::declval<tapeout::Out<ThrowingCopy, "output">&>().set(std::declval<const ThrowingCopy&>())));

TEST_CASE("a scalar list sums valid members and skips NaN") {
    struct Board { double first, missing, last; };
    Board b{1, tapeout::Value<double>::invalid(), 5};
    constexpr std::uint32_t offsets[]{offsetof(Board, first), offsetof(Board, missing), offsetof(Board, last)};
    const Prices prices = ThreePrices{&b, offsets};
    double total = 0;
    for (std::size_t i = 0; i < prices.size(); ++i) {
        if (prices.is_valid(i)) total += prices[i];
    }
    CHECK(total == 6);
    CHECK(prices.valid_ref(2) == &b.last);
    CHECK_FALSE(prices.valid_copy(1));
    const auto copy = prices.valid_copy(0);
    b.first = 9;
    CHECK(copy == 1);
    CHECK(prices[0] == 9);
}

TEST_CASE("fixed and open scalar or tensor lists accept one member or none") {
    static constexpr double value = 7;
    static constexpr std::uint32_t at[]{0};
    constexpr tapeout::ListIn<double, "prices", 1> one{&value, at};
    constexpr tapeout::ListIn<double, "prices", 0> none{&value, {}};
    static_assert(one.size() == 1 && !one.empty() && none.empty() && none.size() == 0);
    const Prices open = one;
    const Prices empty = none;
    CHECK(one[0] == 7);
    REQUIRE(open.size() == 1);
    CHECK(open[0] == 7);
    CHECK(empty.empty());

    const tapeout::ListIn<tapeout::Vector<double>, "xs", 0> no_vecs{&value, {}};
    const Vectors open_vecs = no_vecs;
    CHECK(no_vecs.empty());
    CHECK(open_vecs.begin() == open_vecs.end());
}

TEST_CASE("a scalar list borrows non-copyable members through valid_ref") {
    MoveOnly value{std::make_unique<int>(8)};
    constexpr std::uint32_t at[]{0};
    const tapeout::ListIn<MoveOnly, "xs", 1> xs{&value, at};
    CHECK(xs.valid_ref(0) == &value);
    value.value.reset();
    CHECK(xs.valid_ref(0) == nullptr);
}

TEST_CASE("a vector list preserves each member's length and validity during iteration") {
    struct Board { double a[2], b[3]; };
    Board board{{1, 2}, {3, tapeout::Value<double>::invalid(), 5}};
    constexpr tapeout::detail::ListTensor<1> at[]{{offsetof(Board, a), {2}}, {offsetof(Board, b), {3}}};
    const Vectors xs = TwoVectors{&board, at};
    REQUIRE(xs.size() == 2);
    CHECK(xs[0].size() == 2);
    CHECK(xs[1].size() == 3);
    CHECK_FALSE(xs[1].is_valid(1));
    double sum = 0;
    for (auto x : xs) sum += x[x.size() - 1];
    CHECK(sum == 7);
    const tapeout::ListIn<tapeout::Vector<double, 2>, "xs", 1> first{&board, std::span{at}.first<1>()};
    CHECK(first[0][1] == 2);
}

TEST_CASE("a matrix list fixes two rows but keeps each column count") {
    struct Board { double a[4], b[6]; };
    Board board{{1, 2, 3, 4}, {5, 6, 7, 8, 9, 10}};
    constexpr tapeout::detail::ListTensor<2> at[]{{offsetof(Board, a), {2, 2}}, {offsetof(Board, b), {2, 3}}};
    using Rows = tapeout::Matrix<double, 2>;
    const tapeout::ListIn<Rows, "m"> m = tapeout::ListIn<Rows, "m", 2>{&board, at};
    CHECK(m[0].cols() == 2);
    CHECK(m[1].cols() == 3);
    CHECK(m[0](1, 1) == 4);
    CHECK(m[1](1, 2) == 10);
    const tapeout::ListIn<tapeout::Matrix<double>, "m", 2> dynamic{&board, at};
    CHECK(dynamic[1](1, 2) == 10);
    const tapeout::ListIn<tapeout::Matrix<double, std::dynamic_extent, 3>, "m", 1> cols{
        &board, std::span{at}.last<1>()};
    CHECK(cols[0].rows() == 2);
}

TEST_CASE("PassByValue read ports snapshot values directly") {
    double storage = 1.5;
    CHECK(tapeout::In<double, "input">{storage}.valid_copy() == 1.5);
    const tapeout::In<double, "input"> in{storage};
    CHECK(in.get() == 1.5);
    CHECK(*in == 1.5);
    CHECK(in.is_valid());
    REQUIRE(in.valid_ref() != nullptr);
    CHECK(*in.valid_ref() == 1.5);
    storage = 2.5;
    CHECK(*in == 1.5);

    const double invalid = tapeout::Value<double>::invalid();
    const tapeout::In<double, "input"> invalid_in{invalid};
    CHECK(invalid_in.valid_ref() == nullptr);
    CHECK_FALSE(invalid_in.valid_copy().has_value());

    SmallPoint point{3.0, 4.0};
    const tapeout::In<SmallPoint, "point"> point_in{point};
    point = {9.0, 9.0};
    REQUIRE(point_in.valid_ref() != nullptr);
    CHECK(point_in.valid_ref()->x == 3.0);
    CHECK(point_in.valid_ref()->y == 4.0);
    REQUIRE(point_in.valid_copy().has_value());
    CHECK(point_in.valid_copy()->x == 3.0);
    CHECK_FALSE(HasGet<tapeout::In<SmallPoint, "point">>);
}

TEST_CASE("reference-backed and write ports bind real storage even with overloaded operator&") {
    HiddenAddress storage{1.5};
    bool fired = false;
    CHECK(tapeout::In<HiddenAddress, "input">{storage}.valid_ref() == std::addressof(storage));
    CHECK(std::addressof(*tapeout::In<HiddenAddress, "input">{storage}) == std::addressof(storage));
    const tapeout::In<HiddenAddress, "input"> in{storage};
    tapeout::Out<HiddenAddress, "output"> out{storage};
    tapeout::EventOut<HiddenAddress, "event_out"> event_out{storage, fired};
    CHECK(std::addressof(in.get()) == std::addressof(storage));
    CHECK(std::addressof(*out) == std::addressof(storage));
    CHECK(std::addressof(*event_out) == std::addressof(storage));
    storage.value = 2.5;
    CHECK((*in).value == 2.5);
    CHECK(in.is_valid());
    out.invalidate();
    CHECK(in.valid_ref() == nullptr);
    CHECK(in.get().value == -1.0);
}

TEST_CASE("EventIn shares ReadPort behavior for snapshot, reference, and const storage") {
    double storage = 4.0;
    const tapeout::EventIn<double, "event_in"> snapshot{storage};
    storage = 9.0;
    CHECK(*snapshot == 4.0);
    const tapeout::EventIn<double, "event_in"> from_port{snapshot.get()};
    CHECK(from_port.get() == 4.0);

    HiddenAddress ref{1.5};
    const tapeout::EventIn<HiddenAddress, "event_in"> live{ref};
    CHECK(std::addressof(live.get()) == std::addressof(ref));
    ref.value = 2.5;
    CHECK((*live).value == 2.5);
}

TEST_CASE("Out writes the storage it was built from and invalidate makes it invalid") {
    double storage = 0.0;
    tapeout::Out<double, "output"> out{storage};
    out.set(3.0);
    CHECK(storage == 3.0);
    *out = 4.0;
    CHECK(storage == 4.0);
    CHECK(tapeout::In<double, "input">{storage}.is_valid());
    out.invalidate();
    CHECK_FALSE(tapeout::In<double, "input">{storage}.is_valid());
    out.set(5.0);
    CHECK(tapeout::In<double, "input">{storage}.is_valid());
}

TEST_CASE("Out invalidates in place while EphemeralOut replaces the whole value") {
    using Persistent = tapeout::Out<SmallPoint, "point">;
    static_assert(HasDeref<Persistent>);
    SmallPoint saved{3.0, 4.0};
    Persistent{saved}.invalidate();
    CHECK(saved.x == -1.0);
    CHECK(saved.y == 4.0);

    using Output = tapeout::EphemeralOut<SmallPoint, "point">;
    static_assert(!std::is_copy_constructible_v<Output> && !std::is_move_constructible_v<Output>);
    static_assert(!HasDeref<Output> && !HasGet<Output>);
    SmallPoint storage;
    Output{storage}.set({3.0, 4.0});
    CHECK(storage.x == 3.0);
    CHECK(storage.y == 4.0);
    Output{storage}.invalidate();
    CHECK(storage.x == -1.0);
    CHECK(storage.y == -1.0);
}

TEST_CASE("EphemeralOut invalidation replaces every field of every tensor element") {
    SmallPoint points[]{{3.0, 4.0}, {5.0, 6.0}};
    tapeout::EphemeralOut<tapeout::Vector<SmallPoint, 2>, "points">{points}.invalidate();
    for (const auto& point : points) {
        CHECK(point.x == -1.0);
        CHECK(point.y == -1.0);
    }
}

TEST_CASE("EphemeralOut emplace constructs the value and returns it for further writes") {
    using Output = tapeout::EphemeralOut<SmallPoint, "point">;
    SmallPoint storage{5.0, 6.0};
    SmallPoint& point = Output{storage}.emplace(1.0, 2.0);
    CHECK(&point == &storage);
    point.y = 9.0;
    CHECK(storage.x == 1.0);
    CHECK(storage.y == 9.0);
    Output{storage}.emplace();
    CHECK(storage.x == 0.0);
    CHECK(storage.y == 0.0);
}

TEST_CASE("EphemeralOut emplace leaves storage untouched when construction throws") {
    using Output = tapeout::EphemeralOut<Checked, "checked">;
    Checked storage{4.0};
    auto write = [](Output out, double v) { out.emplace(v); };
    CHECK_THROWS_AS(write(Output{storage}, -1.0), double);
    CHECK(storage.value == 4.0);
    write(Output{storage}, 2.0);
    CHECK(storage.value == 2.0);
}

TEST_CASE("EventOut: writing the payload does not trigger; trigger() does") {
    double payload = 0.0;
    bool fired = false;
    tapeout::EventOut<double, "event_out"> out{payload, fired};
    *out = 7.0;
    CHECK(payload == 7.0);
    CHECK_FALSE(fired);
    out.trigger();
    CHECK(fired);
    CHECK(payload == 7.0);
}

TEST_CASE("Param owns copies of scalars, bit-fields, outlived structs, and types overloading operator&") {
    int steps_init = 7;
    const tapeout::Param<int, "steps"> steps{steps_init};
    steps_init = 8;
    CHECK(*steps == 7);
    CHECK(*steps.operator->() == 7);

    Flags flags{true, false};
    const tapeout::Param<bool, "enabled"> flag{flags.enabled};
    flags.enabled = false;
    CHECK(*flag);

    const auto settings = [] {
        const Settings scoped{0.75, "scoped"};
        return tapeout::Param<Settings, "settings">(scoped);
    }();
    CHECK(settings->gain == 0.75);
    CHECK((*settings).label == "scoped");

    const HiddenAddress hidden{1.25};
    const tapeout::Param<HiddenAddress, "hidden"> param{hidden};
    CHECK(param.operator->() != nullptr);
    CHECK(param->value == 1.25);
}

TEST_CASE("tapeout::Unit travels on event ports") {
    tapeout::Unit payload{};
    bool fired = false;
    tapeout::EventOut<tapeout::Unit, "tick"> out{payload, fired};
    out.trigger();
    CHECK(fired);
    const tapeout::EventIn<tapeout::Unit, "tick"> in{payload};
    CHECK(in.is_valid());
    CHECK(&in.get() == &payload);
}

TEST_CASE("a value type that is not always loadable is read through valid_ref and valid_copy only") {
    CHECK_FALSE(HasGet<tapeout::In<Reading, "input">>);
    CHECK_FALSE(HasDeref<tapeout::In<Reading, "input">>);
    CHECK(HasGet<tapeout::In<double, "input">>);

    Reading storage{3};
    const tapeout::In<Reading, "input"> in{storage};
    CHECK(in.valid_ref() == &storage);
    REQUIRE(in.valid_copy().has_value());
    CHECK(in.valid_copy()->count == 3);

    tapeout::Out<Reading, "output"> out{storage};
    out.invalidate();
    CHECK(in.valid_ref() == nullptr);
    CHECK_FALSE(in.valid_copy().has_value());
}

TEST_CASE("valid_copy needs a copyable value type; set needs a copy-assignable one") {
    CHECK_FALSE(HasValidCopy<tapeout::In<MoveOnly, "input">>);
    CHECK_FALSE(HasSet<tapeout::Out<MoveOnly, "output">, MoveOnly>);
    CHECK(HasValidCopy<tapeout::In<ThrowingCopy, "input">>);
    CHECK(HasSet<tapeout::Out<ThrowingCopy, "output">, ThrowingCopy>);

    MoveOnly storage{std::make_unique<int>(4)};
    const tapeout::In<MoveOnly, "input"> in{storage};
    REQUIRE(in.valid_ref() != nullptr);
    CHECK(*in.valid_ref()->value == 4);
    tapeout::Out<MoveOnly, "output"> out{storage};
    out.invalidate();
    CHECK(in.valid_ref() == nullptr);
}

TEST_CASE("valid_copy works for a value type with an explicit copy constructor and a deleted move constructor") {
    CHECK(HasValidCopy<tapeout::In<CopyWithoutMove, "input">>);
    CopyWithoutMove storage{2.5};
    const tapeout::In<CopyWithoutMove, "input"> in{storage};
    const std::optional<CopyWithoutMove> copy = in.valid_copy();
    REQUIRE(copy.has_value());
    CHECK(copy->value == 2.5);
}

TEST_CASE("ConstOut writes in constexpr evaluation") {
    constexpr double value = [] {
        double out = tapeout::Value<double>::invalid();
        tapeout::ConstOut<double, "output"> port{out};
        port.set(2.5);
        return out;
    }();
    CHECK(value == 2.5);
}
