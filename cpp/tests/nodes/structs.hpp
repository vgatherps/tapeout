#pragma once

#include <tapeout/node.hpp>

#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>

namespace tapeout_test {

struct Point2D {
    double x;
    double y;
};

struct Level {
    double price;
    double size;
};

struct BBO {
    Level bid;
    Level ask;
};

struct LabelledReading {
    std::string_view label;
    double reading;
};

}  // namespace tapeout_test

template <>
struct tapeout::ValueSpec<tapeout_test::Point2D> {
    static tapeout_test::Point2D invalid() noexcept {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    static void invalidate(tapeout_test::Point2D& p) noexcept { p = invalid(); }
    static bool is_valid(const tapeout_test::Point2D& p) noexcept { return !std::isnan(p.x) && !std::isnan(p.y); }
};

template <>
struct tapeout::Fields<tapeout_test::Point2D> : std::true_type {};

template <>
struct tapeout::ValueSpec<tapeout_test::Level> {
    static tapeout_test::Level invalid() noexcept {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    static void invalidate(tapeout_test::Level& l) noexcept { l = invalid(); }
    static bool is_valid(const tapeout_test::Level& l) noexcept { return !std::isnan(l.price) && !std::isnan(l.size); }
};

template <>
struct tapeout::Fields<tapeout_test::Level> : std::true_type {};

template <>
struct tapeout::ValueSpec<tapeout_test::BBO> {
    static tapeout_test::BBO invalid() noexcept {
        return {Value<tapeout_test::Level>::invalid(), Value<tapeout_test::Level>::invalid()};
    }
    static void invalidate(tapeout_test::BBO& b) noexcept {
        Value<tapeout_test::Level>::invalidate(b.bid);
        Value<tapeout_test::Level>::invalidate(b.ask);
    }
    static bool is_valid(const tapeout_test::BBO& b) noexcept {
        return Value<tapeout_test::Level>::is_valid(b.bid) && Value<tapeout_test::Level>::is_valid(b.ask);
    }
};

template <>
struct tapeout::Fields<tapeout_test::BBO> : std::true_type {};

template <>
struct tapeout::ValueSpec<tapeout_test::LabelledReading> {
    static tapeout_test::LabelledReading invalid() noexcept {
        return {"", std::numeric_limits<double>::quiet_NaN()};
    }
    static void invalidate(tapeout_test::LabelledReading& r) noexcept {
        r.reading = std::numeric_limits<double>::quiet_NaN();
    }
    static bool is_valid(const tapeout_test::LabelledReading& r) noexcept { return !std::isnan(r.reading); }
};

namespace tapeout_test {

struct PointProducer {
    static void compute(tapeout::Out<Point2D, "point"> point) { point.set({10.0, 20.0}); }

    using tapeout_methods = tapeout::methods<tapeout::compute<&PointProducer::compute>>;
};

struct MidPrice {
    static void compute(tapeout::In<BBO, "bbo"> bbo, tapeout::Out<double, "mid"> mid) {
        if (const BBO* book = bbo.valid_ref()) {
            mid.set((book->bid.price + book->ask.price) / 2.0);
        } else {
            mid.invalidate();
        }
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&MidPrice::compute>>;
};

struct LabelledReadingProducer {
    static void compute(tapeout::Out<LabelledReading, "reading"> reading) {
        reading.set({"inf", -std::numeric_limits<double>::infinity()});
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&LabelledReadingProducer::compute>>;
};

}  // namespace tapeout_test

