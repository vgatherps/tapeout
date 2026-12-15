#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nodes/basic.hpp"
#include "nodes/structs.hpp"

#include <cmath>
#include <limits>
#include <string_view>

using namespace tapeout_test;

namespace {
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

template <class Port>
concept AllowsUncheckedRead = requires(const Port& p) { p.get(); } || requires(const Port& p) { *p; };

// Exposing BBO's fields must not grant unchecked access to invalid books.
static_assert(!AllowsUncheckedRead<tapeout::In<BBO, "bbo">>);
static_assert(!AllowsUncheckedRead<tapeout::EventIn<BBO, "bbo">>);
}

TEST_CASE("Add sums valid inputs") {
    const double a = 1.5;
    const double b = 2.0;
    double output = 0.0;
    Add::compute(tapeout::In<double, "a">{a}, tapeout::In<double, "b">{b},
                 tapeout::EphemeralOut<double, "output">{output});
    CHECK(output == 3.5);
}

TEST_CASE("Add with one invalid input gives an invalid output") {
    const double valid = 1.0;
    const double invalid = nan_value;
    double output = 0.0;
    Add::compute(tapeout::In<double, "a">{invalid}, tapeout::In<double, "b">{valid},
                 tapeout::EphemeralOut<double, "output">{output});
    CHECK(std::isnan(output));
    output = 0.0;
    Add::compute(tapeout::In<double, "a">{valid}, tapeout::In<double, "b">{invalid},
                 tapeout::EphemeralOut<double, "output">{output});
    CHECK(std::isnan(output));
}

TEST_CASE("Constant writes its param") {
    const ConstantInit params{4.25};
    double output = 0.0;
    Constant::init(tapeout::Param<ConstantInit, "init_data">{params}, tapeout::Out<double, "output">{output});
    CHECK(output == 4.25);
}

TEST_CASE("Counter init, increment and reset") {
    const double initial = 10.0;
    double value = 0.0;
    Counter counter = Counter::init(tapeout::Param<double, "initial">{initial}, tapeout::Out<double, "value">{value});
    CHECK(value == 10.0);
    CHECK(counter.count == 10.0);

    const tapeout::Unit trigger{};
    counter.on_increment(tapeout::EventIn<tapeout::Unit, "trigger">{trigger}, tapeout::Out<double, "value">{value});
    CHECK(value == 11.0);
    counter.on_increment(tapeout::EventIn<tapeout::Unit, "trigger">{trigger}, tapeout::Out<double, "value">{value});
    CHECK(value == 12.0);

    const double new_value = 3.0;
    counter.on_reset(tapeout::EventIn<double, "new_value">{new_value}, tapeout::Out<double, "value">{value});
    CHECK(value == 3.0);
    counter.on_increment(tapeout::EventIn<tapeout::Unit, "trigger">{trigger}, tapeout::Out<double, "value">{value});
    CHECK(value == 4.0);
}

TEST_CASE("Counter ignores an invalid reset value") {
    const double initial = 5.0;
    double value = 0.0;
    Counter counter = Counter::init(tapeout::Param<double, "initial">{initial}, tapeout::Out<double, "value">{value});
    const double invalid = nan_value;
    value = -1.0;
    counter.on_reset(tapeout::EventIn<double, "new_value">{invalid}, tapeout::Out<double, "value">{value});
    CHECK(value == -1.0);
    CHECK(counter.count == 5.0);
    const tapeout::Unit trigger{};
    counter.on_increment(tapeout::EventIn<tapeout::Unit, "trigger">{trigger}, tapeout::Out<double, "value">{value});
    CHECK(value == 6.0);
}

TEST_CASE("ThresholdAlert fires only above threshold and always writes output") {
    const double threshold = 10.0;
    double value = 5.0;
    double output = 0.0;
    double alert = 0.0;
    bool fired = false;
    auto run = [&] {
        ThresholdAlert::compute(tapeout::In<double, "threshold">{threshold}, tapeout::In<double, "value">{value},
                                tapeout::Out<double, "output">{output}, tapeout::EventOut<double, "alert">{alert, fired});
    };

    run();
    CHECK(output == 5.0);
    CHECK_FALSE(fired);
    CHECK(alert == 0.0);

    value = 10.0;
    run();
    CHECK(output == 10.0);
    CHECK_FALSE(fired);

    value = 15.0;
    run();
    CHECK(output == 15.0);
    CHECK(fired);
    CHECK(alert == 15.0);
}

TEST_CASE("EventLogger keeps the last value") {
    double last = -1.0;
    EventLogger logger = EventLogger::init(tapeout::Out<double, "last">{last});
    CHECK(last == 0.0);
    CHECK(logger.last_value == 0.0);

    double log = 2.5;
    logger.on_log(tapeout::EventIn<double, "log">{log}, tapeout::Out<double, "last">{last});
    CHECK(last == 2.5);
    log = -7.0;
    logger.on_log(tapeout::EventIn<double, "log">{log}, tapeout::Out<double, "last">{last});
    CHECK(last == -7.0);
    CHECK(logger.last_value == -7.0);
}

TEST_CASE("Interleaved writes both outputs from its input") {
    const double input = 1.5;
    double negated = 0.0;
    double doubled = 0.0;
    Interleaved::compute(tapeout::Out<double, "negated">{negated}, tapeout::In<double, "input">{input},
                         tapeout::Out<double, "doubled">{doubled});
    CHECK(negated == -1.5);
    CHECK(doubled == 3.0);
}

TEST_CASE("Pulse fires only for a positive input") {
    double input = 0.0;
    tapeout::Unit payload{};
    bool fired = false;
    Pulse::compute(tapeout::In<double, "input">{input}, tapeout::EventOut<tapeout::Unit, "pulse">{payload, fired});
    CHECK_FALSE(fired);
    input = -2.0;
    Pulse::compute(tapeout::In<double, "input">{input}, tapeout::EventOut<tapeout::Unit, "pulse">{payload, fired});
    CHECK_FALSE(fired);
    input = 2.0;
    Pulse::compute(tapeout::In<double, "input">{input}, tapeout::EventOut<tapeout::Unit, "pulse">{payload, fired});
    CHECK(fired);
}

TEST_CASE("PointProducer writes (10, 20)") {
    Point2D point{0.0, 0.0};
    PointProducer::compute(tapeout::Out<Point2D, "point">{point});
    CHECK(point.x == 10.0);
    CHECK(point.y == 20.0);
}

TEST_CASE("MidPrice averages bid and ask prices and is invalid for an invalid book") {
    BBO bbo{{99.0, 1.0}, {101.0, 2.0}};
    double mid = 0.0;
    MidPrice::compute(tapeout::In<BBO, "bbo">{bbo}, tapeout::Out<double, "mid">{mid});
    CHECK(mid == 100.0);
    bbo.ask.size = nan_value;
    MidPrice::compute(tapeout::In<BBO, "bbo">{bbo}, tapeout::Out<double, "mid">{mid});
    CHECK(std::isnan(mid));
}

TEST_CASE("LabelledReadingProducer writes the label inf and a negative infinite reading") {
    LabelledReading reading{"", 0.0};
    LabelledReadingProducer::compute(tapeout::Out<LabelledReading, "reading">{reading});
    CHECK(std::string_view(reading.label) == "inf");
    CHECK(reading.reading == -std::numeric_limits<double>::infinity());
}

TEST_CASE("invalidating a LabelledReading keeps its label and invalidates its reading") {
    LabelledReading reading{"", 0.0};
    LabelledReadingProducer::compute(tapeout::Out<LabelledReading, "reading">{reading});
    tapeout::Out<LabelledReading, "reading"> out{reading};
    out.invalidate();
    CHECK(reading.label == "inf");
    CHECK(std::isnan(reading.reading));
    CHECK_FALSE(tapeout::Value<LabelledReading>::is_valid(reading));
}

TEST_CASE("invalidating a BBO invalidates both levels") {
    BBO bbo{{99.0, 1.0}, {101.0, 2.0}};
    tapeout::Out<BBO, "bbo"> out{bbo};
    out.invalidate();
    CHECK(std::isnan(bbo.bid.price));
    CHECK(std::isnan(bbo.bid.size));
    CHECK(std::isnan(bbo.ask.price));
    CHECK(std::isnan(bbo.ask.size));
}
