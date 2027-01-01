#pragma once

#include <tapeout/node.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace tapeout_test {

struct Band {
    double lo;
    double hi;
};

struct string {
    double scale;
};

struct ClampConfig {
    Band band;
    string gain;
    std::string label;
};

struct Clamp {
    ClampConfig cfg;

    static Clamp init(tapeout::Param<ClampConfig, "cfg"> cfg) { return {*cfg}; }

    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) const {
        y.set(std::clamp(*x, cfg.band.lo, cfg.band.hi) * cfg.gain.scale);
    }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Clamp, init), TAPEOUT_METHOD(compute, Clamp, compute)>;
};

struct Segment {
    std::array<double, 2> range;
    std::optional<double> cap = 0;
};

struct Piecewise {
    std::vector<Segment> segments;

    static Piecewise init(tapeout::Param<std::vector<Segment>, "segments"> segments) { return {*segments}; }

    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) const {
        for (const auto& [range, cap] : segments) {
            if (range[0] <= *x && *x < range[1]) {
                y.set(std::min(*x, cap.value_or(*x)));
                return;
            }
        }
        y.invalidate();
    }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Piecewise, init),
                                             TAPEOUT_METHOD(compute, Piecewise, compute)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::Band, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::string, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::ClampConfig, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Clamp, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Segment, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Piecewise, "nodes/params.hpp");
