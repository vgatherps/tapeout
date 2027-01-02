#pragma once

#include <tapeout/node.hpp>

#include <algorithm>
#include <string>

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

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::Band, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::string, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::ClampConfig, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Clamp, "nodes/params.hpp");
