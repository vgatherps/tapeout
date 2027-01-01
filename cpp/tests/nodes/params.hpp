#pragma once

#include <tapeout/node.hpp>
#include <tapeout/param_matrix.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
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

struct MatVec {
    tapeout::ParamMatrix<double> weights;

    static MatVec init(tapeout::Param<tapeout::ParamMatrix<double>, "weights"> weights) {
        if (weights->rows() != 2 || weights->cols() != 3)
            throw std::invalid_argument("weights must be 2 by 3");
        return {*weights};
    }

    void compute(tapeout::In<tapeout::Vector<double, 3>, "x"> x,
                 tapeout::Out<tapeout::Vector<double, 2>, "y"> y) const {
        const auto w = weights.view();
        for (std::size_t r = 0; r < w.rows(); ++r) {
            double sum = 0;
            for (std::size_t c = 0; c < w.cols(); ++c) sum += w(r, c) * x[c];
            y[r] = sum;
        }
    }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, MatVec, init),
                                             TAPEOUT_METHOD(compute, MatVec, compute)>;
};

struct SignedValue {
    bool negate;

    static SignedValue init(tapeout::Param<bool, "negate"> negate) { return {*negate}; }

    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) const {
        y.set(negate ? -*x : *x);
    }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, SignedValue, init),
                                             TAPEOUT_METHOD(compute, SignedValue, compute)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::Band, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::string, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::ClampConfig, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Clamp, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Segment, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::Piecewise, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::MatVec, "nodes/params.hpp");
TAPEOUT_TYPE(tapeout_test::SignedValue, "nodes/params.hpp");
