#pragma once

#include <nodes/structs.hpp>
#include <tapeout/node.hpp>

#include <array>
#include <cstddef>
#include <type_traits>

namespace tapeout_test {

using tapeout::EventIn;
using tapeout::In;
using tapeout::ListIn;
using tapeout::Matrix;
using tapeout::Out;
using tapeout::Vector;

struct ListSum {
    static void compute(ListIn<double, "values"> values, Out<double, "out"> out);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ListSum, compute)>;
};

struct FirstPrice {
    static void compute(ListIn<Level, "levels"> levels, Out<double, "out"> out) {
        if (levels.empty() || !levels.is_valid(0)) return out.invalidate();
        out.set(levels.valid_ref(0)->price);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, FirstPrice, compute)>;
};

template <std::size_t N>
struct ListSize {
    static void compute(ListIn<double, "values", N>, Out<double, "out"> out) { out.set(N); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ListSize, compute)>;
};

template <std::size_t N>
struct Changes {
    std::array<double, N> last{};
    virtual ~Changes() = default;

    void on_tick(EventIn<double, "tick">, ListIn<double, "values", N> values, Out<Vector<double, N>, "out"> out) {
        for (std::size_t i = 0; i < N; ++i) {
            out[i] = values[i] - last[i];
            last[i] = values[i];
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, Changes, on_tick)>;
};
static_assert(!std::is_standard_layout_v<Changes<2>>);

template <std::size_t N>
struct PortfolioVariance {
    static void compute(ListIn<double, "weights", N> weights, In<Matrix<double, N, N>, "cov"> cov,
                        Out<double, "out"> out) {
        double sum = 0;
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) sum += weights[i] * weights[j] * cov(i, j);
        }
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, PortfolioVariance, compute)>;
};

struct PairSum {
    using Pair = ListIn<double, "values", 2>;
    static PairSum init(Pair values, Out<double, "out"> out) {
        out.set(values[0] + values[1]);
        return {};
    }
    static void on_tick(EventIn<double, "tick"> tick, Pair values, Out<double, "out"> out) {
        out.set(*tick + values[0] + values[1]);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, PairSum, init),
                                             TAPEOUT_METHOD(event, PairSum, on_tick)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::ListSum, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::FirstPrice, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::PairSum, "nodes/lists.hpp");
TAPEOUT_TEMPLATE(tapeout_test::ListSize, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(tapeout_test::Changes, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(tapeout_test::PortfolioVariance, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">);
