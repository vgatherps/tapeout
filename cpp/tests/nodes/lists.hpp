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

struct ConcatTensors {
    static void compute(ListIn<Vector<double>, "tensors"> tensors, Out<Vector<double>, "out"> out) {
        std::size_t next = 0;
        for (auto tensor : tensors) {
            for (double value : tensor.span()) out[next++] = value;
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ConcatTensors, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"out", "list_shapes.concat">>;
};

template <std::size_t N, std::size_t K>
struct StackTensors {
    static void compute(ListIn<Vector<double, K>, "tensors", N> tensors, Out<Matrix<double, N, K>, "out"> out) {
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < K; ++j) out(i, j) = tensors[i][j];
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, StackTensors, compute)>;
};

struct SumTensors {
    static void compute(ListIn<Vector<double>, "tensors"> tensors, Out<double, "out"> out) {
        double total = 0;
        for (auto tensor : tensors) {
            for (double value : tensor.span()) total += value;
        }
        out.set(total);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, SumTensors, compute)>;
};

struct InitialTensorSum {
    static InitialTensorSum init(ListIn<Vector<double>, "tensors"> tensors, Out<double, "out"> out) {
        SumTensors::compute(tensors, out);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, InitialTensorSum, init)>;
};

struct SumLevelSizes {
    static void compute(ListIn<Vector<Level>, "books"> books, Out<double, "out"> out) {
        double total = 0;
        for (auto book : books) {
            for (std::size_t i = 0; i < book.size(); ++i) {
                if (const auto* level = book.valid_ref(i)) total += level->size;
            }
        }
        out.set(total);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, SumLevelSizes, compute)>;
};

struct LastCorners {
    static void compute(ListIn<Matrix<double, 2>, "matrices"> matrices, Out<double, "out"> out) {
        double total = 0;
        for (auto matrix : matrices) total += matrix(1, matrix.cols() - 1);
        out.set(total);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, LastCorners, compute)>;
};

struct ShiftValues {
    static void compute(ListIn<double, "values"> values, In<double, "by"> by,
                        tapeout::EphemeralOut<Vector<double>, "out"> out) {
        for (std::size_t i = 0; i < values.size(); ++i) out[i] = values[i] + *by;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ShiftValues, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"out", "list_shapes.count">>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::ListSum, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::FirstPrice, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::PairSum, "nodes/lists.hpp");
TAPEOUT_TEMPLATE(tapeout_test::ListSize, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(tapeout_test::Changes, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(tapeout_test::PortfolioVariance, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TYPE(tapeout_test::ConcatTensors, "nodes/lists.hpp");
TAPEOUT_TEMPLATE(tapeout_test::StackTensors, "nodes/lists.hpp", tapeout::Nttp<std::size_t, "n">,
                 tapeout::Nttp<std::size_t, "k">);
TAPEOUT_TYPE(tapeout_test::SumTensors, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::InitialTensorSum, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::SumLevelSizes, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::LastCorners, "nodes/lists.hpp");
TAPEOUT_TYPE(tapeout_test::ShiftValues, "nodes/lists.hpp");
