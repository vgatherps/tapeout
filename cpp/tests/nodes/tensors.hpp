#pragma once

#include <tapeout/node.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tapeout_test {

using tapeout::EventIn;
using tapeout::EventOut;
using tapeout::In;
using tapeout::Matrix;
using tapeout::Out;
using tapeout::Vector;

struct Softmax {
    static void compute(In<Vector<double>, "x"> x, Out<Vector<double>, "y"> y) {
        double sum = 0;
        for (std::size_t i = 0; i < x.size(); ++i) sum += std::exp(x[i]);
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = std::exp(x[i]) / sum;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Softmax, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "tensor_shapes.like_x">>;
};

template <std::size_t N>
struct Repeat {
    static void compute(In<Vector<double, N>, "x"> x, Out<Vector<double, 2 * N>, "y"> y) {
        for (std::size_t i = 0; i < N; ++i) y[i] = y[i + N] = x[i];
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Repeat, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "tensor_shapes.repeated">>;
};

template <std::size_t N, std::size_t M>
struct Longer {
    static void compute(In<Vector<double, N>, "a"> a, In<Vector<double, M>, "b"> b,
                        Out<Vector<double, (N > M ? N : M)>, "y"> y) {
        for (std::size_t i = 0; i < y.size(); ++i) y[i] = N > M ? a[i] : b[i];
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Longer, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "tensor_shapes.longer">>;
};

struct ThreeRows {
    static void compute(In<Matrix<double>, "x"> x, Out<Matrix<double, 3>, "y"> y) {
        for (std::size_t i = 0; i < y.size(); ++i) y.span()[i] = x.span()[i];
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ThreeRows, compute)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "tensor_shapes.like_x">>;
};

struct TileConfig {
    std::size_t copies;
    double scale;
    bool reverse;
};

template <std::size_t N, TileConfig Cfg>
struct TilePrefix {
    static void on_x(EventIn<Vector<double, N>, "x"> x, Out<Vector<double, N>, "copy"> copy,
                     EventOut<Matrix<double, N / 2 + 1>, "tiles"> tiles) {
        for (std::size_t i = 0; i < N; ++i) copy[i] = x[i];
        for (std::size_t j = 0; j < tiles.cols(); ++j) {
            for (std::size_t i = 0; i < tiles.rows(); ++i) {
                tiles(i, j) = Cfg.scale * x[Cfg.reverse ? N - 1 - i : i];
            }
        }
        tiles.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, TilePrefix, on_x)>;
    using tapeout_shapes = tapeout::shapes<tapeout::Shape<"copy", "tensor_shapes.like_x">,
                                           tapeout::Shape<"tiles", "tensor_shapes.tiles">>;
};

template <std::size_t N>
struct DotTensor {
    static void compute(In<Vector<double, N>, "a"> a, In<Vector<double, N>, "b"> b, Out<double, "out"> out) {
        double sum = 0;
        for (std::size_t i = 0; i < N; ++i) sum += a[i] * b[i];
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, DotTensor, compute)>;
};

template <std::size_t N, std::size_t Window>
struct TensorWindowSum {
    std::array<std::array<float, N>, Window> history{};
    std::size_t next = 0;

    void on_x(EventIn<Vector<float, N>, "x"> x, Out<Vector<float, N>, "sum"> sum) {
        for (std::size_t i = 0; i < N; ++i) {
            history[next][i] = x[i];
            sum[i] = 0;
            for (const auto& sample : history) sum[i] += sample[i];
        }
        next = (next + 1) % Window;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, TensorWindowSum, on_x)>;
};

template <std::size_t N, std::size_t Window>
struct RollingTensor {
    std::array<std::array<double, N>, Window> history{};
    std::array<double, N> total{};
    std::size_t next = 0;

    void on_x(EventIn<Vector<double, N>, "x"> x, Out<Vector<double, N>, "out"> out) {
        for (std::size_t i = 0; i < N; ++i) {
            total[i] -= history[next][i];
            total[i] += x[i];
            history[next][i] = x[i];
            out[i] = total[i];
        }
        next = (next + 1) % Window;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, RollingTensor, on_x)>;
};

template <std::size_t N>
struct BarBuilder {
    static void on_trade(EventIn<Vector<double, N>, "trade"> trade, EventOut<Vector<double, N>, "bar"> bar) {
        for (std::size_t i = 0; i < N; ++i) bar[i] = trade[i];
        if (trade[0] > 0) bar.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, BarBuilder, on_trade)>;
};

struct OrderBook {
    using Side = Vector<double, 2>;
    using Book = EventOut<Matrix<double, 2, 2>, "book">;

    static void on_bid(EventIn<Side, "bid"> bid, Book book) {
        book(0, 0) = bid[0];
        book(1, 0) = bid[1];
        book.trigger();
    }
    static void on_ask(EventIn<Side, "ask"> ask, Book book) {
        book(0, 1) = ask[0];
        book(1, 1) = ask[1];
        book.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, OrderBook, on_bid),
                                             TAPEOUT_METHOD(event, OrderBook, on_ask)>;
};

struct Quote {
    static void compute(In<double, "price"> price, Out<double, "mid"> mid,
                        EventOut<Matrix<double, 2, 1>, "book"> book) {
        mid.set(*price);
        book(0, 0) = *price - 1;
        book(1, 0) = *price + 1;
        book.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Quote, compute)>;
};

struct Snapshot {
    static constexpr std::size_t width = 4;
    static Snapshot init(In<Vector<double, width>, "x"> x, Out<Vector<double, width>, "out"> out) {
        for (std::size_t i = 0; i < width; ++i) out[i] = x[i];
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Snapshot, init)>;
};

struct ScalarSnapshot {
    static ScalarSnapshot init(In<double, "x"> x, Out<double, "out"> out) {
        out.set(*x);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ScalarSnapshot, init)>;
};

struct Sum {
    static void compute(In<Vector<double>, "x"> x, Out<double, "out"> out);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Sum, compute)>;
};

struct CornerDifference {
    static void compute(In<Matrix<double>, "m"> m, Out<double, "out"> out) {
        out.set(m(0, m.cols() - 1) - m(m.rows() - 1, 0));
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CornerDifference, compute)>;
};

struct ReverseThree {
    static void compute(In<Vector<double, 3>, "x"> x, Out<Vector<double, 3>, "out"> out) {
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = x[x.size() - i - 1];
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReverseThree, compute)>;
};

template <std::size_t M, std::size_t K, std::size_t N>
struct MatMul {
    static void compute(In<Matrix<double, M, K>, "a"> a, In<Matrix<double, K, N>, "b"> b,
                        Out<Matrix<double, M, N>, "out"> out) {
        for (std::size_t j = 0; j < N; ++j) {
            for (std::size_t i = 0; i < M; ++i) {
                double sum = 0;
                for (std::size_t k = 0; k < K; ++k) sum += a(i, k) * b(k, j);
                out(i, j) = sum;
            }
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MatMul, compute)>;
};

template <std::int64_t R>
struct RowSums {
    static void on_a(EventIn<Matrix<double, R>, "a"> a, In<Matrix<double, R>, "b"> b,
                     Out<Vector<double, R>, "out"> out) {
        for (std::size_t i = 0; i < a.rows(); ++i) {
            out[i] = 0;
            for (std::size_t j = 0; j < a.cols(); ++j) out[i] += a(i, j);
            for (std::size_t j = 0; j < b.cols(); ++j) out[i] += b(i, j);
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, RowSums, on_a)>;
};

template <std::size_t D>
struct Vec {
    std::array<double, D> data{};
    bool valid = false;
};

}  // namespace tapeout_test

template <std::size_t D>
struct tapeout::ValueSpec<tapeout_test::Vec<D>> {
    static constexpr tapeout_test::Vec<D> invalid() noexcept { return {}; }
    static constexpr void invalidate(tapeout_test::Vec<D>& v) noexcept { v.valid = false; }
    static constexpr bool is_valid(const tapeout_test::Vec<D>& v) noexcept { return v.valid; }
};

TAPEOUT_TEMPLATE(tapeout_test::Vec, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "d">);

namespace tapeout_test {

template <std::size_t D, std::size_t N>
struct Unpack {
    static void compute(In<Vector<Vec<D>, N>, "x"> x, Out<Matrix<double, D, N>, "out"> out) {
        for (std::size_t j = 0; j < N; ++j) {
            const auto* v = x.valid_ref(j);
            for (std::size_t i = 0; i < D; ++i) out(i, j) = v ? v->data[i] : tapeout::Value<double>::invalid();
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Unpack, compute)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::Softmax, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::ThreeRows, "nodes/tensors.hpp");
TAPEOUT_TEMPLATE(tapeout_test::Repeat, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "N">);
TAPEOUT_TEMPLATE(tapeout_test::Longer, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "N", 2, 3>,
                 tapeout::Nttp<std::size_t, "M", 2, 3>);
TAPEOUT_TYPE(tapeout_test::TileConfig, "nodes/tensors.hpp");
TAPEOUT_TEMPLATE(tapeout_test::TilePrefix, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "N">,
                 tapeout::Nttp<tapeout_test::TileConfig, "cfg">);
TAPEOUT_TEMPLATE(tapeout_test::DotTensor, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TEMPLATE(tapeout_test::TensorWindowSum, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "n">,
                 tapeout::Nttp<std::size_t, "window">);
TAPEOUT_TEMPLATE(tapeout_test::RollingTensor, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "n">,
                 tapeout::Nttp<std::size_t, "window">);
TAPEOUT_TEMPLATE(tapeout_test::BarBuilder, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "n">);
TAPEOUT_TYPE(tapeout_test::OrderBook, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::Quote, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::Snapshot, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::ScalarSnapshot, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::Sum, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::CornerDifference, "nodes/tensors.hpp");
TAPEOUT_TYPE(tapeout_test::ReverseThree, "nodes/tensors.hpp");
TAPEOUT_TEMPLATE(tapeout_test::MatMul, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "M">,
                 tapeout::Nttp<std::size_t, "K">, tapeout::Nttp<std::size_t, "N">);
TAPEOUT_TEMPLATE(tapeout_test::RowSums, "nodes/tensors.hpp", tapeout::Nttp<std::int64_t, "R">);
TAPEOUT_TEMPLATE(tapeout_test::Unpack, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "D">,
                 tapeout::Nttp<std::size_t, "N">);
