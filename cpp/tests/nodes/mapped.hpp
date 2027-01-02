#pragma once

#include <nodes/structs.hpp>
#include <tapeout/node.hpp>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace tapeout_test {

struct InitBias {
    static inline std::vector<double> destroyed;
    static inline double fail_on = -1;
    double bias;

    explicit InitBias(double x) : bias(x) {}
    InitBias(const InitBias&) = delete;
    ~InitBias() { destroyed.push_back(bias); }

    static InitBias init(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if (*x == fail_on) throw std::runtime_error("bad bias");
        out.set(*x + 1);
        return InitBias(*x);
    }
    void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) const {
        out.set(*x + bias);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, InitBias, init),
                                             TAPEOUT_METHOD(compute, InitBias, compute)>;
};

struct MakeBook {
    static void compute(tapeout::In<double, "x"> x, tapeout::EphemeralOut<BBO, "book"> book) {
        book.set({{*x, 1}, {*x + 2, 1}});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, MakeBook, compute)>;
};

struct RejectNegative {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "out"> out) {
        if (*x < 0) throw std::runtime_error("negative element");
        out.set(*x);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, RejectNegative, compute)>;
};

struct CountComputes {
    int calls = 0;

    void compute(tapeout::In<double, "x">, tapeout::Out<double, "count"> count) {
        count.set(++calls);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, CountComputes, compute)>;
};

template <std::size_t Scale>
struct SampleSum {
    double total;

    void on_tick(tapeout::EventIn<double, "tick"> tick, tapeout::In<double, "x"> x,
                 tapeout::Out<double, "total"> out) {
        total += *tick + Scale * *x;
        out.set(total);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, SampleSum, on_tick)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::InitBias, "nodes/mapped.hpp");
TAPEOUT_TYPE(tapeout_test::CountComputes, "nodes/mapped.hpp");
TAPEOUT_TYPE(tapeout_test::MakeBook, "nodes/mapped.hpp");
TAPEOUT_TYPE(tapeout_test::RejectNegative, "nodes/mapped.hpp");
TAPEOUT_TEMPLATE(tapeout_test::SampleSum, "nodes/mapped.hpp", tapeout::Nttp<std::size_t, "scale">);
