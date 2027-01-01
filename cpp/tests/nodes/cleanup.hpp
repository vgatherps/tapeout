#pragma once

#include <tapeout/node.hpp>

#include <stdexcept>

namespace tapeout_test {

struct TickVolume {
    double total = 0.0;

    void on_buy(tapeout::EventIn<double, "buy"> buy, tapeout::Out<double, "volume"> volume) { add(*buy, volume); }
    void on_sell(tapeout::EventIn<double, "sell"> sell, tapeout::Out<double, "volume"> volume) { add(*sell, volume); }
    void cleanup() noexcept { total = 0.0; }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, TickVolume, on_buy),
                                             TAPEOUT_METHOD(event, TickVolume, on_sell),
                                             TAPEOUT_METHOD(cleanup, TickVolume, cleanup)>;

private:
    void add(double trade, tapeout::Out<double, "volume"> volume) {
        total += trade;
        volume.set(total);
        if (trade < 0.0) throw std::invalid_argument("negative trade");
    }
};

struct CleanupCount {
    double count = 0;

    void on_buy(tapeout::EventIn<double, "buy">, tapeout::Out<double, "cleanups"> out) { out.set(count); }
    void on_sell(tapeout::EventIn<double, "sell">, tapeout::Out<double, "cleanups"> out) { out.set(count); }
    void cleanup() noexcept { ++count; }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, CleanupCount, on_buy),
                                             TAPEOUT_METHOD(event, CleanupCount, on_sell),
                                             TAPEOUT_METHOD(cleanup, CleanupCount, cleanup)>;
};

struct ScratchCount {
    int calls = 0;

    void compute(tapeout::In<double, "x">, tapeout::Out<double, "count"> count) {
        count.set(++calls);
    }
    void cleanup() noexcept { calls = 0; }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ScratchCount, compute),
                                             TAPEOUT_METHOD(cleanup, ScratchCount, cleanup)>;
};

}  // namespace tapeout_test

TAPEOUT_TYPE(tapeout_test::TickVolume, "nodes/cleanup.hpp");
TAPEOUT_TYPE(tapeout_test::ScratchCount, "nodes/cleanup.hpp");
TAPEOUT_TYPE(tapeout_test::CleanupCount, "nodes/cleanup.hpp");
