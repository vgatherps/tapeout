#pragma once

#include <tapeout/node.hpp>

namespace bench {

struct Add {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "result"> result) {
        result.set(*a + *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Add, compute)>;
};

struct AddOutOfLine {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "result"> result);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, AddOutOfLine, compute)>;
};

struct Multiply {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                        tapeout::EphemeralOut<double, "result"> result) {
        result.set(*a * *b);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Multiply, compute)>;
};

struct ConstLeaf {
    static ConstLeaf init(tapeout::Param<double, "weight"> weight,
                          tapeout::Out<double, "result"> result) {
        result.set(*weight);
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstLeaf, init)>;
};

struct RunningSum {
    double state;

    static RunningSum init(tapeout::Param<double, "initial"> initial,
                           tapeout::Out<double, "value"> value) {
        value.set(*initial);
        return {*initial};
    }
    void on_decay(tapeout::EventIn<double, "decay"> decay, tapeout::In<double, "input"> input,
                  tapeout::Out<double, "value"> value) {
        if (decay.is_valid() && input.is_valid()) {
            state = *decay * state + *input;
            value.set(state);
        }
    }
    void on_reset(tapeout::EventIn<double, "reset_value"> reset_value,
                  tapeout::Out<double, "value"> value) {
        if (reset_value.is_valid()) {
            state = *reset_value;
            value.set(state);
        }
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, RunningSum, init),
                                             TAPEOUT_METHOD(event, RunningSum, on_decay),
                                             TAPEOUT_METHOD(event, RunningSum, on_reset)>;
};

struct Emit {
    static void compute(tapeout::In<double, "x"> x, tapeout::In<double, "w"> w,
                        tapeout::EventOut<double, "fired"> fired) {
        *fired = *x + *w;
        fired.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Emit, compute)>;
};

struct Listen {
    static Listen init(tapeout::Out<double, "out"> out) {
        out.set(0.0);
        return {};
    }
    static void on_fired(tapeout::EventIn<double, "fired"> fired, tapeout::Out<double, "out"> out) {
        out.set(*fired);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Listen, init),
                                             TAPEOUT_METHOD(event, Listen, on_fired)>;
};

struct RootOne {
    static void compute(tapeout::Out<double, "one"> one) { one.set(1.0); }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, RootOne, compute)>;
};

struct Reader {
    double sum = 0.0;

    static Reader init(tapeout::Out<double, "total"> total) {
        total.set(0.0);
        return {};
    }
    void compute(tapeout::In<double, "heard"> heard, tapeout::In<double, "one"> one,
                 tapeout::Out<double, "total"> total) {
        sum += *heard + *one;
        total.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Reader, init),
                                             TAPEOUT_METHOD(compute, Reader, compute)>;
};

struct TickSum {
    double total = 0.0;

    void on_x(tapeout::EventIn<double, "x"> x, tapeout::Out<double, "sum"> sum) {
        total += *x;
        sum.set(total);
    }
    void cleanup() noexcept { total = 0.0; }

    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, TickSum, on_x),
                                             TAPEOUT_METHOD(cleanup, TickSum, cleanup)>;
};

struct PulseEmitter {
    static void on_z(tapeout::EventIn<double, "z"> z, tapeout::EventOut<double, "pulse"> pulse) {
        *pulse = *z;
        pulse.trigger();
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, PulseEmitter, on_z)>;
};

struct PulseReader {
    static PulseReader init(tapeout::Out<double, "seen"> seen) {
        seen.set(0.0);
        return {};
    }
    static void on_pulse(tapeout::EventIn<double, "pulse"> pulse,
                         tapeout::In<double, "other"> other, tapeout::Out<double, "seen"> seen) {
        seen.set(*pulse + *other);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, PulseReader, init),
                                             TAPEOUT_METHOD(event, PulseReader, on_pulse)>;
};

struct RunCounter {
    double count = 0.0;

    static RunCounter init(tapeout::Out<double, "runs"> runs) {
        runs.set(0.0);
        return {};
    }
    void compute(tapeout::In<double, "seen">, tapeout::In<double, "z">,
                 tapeout::Out<double, "runs"> runs) {
        runs.set(++count);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, RunCounter, init),
                                             TAPEOUT_METHOD(compute, RunCounter, compute)>;
};

}  // namespace bench

TAPEOUT_TYPE(bench::Add, "nodes.hpp");
TAPEOUT_TYPE(bench::AddOutOfLine, "nodes.hpp");
TAPEOUT_TYPE(bench::Multiply, "nodes.hpp");
TAPEOUT_TYPE(bench::ConstLeaf, "nodes.hpp");
TAPEOUT_TYPE(bench::RunningSum, "nodes.hpp");
TAPEOUT_TYPE(bench::Emit, "nodes.hpp");
TAPEOUT_TYPE(bench::Listen, "nodes.hpp");
TAPEOUT_TYPE(bench::RootOne, "nodes.hpp");
TAPEOUT_TYPE(bench::Reader, "nodes.hpp");
TAPEOUT_TYPE(bench::TickSum, "nodes.hpp");
TAPEOUT_TYPE(bench::PulseEmitter, "nodes.hpp");
TAPEOUT_TYPE(bench::PulseReader, "nodes.hpp");
TAPEOUT_TYPE(bench::RunCounter, "nodes.hpp");
