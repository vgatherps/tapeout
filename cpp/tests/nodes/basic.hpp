#pragma once

#include <tapeout/node.hpp>

namespace tapeout_test {

struct Add {
    static void compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b, tapeout::Out<double, "output"> output) {
        if (a.is_valid() && b.is_valid()) {
            output.set(*a + *b);
        } else {
            output.invalidate();
        }
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&Add::compute>>;
};

struct ConstantInit {
    double value;
};

struct Constant {
    static Constant init(tapeout::Param<ConstantInit, "init_data"> params, tapeout::Out<double, "output"> output) {
        output.set(params->value);
        return {};
    }

    using tapeout_methods = tapeout::methods<tapeout::init<&Constant::init>>;
};

struct Counter {
    double count;

    static Counter init(tapeout::Param<double, "initial"> initial, tapeout::Out<double, "value"> value) {
        value.set(*initial);
        return {*initial};
    }

    void on_increment(tapeout::EventIn<tapeout::Unit, "trigger">, tapeout::Out<double, "value"> value) {
        count += 1.0;
        value.set(count);
    }

    void on_reset(tapeout::EventIn<double, "new_value"> new_value, tapeout::Out<double, "value"> value) {
        if (new_value.is_valid()) {
            count = *new_value;
            value.set(count);
        }
    }

    using tapeout_methods = tapeout::methods<tapeout::init<&Counter::init>, tapeout::event<&Counter::on_increment>,
                                             tapeout::event<&Counter::on_reset>>;
};

struct ThresholdAlert {
    static void compute(tapeout::In<double, "threshold"> threshold, tapeout::In<double, "value"> value,
                        tapeout::Out<double, "output"> output, tapeout::EventOut<double, "alert"> alert) {
        output.set(*value);
        if (*value > *threshold) {
            *alert = *value;
            alert.trigger();
        }
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&ThresholdAlert::compute>>;
};

struct Interleaved {
    static void compute(tapeout::Out<double, "negated"> negated, tapeout::In<double, "input"> input,
                        tapeout::Out<double, "doubled"> doubled) {
        negated.set(-*input);
        doubled.set(2.0 * *input);
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&Interleaved::compute>>;
};

struct Pulse {
    static void compute(tapeout::In<double, "input"> input, tapeout::EventOut<tapeout::Unit, "pulse"> pulse) {
        if (*input > 0.0) {
            pulse.trigger();
        }
    }

    using tapeout_methods = tapeout::methods<tapeout::compute<&Pulse::compute>>;
};

struct EventLogger {
    double last_value;

    static EventLogger init(tapeout::Out<double, "last"> last) {
        last.set(0.0);
        return {0.0};
    }

    void on_log(tapeout::EventIn<double, "log"> log, tapeout::Out<double, "last"> last) {
        last_value = *log;
        last.set(last_value);
    }

    using tapeout_methods = tapeout::methods<tapeout::init<&EventLogger::init>, tapeout::event<&EventLogger::on_log>>;
};

}  // namespace tapeout_test
