#include "nodes/basic.hpp"

void call(tapeout::In<double, "threshold"> threshold, tapeout::In<double, "value"> value,
          tapeout::Out<double, "output"> output, tapeout::EventOut<double, "alert"> alert) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout_test::ThresholdAlert::compute(threshold, value, output, alert);
#else
    tapeout_test::ThresholdAlert::compute(value, threshold, output, alert);
#endif
}
