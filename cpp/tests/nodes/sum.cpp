#include "tensors.hpp"

namespace tapeout_test {

void Sum::compute(In<Vector<double>, "x"> x, Out<double, "out"> out) {
    double sum = 0;
    for (double v : x.span()) sum += v;
    out.set(sum);
}

}  // namespace tapeout_test
