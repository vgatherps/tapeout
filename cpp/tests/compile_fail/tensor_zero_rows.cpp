#include <tapeout/tensor.hpp>

void view(double* data) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout::Matrix<double, 1> m{data, 2};
#else
    tapeout::Matrix<double, 0> m{data, 2};
#endif
    (void)m;
}
