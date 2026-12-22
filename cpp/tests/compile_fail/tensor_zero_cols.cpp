#include <tapeout/tensor.hpp>

void view(double* data) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout::Matrix<double, 2, 1> m{data};
#else
    tapeout::Matrix<double, 2, 0> m{data};
#endif
    (void)m;
}
