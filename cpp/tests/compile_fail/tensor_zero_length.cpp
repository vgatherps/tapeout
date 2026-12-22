#include <tapeout/tensor.hpp>

void view(double* data) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout::Vector<double, 1> v{data};
#else
    tapeout::Vector<double, 0> v{data};
#endif
    (void)v;
}
