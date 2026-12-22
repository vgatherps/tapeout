#include <tapeout/tensor.hpp>

#include <cstdint>

void view(double* data) {
#ifdef TAPEOUT_CF_CONTROL
    (void)tapeout::Vector<double, 4>{data};
#else
    (void)tapeout::Vector<double, PTRDIFF_MAX / sizeof(double) + 1>{data};
#endif
}
