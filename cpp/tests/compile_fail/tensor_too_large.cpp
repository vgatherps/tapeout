#include <tapeout/tensor.hpp>

#include <cstdint>

void view(double* data) {
    constexpr auto max_rows = PTRDIFF_MAX / sizeof(double) / 2;
#ifdef TAPEOUT_CF_CONTROL
    tapeout::Matrix<double, max_rows, 2> m{data};
#else
    tapeout::Matrix<double, max_rows + 1, 2> m{data};
#endif
    (void)m;
}
