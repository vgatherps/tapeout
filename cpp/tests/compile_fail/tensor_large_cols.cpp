#include <tapeout/tensor.hpp>

#include <cstdint>

void view(double* data) {
    constexpr auto limit = PTRDIFF_MAX / sizeof(double);
#ifdef TAPEOUT_CF_CONTROL
    (void)tapeout::Matrix<double, std::dynamic_extent, limit>{data, 1};
#else
    (void)tapeout::Matrix<double, std::dynamic_extent, limit + 1>{data, 1};
#endif
}
