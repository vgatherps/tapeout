#include <tapeout/tensor.hpp>

#include <cstdint>

void view(char* data) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout::Matrix<char, 3, 2> m{data};
#else
    tapeout::Matrix<char, SIZE_MAX / 2 + 1, 2> m{data};
#endif
    (void)m;
}
