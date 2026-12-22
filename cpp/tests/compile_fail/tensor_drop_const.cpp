#include <tapeout/tensor.hpp>

void view(double* data) {
#ifdef TAPEOUT_CF_CONTROL
    tapeout::Vector<double> source{data, 2};
#else
    tapeout::Vector<const double> source{data, 2};
#endif
    tapeout::Vector<double> writable = source;
    writable[0] = 1;
}
