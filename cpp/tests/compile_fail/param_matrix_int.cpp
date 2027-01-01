#include <tapeout/param_matrix.hpp>

#ifdef TAPEOUT_CF_CONTROL
tapeout::ParamMatrix<float> weights;
#else
tapeout::ParamMatrix<int> weights;
#endif
