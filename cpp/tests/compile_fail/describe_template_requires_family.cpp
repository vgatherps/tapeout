#include <tapeout/constant.hpp>
#include <tapeout/describe.hpp>

void check() {
#ifdef TAPEOUT_CF_CONTROL
    (void)tapeout::describe_family<tapeout::ConstantF64>();
#else
    (void)tapeout::describe<tapeout::ConstantF64<0.0>>();
#endif
}
