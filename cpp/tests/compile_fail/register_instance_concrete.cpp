#include <nodes/basic.hpp>
#include <nodes/mapped.hpp>
#include <tapeout/registry.hpp>

#ifdef TAPEOUT_CF_CONTROL
tapeout::RegisterInstance<tapeout_test::SampleSum<2>> sample{};
#else
tapeout::RegisterInstance<tapeout_test::Add> add{};
#endif
