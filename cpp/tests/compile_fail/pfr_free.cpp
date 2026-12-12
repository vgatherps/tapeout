// A node header must not pull in Boost.PFR. The control proves nodes/basic.hpp alone compiles clean; the failing
// build includes tapeout/reflect.hpp first and must hit the #error, which proves the include-guard check still works.
#ifndef TAPEOUT_CF_CONTROL
#include <tapeout/reflect.hpp>
#endif

#include "nodes/basic.hpp"

#if defined(BOOST_PFR_CONFIG_HPP) || defined(BOOST_PFR_DETAIL_CONFIG_HPP)
#error "tapeout: nodes/basic.hpp pulls in Boost.PFR through tapeout/node.hpp or tapeout/port.hpp"
#endif
