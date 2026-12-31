#include <tapeout/algebraic.hpp>

#ifndef TAPEOUT_CF_CONTROL
TAPEOUT_ALGEBRAIC
#endif

double add(double a, double b) {
    TAPEOUT_ALGEBRAIC
    return a + b;
}
