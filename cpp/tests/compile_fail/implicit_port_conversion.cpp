#include <tapeout/port.hpp>

void step(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b, tapeout::Out<double, "output"> output) {
    output.set(*a + *b);
}

void call() {
    const double a = 1.0;
    const double b = 2.0;
    double output = 0.0;
#ifdef TAPEOUT_CF_CONTROL
    step(tapeout::In<double, "a">{a}, tapeout::In<double, "b">{b}, tapeout::Out<double, "output">{output});
#else
    step(a, b, output);
#endif
}
