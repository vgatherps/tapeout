#include "nodes.hpp"

void bench::AddOutOfLine::compute(tapeout::In<double, "a"> a, tapeout::In<double, "b"> b,
                                  tapeout::EphemeralOut<double, "result"> result) {
    result.set(*a + *b);
}
