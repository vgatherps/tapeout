#include <tapeout/tensor.hpp>

#include <csignal>
#include <cstdlib>

int main() {
    // CTest treats an unhandled signal as a crash even with WILL_FAIL.
    std::signal(SIGABRT, [](int) { std::_Exit(23); });
    int data[2]{};
    tapeout::Vector<int, 1> v{data};
    v[1] = 42;
}
