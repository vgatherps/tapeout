#include <tapeout/port.hpp>
#include <tapeout/tensor.hpp>

#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2) {
        return 1;
    }
    // CTest treats an unhandled signal as a crash even with WILL_FAIL.
    std::signal(SIGABRT, [](int) { std::_Exit(23); });
    // Even the out-of-view accesses stay inside the backing array.
    int data[7]{};
    tapeout::Matrix<int, 2, 3> m{data};
    const std::string_view test = argv[1];
    if (test == "null_vector") {
        (void)tapeout::Vector<int, 1>{nullptr};
    } else if (test == "large_matrix") {
        (void)tapeout::Matrix<int>{data, SIZE_MAX / 2 + 1, 2};
    } else if (test == "vector") {
        tapeout::Vector<int, 1> v{data};
        v[1] = 42;
    } else if (test == "matrix_row") {
        m(2, 0) = 42;
    } else if (test == "row") {
        (void)m.row(2);
    } else if (test == "col") {
        (void)m.col(3);
    } else if (test == "row_element") {
        m.row(0)[3] = 42;
    } else if (test == "list_scalar") {
        double x = 0;
        constexpr std::uint32_t offsets[] = {0, 0};
        (void)tapeout::ListIn<double, "x", 1>{&x, std::span{offsets}.first<1>()}.valid_ref(1);
    }
}
