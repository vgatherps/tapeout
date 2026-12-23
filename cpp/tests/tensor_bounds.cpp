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
    constexpr auto too_large = PTRDIFF_MAX / sizeof(int) + 1;
    if (test == "null_vector") {
        (void)tapeout::Vector<int, 1>{nullptr};
    } else if (test == "null_dynamic_vector") {
        (void)tapeout::Vector<int>{nullptr, 1};
    } else if (test == "null_matrix") {
        (void)tapeout::Matrix<int, 1, 1>{nullptr};
    } else if (test == "null_dynamic_matrix") {
        (void)tapeout::Matrix<int>{nullptr, 1, 1};
    } else if (test == "large_vector") {
        (void)tapeout::Vector<int>{data, too_large};
    } else if (test == "large_matrix") {
        (void)tapeout::Matrix<int>{data, SIZE_MAX / 2 + 1, 2};
    } else if (test == "large_rows") {
        (void)tapeout::Matrix<int, std::dynamic_extent, 2>{data, too_large / 2};
    } else if (test == "large_cols") {
        (void)tapeout::Matrix<int, 2>{data, too_large / 2};
    } else if (test == "vector") {
        tapeout::Vector<int, 1> v{data};
        v[1] = 42;
    } else if (test == "matrix_row") {
        m(2, 0) = 42;
    } else if (test == "matrix_col") {
        m(0, 3) = 42;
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
    } else if (test == "list_tensor") {
        double x = 0;
        constexpr tapeout::detail::ListTensor<1> entries[] = {{0, {1}}, {0, {1}}};
        (void)tapeout::ListIn<tapeout::Vector<double>, "x", 1>{&x, std::span{entries}.first<1>()}[1];
    } else if (test == "null_storage") {
        (void)tapeout::In<tapeout::Matrix<double, 2>, "x">{static_cast<double*>(nullptr), 1};
    } else if (test == "null_vector_storage") {
        (void)tapeout::In<tapeout::Vector<double, 4>, "x">{static_cast<double*>(nullptr)};
    } else if (test == "large_matrix_port") {
        (void)tapeout::In<tapeout::Matrix<double>, "x">{static_cast<double*>(nullptr), SIZE_MAX / 2 + 1, 2};
    }
}
