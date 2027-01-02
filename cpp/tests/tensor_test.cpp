#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <tapeout/detail/storage.hpp>
#include <tapeout/tensor.hpp>

#include <concepts>
#include <cstddef>
#include <span>

using tapeout::Matrix;
using tapeout::Vector;

template <class T>
concept HasSpan = requires(T view) { view.span(); };

struct Sample {
    int value = 0;
    Sample() = default;
    explicit Sample(const Sample&) = default;
    Sample& operator=(const Sample&) = default;
    friend Sample& operator,(Sample& a, Sample& b) {
        a.value += b.value;
        return a;
    }
};

TEST_CASE("stepped copies assign each selected element independently") {
    Sample from[34], to[34];
    for (int i = 0; i < 34; ++i) from[i].value = i;
    tapeout::detail::copy_steps<17, 2, 2>(to, from + 1);
    for (int i = 0; i < 17; ++i) {
        CHECK(to[2 * i].value == 2 * i + 1);
        CHECK(to[2 * i + 1].value == 0);
    }
}

TEST_CASE("an empty row does not offset the storage pointer") {
    constexpr Matrix<double, 2> m{nullptr, 0};
    static_assert(m.row(1).data() == nullptr);
    double data[1]{};
    const Matrix<double> empty{data + 1, 2, 0};
    CHECK(empty.row(1).data() == data + 1);
    CHECK(empty.row(1).size() == 0);
}

TEST_CASE("a column-major matrix has stepped rows and contiguous columns") {
    int data[]{0, 1, 2, 3, 4, 5};
    Matrix<int, 2, 3> m{data};
    CHECK(m(1, 2) == 5);
    CHECK(m.data() == data);
    CHECK(m.size() == 6);
    static_assert(std::same_as<decltype(m.span()), std::span<int, 6>>);
    CHECK(m.span()[3] == 3);

    auto row = m.row(1);
    static_assert(!HasSpan<decltype(row)>);
    CHECK(row.data() == data + 1);
    CHECK(row.size() == 3);
    CHECK(row.stride() == 2);
    CHECK(row[0] == 1);
    CHECK(row[1] == 3);
    CHECK(row[2] == 5);

    auto col = m.col(2);
    static_assert(std::same_as<decltype(col), Vector<int, 2>>);
    CHECK(col.size() == 2);
    CHECK(col[0] == 4);
    CHECK(col[1] == 5);
}

TEST_CASE("writes through a row or column change the matrix and its storage") {
    int data[6]{};
    const Matrix<int> m{data, 2, 3};
    const auto row = m.row(1);
    const auto col = m.col(2);
    row[1] = 7;
    col[0] = 8;
    CHECK(m(1, 1) == 7);
    CHECK(m(0, 2) == 8);
    CHECK(data[3] == 7);
    CHECK(data[4] == 8);
    m(1, 2) = 9;
    CHECK(row[2] == 9);
    CHECK(col[1] == 9);
}

TEST_CASE("a vector span preserves the fixed length") {
    double data[32]{};
    Vector<double, 32> v{data};
    static_assert(std::same_as<decltype(v.span()), std::span<double, 32>>);
    v.span()[31] = 17;
    CHECK(v[31] == 17);
}

TEST_CASE("only dynamic dimensions take storage in a tensor view") {
    constexpr auto word = sizeof(double*);
    static_assert(sizeof(Vector<double, 32>) == word);
    static_assert(sizeof(Vector<double>) == 2 * word);
    static_assert(sizeof(Matrix<double, 3, 4>) == word);
    static_assert(sizeof(Matrix<double, 3, 3>) == word);
    static_assert(sizeof(Matrix<double, 3>) == 2 * word);
    static_assert(sizeof(Matrix<double, std::dynamic_extent, 4>) == 2 * word);
    static_assert(sizeof(Matrix<double>) == 3 * word);

    double data[12]{};
    Matrix<double, 3, 4> fixed{data};
    Matrix<double, 3> fixed_rows{data, 4};
    Matrix<double, std::dynamic_extent, 4> fixed_cols{data, 3};
    static_assert(sizeof(fixed.row(0)) == word);
    static_assert(sizeof(fixed_rows.row(0)) == 2 * word);
    static_assert(sizeof(fixed_cols.row(0)) == 2 * word);
    static_assert(!std::same_as<decltype(fixed.row(0)), decltype(fixed_rows.row(0))>);
    static_assert(!std::same_as<decltype(fixed.row(0)), decltype(fixed_cols.row(0))>);
}

TEST_CASE("a matrix takes only the dimensions missing from its type") {
    static_assert(!std::constructible_from<Vector<int, 2>, int*, std::size_t>);
    static_assert(!std::constructible_from<Vector<int>, int*>);
    static_assert(!std::constructible_from<Matrix<int, 2, 3>, int*, std::size_t, std::size_t>);
    static_assert(!std::constructible_from<Matrix<int, 2>, int*, std::size_t, std::size_t>);
    static_assert(!std::constructible_from<Matrix<int>, int*, std::size_t>);

    int data[]{0, 1, 2, 3, 4, 5};
    Matrix<int, 2> fixed_rows{data, 3};
    Matrix<int, std::dynamic_extent, 3> fixed_cols{data, 2};
    CHECK(fixed_rows.cols() == 3);
    CHECK(fixed_rows.row(1).size() == 3);
    CHECK(fixed_rows.col(2)[0] == 4);
    CHECK(fixed_cols.rows() == 2);
    CHECK(fixed_cols.row(1).stride() == 2);
    CHECK(fixed_cols.col(2).size() == 2);
    CHECK(fixed_cols.span().size() == 6);
}

TEST_CASE("a read-only matrix preserves element constness in its views") {
    const int data[]{1, 2};
    Matrix<const int> m{data, 1, 2};
    static_assert(std::same_as<decltype(m(0, 0)), const int&>);
    static_assert(std::same_as<decltype(m.row(0)[0]), const int&>);
    static_assert(std::same_as<decltype(m.col(0)), Vector<const int>>);
    static_assert(std::same_as<decltype(m.col(0)[0]), const int&>);
    static_assert(std::same_as<decltype(m.span()), std::span<const int>>);
}
