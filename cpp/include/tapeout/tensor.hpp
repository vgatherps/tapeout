#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

namespace tapeout {

template <class T, std::size_t N = std::dynamic_extent>
class Vector {
    static_assert(N > 0, "tapeout: a vector length must be positive");

public:
    constexpr explicit Vector(T* data) noexcept requires (N != std::dynamic_extent) : values_(data, N) {}
    constexpr Vector(T* data, std::size_t size) noexcept requires (N == std::dynamic_extent) : values_(data, size) {}

    template <class U>
        requires std::same_as<T, const U>
    constexpr Vector(Vector<U, N> other) noexcept : values_(other.span()) {}

    constexpr T* data() const noexcept { return values_.data(); }
    constexpr std::size_t size() const noexcept { return values_.size(); }
    constexpr std::span<T, N> span() const noexcept { return values_; }

    constexpr T& operator[](std::size_t i) const noexcept {
        assert(i < size());
        return data()[i];
    }

private:
    std::span<T, N> values_;
};

namespace detail {

// Separate axis types let even equal fixed dimensions share an address.
template <std::size_t N, std::size_t Axis>
struct TensorExtent {
    static constexpr std::size_t value = N;
};

template <std::size_t Axis>
struct TensorExtent<std::dynamic_extent, Axis> {
    std::size_t value;
};

template <class T, std::size_t Size, std::size_t Stride>
class SteppedRow {
public:
    constexpr SteppedRow(T* data, TensorExtent<Size, 1> size, TensorExtent<Stride, 0> stride) noexcept
        : data_(data), size_(size), stride_(stride) {}

    constexpr T* data() const noexcept { return data_; }
    constexpr std::size_t size() const noexcept { return size_.value; }
    constexpr std::size_t stride() const noexcept { return stride_.value; }

    constexpr T& operator[](std::size_t i) const noexcept {
        assert(i < size());
        return data_[i * stride()];
    }

private:
    T* data_;
    [[no_unique_address]] TensorExtent<Size, 1> size_;
    [[no_unique_address]] TensorExtent<Stride, 0> stride_;
};

}  // namespace detail

template <class T, std::size_t R = std::dynamic_extent, std::size_t C = std::dynamic_extent>
class Matrix {
    static constexpr bool dynamic_rows = R == std::dynamic_extent;
    static constexpr bool dynamic_cols = C == std::dynamic_extent;
    static_assert(R > 0 && C > 0, "tapeout: matrix dimensions must be positive");
    static_assert(dynamic_rows || dynamic_cols || R <= PTRDIFF_MAX / sizeof(T) / C,
                  "tapeout: fixed matrix is too large to address");
    static constexpr std::size_t extent = dynamic_rows || dynamic_cols ? std::dynamic_extent : R * C;

public:
    constexpr explicit Matrix(T* data) noexcept requires (!dynamic_rows && !dynamic_cols) : data_(data) {}
    constexpr Matrix(T* data, std::size_t rows) noexcept requires (dynamic_rows && !dynamic_cols)
        : data_(data), rows_{rows} {}
    constexpr Matrix(T* data, std::size_t cols) noexcept requires (!dynamic_rows && dynamic_cols)
        : data_(data), cols_{cols} {}
    constexpr Matrix(T* data, std::size_t rows, std::size_t cols) noexcept requires (dynamic_rows && dynamic_cols)
        : data_(data), rows_{rows}, cols_{cols} {}

    constexpr T* data() const noexcept { return data_; }
    constexpr std::size_t rows() const noexcept { return rows_.value; }
    constexpr std::size_t cols() const noexcept { return cols_.value; }
    constexpr std::size_t size() const noexcept { return rows() * cols(); }
    constexpr std::span<T, extent> span() const noexcept { return std::span<T, extent>{data_, size()}; }

    constexpr T& operator()(std::size_t r, std::size_t c) const noexcept {
        assert(r < rows() && c < cols());
        return data_[c * rows() + r];
    }

    constexpr detail::SteppedRow<T, C, R> row(std::size_t r) const noexcept {
        assert(r < rows());
        return {cols() == 0 ? data_ : data_ + r, cols_, rows_};
    }

    constexpr Vector<T, R> col(std::size_t c) const noexcept {
        assert(c < cols());
        T* start = data_ + c * rows();
        if constexpr (dynamic_rows) {
            return Vector<T, R>{start, rows()};
        } else {
            return Vector<T, R>{start};
        }
    }

private:
    T* data_;
    [[no_unique_address]] detail::TensorExtent<R, 0> rows_;
    [[no_unique_address]] detail::TensorExtent<C, 1> cols_;
};

}  // namespace tapeout
