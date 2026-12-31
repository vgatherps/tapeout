#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>

// Put this first in a function or block to let Clang regroup, cancel and fuse the float
// operations written there. Results computed anywhere else don't change. But an operation here can
// combine with the one that produced its input, even in another node: given s = a + b, computing
// s - b here may give a. NaN and infinity checks still work, but a NaN can cancel the same way.
// Boards and node libraries built with Tapeout's CMake functions ignore the sign of zero, which
// Clang needs to do most of this. GCC has no equivalent for single operations and keeps the order.
// The empty statement makes this an error at file scope, where it would affect all later code.
#ifdef __clang__
#define TAPEOUT_ALGEBRAIC \
    _Pragma("clang fp reassociate(on) reciprocal(on) contract(fast)") static_cast<void>(0);
#else
#define TAPEOUT_ALGEBRAIC static_cast<void>(0);
#endif

namespace tapeout {

namespace detail {

template <class U, class T>
concept AlgebraicOperand = std::is_arithmetic_v<U> && std::same_as<std::common_type_t<U, T>, T>;

}  // namespace detail

// A number whose arithmetic may be reordered. In `Algebraic(c) + a * b` that covers the addition
// but not the plain `a * b`. An Algebraic<float> plus a double is a plain double, as in C++.
template <std::floating_point T>
class Algebraic {
public:
    template <detail::AlgebraicOperand<T> U>
    constexpr Algebraic(U value) noexcept : value_(static_cast<T>(value)) {}
    constexpr operator T() const noexcept { return value_; }

    friend constexpr Algebraic operator-(Algebraic a) noexcept { return -a.value_; }

    friend constexpr Algebraic operator+(Algebraic a, Algebraic b) noexcept {
        TAPEOUT_ALGEBRAIC
        return a.value_ + b.value_;
    }
    friend constexpr Algebraic operator-(Algebraic a, Algebraic b) noexcept {
        TAPEOUT_ALGEBRAIC
        return a.value_ - b.value_;
    }
    friend constexpr Algebraic operator*(Algebraic a, Algebraic b) noexcept {
        TAPEOUT_ALGEBRAIC
        return a.value_ * b.value_;
    }
    friend constexpr Algebraic operator/(Algebraic a, Algebraic b) noexcept {
        TAPEOUT_ALGEBRAIC
        return a.value_ / b.value_;
    }

    // Without these, `Algebraic(a) + 2` is ambiguous with the built-in operator.
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator+(Algebraic a, U b) noexcept { return a + Algebraic(b); }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator+(U a, Algebraic b) noexcept { return Algebraic(a) + b; }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator-(Algebraic a, U b) noexcept { return a - Algebraic(b); }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator-(U a, Algebraic b) noexcept { return Algebraic(a) - b; }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator*(Algebraic a, U b) noexcept { return a * Algebraic(b); }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator*(U a, Algebraic b) noexcept { return Algebraic(a) * b; }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator/(Algebraic a, U b) noexcept { return a / Algebraic(b); }
    template <detail::AlgebraicOperand<T> U>
    friend constexpr Algebraic operator/(U a, Algebraic b) noexcept { return Algebraic(a) / b; }

    constexpr Algebraic& operator+=(Algebraic b) noexcept { return *this = *this + b; }
    constexpr Algebraic& operator-=(Algebraic b) noexcept { return *this = *this - b; }
    constexpr Algebraic& operator*=(Algebraic b) noexcept { return *this = *this * b; }
    constexpr Algebraic& operator/=(Algebraic b) noexcept { return *this = *this / b; }

private:
    T value_;
};

template <std::floating_point T>
Algebraic(T) -> Algebraic<T>;

// GCC only reorders a sum in a loop marked for OpenMP SIMD. Tapeout's CMake functions define this
// macro and pass -fopenmp-simd, which doesn't need the OpenMP runtime.
#ifdef TAPEOUT_OPENMP_SIMD
#define TAPEOUT_ALGEBRAIC_SUM _Pragma("omp simd reduction(+ : sum)")
#else
#define TAPEOUT_ALGEBRAIC_SUM
#endif

// Sum anything with size() and operator[], such as a tensor port, a matrix row or a std::span.
template <class X>
auto algebraic_sum(const X& x) noexcept {
    TAPEOUT_ALGEBRAIC
    std::remove_cvref_t<decltype(x[0])> sum = 0;
    static_assert(std::floating_point<decltype(sum)>);
    const std::size_t size = x.size();
    TAPEOUT_ALGEBRAIC_SUM
    for (std::size_t i = 0; i < size; ++i) sum += x[i];
    return sum;
}

// `a` and `b` need the same element type and size.
template <class A, class B>
auto algebraic_dot(const A& a, const B& b) noexcept {
    TAPEOUT_ALGEBRAIC
    std::remove_cvref_t<decltype(a[0])> sum = 0;
    static_assert(std::floating_point<decltype(sum)>);
    static_assert(std::same_as<decltype(sum), std::remove_cvref_t<decltype(b[0])>>);
    const std::size_t size = a.size();
    assert(size == b.size());
    TAPEOUT_ALGEBRAIC_SUM
    for (std::size_t i = 0; i < size; ++i) sum += a[i] * b[i];
    return sum;
}

#undef TAPEOUT_ALGEBRAIC_SUM

}  // namespace tapeout
