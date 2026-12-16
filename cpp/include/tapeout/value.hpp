#pragma once

#include <tapeout/type.hpp>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <string_view>
#include <type_traits>

#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "tapeout: NaN is the invalid value of double and float, and finite-math-only builds fold std::isnan to false. Build without -ffast-math, -ffinite-math-only or -Ofast."
#endif

namespace tapeout {

struct Unit {};

// Value<T> inherits its customizations, so leave them non-final. ValueSpec<T>::invalid() initializes storage,
// invalidate(v) marks existing storage invalid and is_valid(v) tests it. All three and ~T() must be noexcept.
// Only supply name if the registry name differs from the short C++ name.
template <class T>
struct ValueSpec;

// Specialize any trait with std::true_type to opt in. AlwaysLoadable permits reads even when invalid.
// PassByValue stores a trivially copyable value (at most 16 bytes) directly inside read ports so out-of-line
// calls pass it in registers (e.g. FP registers for double/float) instead of by reference.
template <class T>
struct AlwaysLoadable : std::false_type {};

template <class T>
struct PassByValue : std::false_type {};

namespace detail {

template <class Trait>
concept BooleanTrait = requires {
    requires std::same_as<decltype(Trait::value), const bool>;
    typename std::bool_constant<Trait::value>;
    requires (!std::is_final_v<Trait>);
};

template <class T>
concept ValidName = !requires { ValueSpec<T>::name; } || requires {
    requires std::same_as<decltype(ValueSpec<T>::name), const std::string_view>;
    typename std::integral_constant<std::size_t, ValueSpec<T>::name.size()>;
};

}  // namespace detail

template <class T>
concept ValueType = detail::BooleanTrait<AlwaysLoadable<T>> &&
                    detail::BooleanTrait<PassByValue<T>> &&
                    (!PassByValue<T>::value ||
                     (std::is_trivially_copyable_v<T> && std::is_trivially_copy_constructible_v<T> &&
                      std::is_trivially_destructible_v<T> && sizeof(T) <= 16)) &&
                    detail::ValidName<T> && requires(const T& cv) {
    { ValueSpec<T>::invalid() } noexcept -> std::same_as<T>;
    requires std::same_as<decltype(&ValueSpec<T>::invalidate), void (*)(T&) noexcept>;
    { ValueSpec<T>::is_valid(cv) } noexcept -> std::same_as<bool>;
    requires (!std::is_final_v<ValueSpec<T>>);
    requires std::is_nothrow_destructible_v<T>;
};

template <ValueType T>
struct Value : ValueSpec<T>, AlwaysLoadable<T>, PassByValue<T> {
    static constexpr bool always_loadable = AlwaysLoadable<T>::value;
    static constexpr bool has_fields = detail::field_count<T> != 0;
    static constexpr bool pass_by_value = PassByValue<T>::value;
    static constexpr std::string_view name = [] {
        if constexpr (requires { ValueSpec<T>::name; }) {
            return ValueSpec<T>::name;
        } else {
            return detail::unqualified(CppType<T>::name);
        }
    }();
};

template <>
struct ValueSpec<double> {
    static constexpr std::string_view name = "F64";
    static constexpr double invalid() noexcept { return std::numeric_limits<double>::quiet_NaN(); }
    static constexpr void invalidate(double& v) noexcept { v = invalid(); }
    static bool is_valid(const double& v) noexcept { return !std::isnan(v); }
};

template <>
struct AlwaysLoadable<double> : std::true_type {};

template <>
struct PassByValue<double> : std::true_type {};

template <>
struct ValueSpec<float> {
    static constexpr std::string_view name = "F32";
    static constexpr float invalid() noexcept { return std::numeric_limits<float>::quiet_NaN(); }
    static constexpr void invalidate(float& v) noexcept { v = invalid(); }
    static bool is_valid(const float& v) noexcept { return !std::isnan(v); }
};

template <>
struct AlwaysLoadable<float> : std::true_type {};

template <>
struct PassByValue<float> : std::true_type {};

template <>
struct ValueSpec<Unit> {
    static constexpr Unit invalid() noexcept { return Unit{}; }
    static constexpr void invalidate(Unit&) noexcept {}
    static constexpr bool is_valid(const Unit&) noexcept { return true; }
};

template <>
struct AlwaysLoadable<Unit> : std::true_type {};

}  // namespace tapeout

TAPEOUT_TYPE(tapeout::Unit, "tapeout/value.hpp");
