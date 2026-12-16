#pragma once

#include <tapeout/name.hpp>
#include <tapeout/value.hpp>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <exception>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tapeout {

namespace detail {

template <FixedString Name>
consteval bool check_port_name() {
    constexpr std::size_t length = sizeof(Name.data) - 1;
    static_assert(Name.data[length] == '\0', "tapeout: a port name must end in a null character");
    if constexpr (Name.data[length] == '\0') {
        static_assert(is_identifier(std::string_view{Name.data, length}),
                      "tapeout: every port name is an ASCII identifier");
    }
    return true;
}

template <class T>
inline constexpr bool pass_by_value_v = false;
template <ValueType T>
inline constexpr bool pass_by_value_v<T> = Value<T>::pass_by_value;

// Generated calls must pass addressable board storage. A const bit-field would bind through a temporary.
template <class T>
class ReadPort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

    using Storage = std::conditional_t<pass_by_value_v<T>, T, const T&>;

public:
    template <class U>
        requires std::same_as<std::remove_const_t<U>, T>
    explicit ReadPort(U& storage) noexcept : value_(storage) {}
    ReadPort(const T&&) = delete;
    ReadPort(const ReadPort&) = default;
    ReadPort& operator=(const ReadPort&) = delete;

    bool is_valid() const noexcept { return Value<T>::is_valid(value_); }
    const T* valid_ref() const & noexcept { return is_valid() ? __builtin_addressof(value_) : nullptr; }
    const T* valid_ref() const && requires pass_by_value_v<T> = delete;
    std::optional<T> valid_copy() const
        requires std::is_copy_constructible_v<T>
    {
        if (is_valid()) {
            return std::optional<T>(std::in_place, value_);
        }
        return std::nullopt;
    }
    const T& get() const & noexcept
        requires Value<T>::always_loadable
    {
        return value_;
    }
    const T& get() const && requires pass_by_value_v<T> = delete;
    const T& operator*() const & noexcept
        requires Value<T>::always_loadable
    {
        return value_;
    }
    const T& operator*() const && requires pass_by_value_v<T> = delete;

private:
    Storage value_;
};

template <class T>
class WritePort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    template <std::same_as<T> U>
    constexpr explicit WritePort(U& storage) noexcept : value_(storage) {}
    constexpr WritePort(const WritePort&) = default;
    WritePort& operator=(const WritePort&) = delete;

    constexpr void set(const T& v) noexcept(std::is_nothrow_copy_assignable_v<T>)
        requires std::is_copy_assignable_v<T>
    {
        value_ = v;
    }
    constexpr T& operator*() noexcept { return value_; }
    constexpr void invalidate() noexcept { Value<T>::invalidate(value_); }

private:
    T& value_;
};

template <class T>
class EventOutPort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

public:
    template <std::same_as<T> U, std::same_as<bool> B>
    explicit EventOutPort(U& payload, B& trigger) noexcept : payload_(payload), trigger_(trigger) {}
    EventOutPort(const EventOutPort&) = default;
    EventOutPort& operator=(const EventOutPort&) = delete;

    T& operator*() noexcept { return payload_; }
    void trigger() noexcept { trigger_ = true; }

private:
    T& payload_;
    bool& trigger_;
};

template <class T>
class ParamPort {
public:
    template <std::same_as<T> U>
    constexpr explicit ParamPort(const U& value) : value_(value) {}

    constexpr const T& operator*() const & noexcept { return value_; }
    const T& operator*() const && = delete;
    constexpr const T* operator->() const & noexcept { return __builtin_addressof(value_); }
    const T* operator->() const && = delete;

private:
    T value_;
};

}  // namespace detail

template <class T, detail::FixedString Name>
class In : public detail::ReadPort<T> {
    static_assert(detail::check_port_name<Name>());
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::ReadPort<T>::ReadPort;
};

template <class T, detail::FixedString Name>
class Out : public detail::WritePort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::WritePort<T>::WritePort;
};

// Storage may be uninitialized. Every invocation that returns normally must set, emplace or invalidate
// the entire output exactly once. Never read prior contents or retain a port or storage reference.
template <class T, detail::FixedString Name>
class
#if __has_cpp_attribute(clang::trivial_abi)
    [[clang::trivial_abi]]
#endif
    EphemeralOut {
    static_assert(detail::check_port_name<Name>());
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");
    static_assert(std::is_trivially_default_constructible_v<T> && std::is_trivially_copyable_v<T> &&
                      std::is_trivially_copy_assignable_v<T>,
                  "tapeout: EphemeralOut requires trivial default construction, copying and assignment; use Out otherwise");

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    template <std::same_as<T> U>
    explicit EphemeralOut(U& storage) noexcept : ptr_(__builtin_addressof(storage)) {}
    EphemeralOut(const EphemeralOut&) = delete;
    EphemeralOut& operator=(const EphemeralOut&) = delete;
#ifndef NDEBUG
    ~EphemeralOut() {
        assert((ptr_ == nullptr || std::uncaught_exceptions() > 0) && "EphemeralOut must be set or invalidated");
    }
#endif

    void set(const T& v) noexcept { write(v); }
    void invalidate() noexcept { write(Value<T>::invalid()); }

    template <class... Args>
        requires std::constructible_from<T, Args...>
    T& emplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
        return write(T(std::forward<Args>(args)...));
    }

private:
    // Deleting every copy and move constructor would force indirect passing even with trivial_abi.
    EphemeralOut(EphemeralOut&&) = default;

    T& write(const T& value) noexcept {
        assert(ptr_ != nullptr && "EphemeralOut is written once per call");
        return *std::exchange(ptr_, nullptr) = value;
    }

    T* ptr_;
};

template <class T, detail::FixedString Name>
class EventIn : public detail::ReadPort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::ReadPort<T>::ReadPort;
};

template <class T, detail::FixedString Name>
class EventOut : public detail::EventOutPort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::EventOutPort<T>::EventOutPort;
};

template <class T, detail::FixedString Name>
class Param : public detail::ParamPort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::ParamPort<T>::ParamPort;
};

// Immutable compile-time output written by a stateless init taking no read ports.
// Both Value<T>::invalid() and the init(...) call must be constant-evaluable; registered nodes
// are verified in consteval and generated boards evaluate init into inline constexpr storage.
template <class T, detail::FixedString Name>
class ConstOut : public detail::WritePort<T> {
    static_assert(detail::check_port_name<Name>());

public:
    static constexpr std::string_view port_name{Name.data, sizeof(Name.data) - 1};
    using detail::WritePort<T>::WritePort;
};

}  // namespace tapeout
