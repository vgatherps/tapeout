#pragma once

#include <tapeout/value.hpp>

#include <concepts>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tapeout {

namespace detail {

template <std::size_t N>
struct FixedString {
    char data[N];

    constexpr FixedString(const char (&literal)[N]) {
        for (std::size_t i = 0; i < N; ++i) {
            data[i] = literal[i];
        }
    }
};

constexpr bool is_ascii_identifier(std::string_view name) {
    if (name.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        const bool digit = c >= '0' && c <= '9';
        if (!letter && !(digit && i > 0)) {
            return false;
        }
    }
    return true;
}

template <FixedString Name>
consteval bool check_port_name() {
    constexpr std::size_t length = sizeof(Name.data) - 1;
    static_assert(Name.data[length] == '\0', "tapeout: a port name must end in a null character");
    if constexpr (Name.data[length] == '\0') {
        static_assert(is_ascii_identifier(std::string_view{Name.data, length}),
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
    const T* valid_ref() const noexcept { return is_valid() ? __builtin_addressof(value_) : nullptr; }
    std::optional<T> valid_copy() const
        requires std::is_copy_constructible_v<T>
    {
        if (is_valid()) {
            return std::optional<T>(std::in_place, value_);
        }
        return std::nullopt;
    }
    const T& get() const noexcept
        requires Value<T>::always_loadable
    {
        return value_;
    }
    const T& operator*() const noexcept
        requires Value<T>::always_loadable
    {
        return value_;
    }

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
    explicit WritePort(U& storage) noexcept : value_(storage) {}
    WritePort(const WritePort&) = default;
    WritePort& operator=(const WritePort&) = delete;

    void set(const T& v) noexcept(std::is_nothrow_copy_assignable_v<T>)
        requires std::is_copy_assignable_v<T>
    {
        value_ = v;
    }
    T& operator*() noexcept { return value_; }
    void invalidate() noexcept { Value<T>::invalidate(value_); }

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
    explicit ParamPort(const U& value) : value_(value) {}

    const T& operator*() const noexcept { return value_; }
    const T* operator->() const noexcept { return __builtin_addressof(value_); }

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

}  // namespace tapeout
