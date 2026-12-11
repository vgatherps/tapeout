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

template <FixedString Name>
consteval std::string_view port_name() {
    constexpr std::size_t length = sizeof(Name.data) - 1;
    static_assert(Name.data[length] == '\0', "tapeout: a port name must end in a null character");
    return {Name.data, length};
}

// Generated calls must pass addressable board storage. A const bit-field would bind through a temporary.
template <class T>
class ReadPort {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

public:
    template <class U>
        requires std::same_as<std::remove_const_t<U>, T>
    ReadPort(U& storage) noexcept : value_(storage) {}
    ReadPort(const T&&) = delete;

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
    const T& value_;
};

}  // namespace detail

template <class T, detail::FixedString Name>
class In : public detail::ReadPort<T> {
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    static constexpr std::string_view port_name = detail::port_name<Name>();
    using detail::ReadPort<T>::ReadPort;
};

template <class T, detail::FixedString Name>
class Out {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    static constexpr std::string_view port_name = detail::port_name<Name>();

    template <std::same_as<T> U>
    Out(U& storage) noexcept : value_(storage) {}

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

template <class T, detail::FixedString Name>
class EventIn : public detail::ReadPort<T> {
public:
    static constexpr std::string_view port_name = detail::port_name<Name>();
    using detail::ReadPort<T>::ReadPort;
};

template <class T, detail::FixedString Name>
class EventOut {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

public:
    static constexpr std::string_view port_name = detail::port_name<Name>();

    template <std::same_as<T> U, std::same_as<bool> B>
    EventOut(U& payload, B& trigger) noexcept : payload_(payload), trigger_(trigger) {}

    T& operator*() noexcept { return payload_; }
    void trigger() noexcept { trigger_ = true; }

private:
    T& payload_;
    bool& trigger_;
};

template <class T, detail::FixedString Name>
class Param {
public:
    static constexpr std::string_view port_name = detail::port_name<Name>();

    template <std::same_as<T> U>
    Param(const U& value) : value_(value) {}

    const T& operator*() const noexcept { return value_; }
    const T* operator->() const noexcept { return __builtin_addressof(value_); }

private:
    T value_;
};

}  // namespace tapeout
