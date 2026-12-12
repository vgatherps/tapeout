#pragma once

#include <tapeout/value.hpp>

#include <concepts>
#include <optional>
#include <type_traits>
#include <utility>

namespace tapeout {

namespace detail {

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

template <class T>
class In : public detail::ReadPort<T> {
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
    using detail::ReadPort<T>::ReadPort;
};

template <class T>
class Out {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");
    static_assert(!std::is_empty_v<T>,
                  "tapeout: an empty value type carries no data and can only be an event payload (EventIn, EventOut)");

public:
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

template <class T>
class EventIn : public detail::ReadPort<T> {
public:
    using detail::ReadPort<T>::ReadPort;
};

template <class T>
class EventOut {
    static_assert(ValueType<T>,
                  "tapeout: a port value type needs a ValueSpec specialization (see tapeout::ValueType in value.hpp)");

public:
    template <std::same_as<T> U, std::same_as<bool> B>
    EventOut(U& payload, B& trigger) noexcept : payload_(payload), trigger_(trigger) {}

    T& operator*() noexcept { return payload_; }
    void trigger() noexcept { trigger_ = true; }

private:
    T& payload_;
    bool& trigger_;
};

template <class T>
class Param {
public:
    template <std::same_as<T> U>
    Param(const U& value) : value_(value) {}

    const T& operator*() const noexcept { return value_; }
    const T* operator->() const noexcept { return __builtin_addressof(value_); }

private:
    T value_;
};

}  // namespace tapeout
