#pragma once

#include <tapeout/value.hpp>

#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>

namespace tapeout::detail {

template <class Array>
inline constexpr std::size_t tensor_alignment =
    sizeof(Array) >= 32 && alignof(Array) < 32 ? 32 : alignof(Array);

template <class T, std::size_t N>
class FixedBuffer {
    // Starting the byte array's lifetime implicitly creates the enclosing T[N]
    // array (C++20 [intro.object]). Construct its elements separately: invalid()
    // is noexcept and may return an immovable value.
    using Array = T[N];
    alignas(T) std::byte storage[sizeof(Array)];

public:
    FixedBuffer() noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            ::new (storage + i * sizeof(T)) T(Value<T>::invalid());
        }
    }
    FixedBuffer(const FixedBuffer&) = delete;
    FixedBuffer& operator=(const FixedBuffer&) = delete;

    Array& values() noexcept { return *std::launder(reinterpret_cast<Array*>(storage)); }

    ~FixedBuffer() requires std::is_trivially_destructible_v<T> = default;
    ~FixedBuffer() {
        for (std::size_t i = N; i != 0; --i) {
            std::destroy_at(std::addressof(values()[i - 1]));
        }
    }
};

}  // namespace tapeout::detail
