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
    union { T values_[N]; };

public:
    FixedBuffer() noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            // Construct directly: invalid() may return an immovable value.
            ::new (std::addressof(values_[i])) T(Value<T>::invalid());
        }
    }
    FixedBuffer(const FixedBuffer&) = delete;
    FixedBuffer& operator=(const FixedBuffer&) = delete;

    auto& values() noexcept { return values_; }

    ~FixedBuffer() requires std::is_trivially_destructible_v<T> = default;
    ~FixedBuffer() {
        for (std::size_t i = N; i != 0; --i) {
            std::destroy_at(std::addressof(values_[i - 1]));
        }
    }
};

}  // namespace tapeout::detail
