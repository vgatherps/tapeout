#pragma once

#include <tapeout/value.hpp>

#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace tapeout::detail {

// The ranges don't overlap. Compilers can't tell, so a plain loop must finish each store before
// the next load. Loading a group first lets them pair the stores.
template <std::size_t ToStep, std::size_t FromStep, class T, std::size_t... I>
[[gnu::always_inline]] inline void copy_group(T* to, const T* from, std::index_sequence<I...>) {
    const T values[]{from[I * FromStep]...};
    ((to[I * ToStep] = values[I]), ...);
}

template <std::size_t Count, std::size_t ToStep, std::size_t FromStep, class T>
[[gnu::always_inline]] inline void copy_steps(T* to, const T* from) {
    constexpr std::size_t group = 16;
    std::size_t i = 0;
    if constexpr (std::is_trivially_copyable_v<T> && std::is_copy_constructible_v<T> &&
                  sizeof(T) <= 16) {
        for (; i + group <= Count; i += group) {
            copy_group<ToStep, FromStep>(
                to + i * ToStep, from + i * FromStep, std::make_index_sequence<group>{});
        }
    }
    for (; i < Count; ++i) to[i * ToStep] = from[i * FromStep];
}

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
