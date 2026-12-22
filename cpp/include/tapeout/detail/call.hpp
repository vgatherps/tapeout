#pragma once

#include <tapeout/port.hpp>

#include <cstddef>
#include <type_traits>

namespace tapeout::detail {

// Only EventOut has a flag index. Scalar ports take references, tensor ports take pointers.
template <class Port, std::size_t... Flag>
struct CallPort;

template <template <class, FixedString> class P, class T, FixedString Name, std::size_t... Flag>
struct CallPort<P<T, Name>, Flag...> {
    using Port = P<T, Name>;
    using Element = typename TensorTraits<T>::element;
    static constexpr bool read = std::is_same_v<Port, In<T, Name>> || std::is_same_v<Port, EventIn<T, Name>> ||
                                 std::is_same_v<Port, Param<T, Name>>;
    using Value = std::conditional_t<read, const Element, Element>;
    // Non-trivial values can access their own storage through internal pointers.
    using Pointer = std::conditional_t<std::is_trivially_copyable_v<Element>, Value* __restrict__, Value*>;

    static constexpr Port bind(Value* data, bool* flags) {
        if constexpr (Tensor<T>) return Port{data, flags[Flag]...};
        else return Port{*data, flags[Flag]...};
    }
};

// Never restrict the receiver: a node may keep a pointer into its own state.
template <auto Method, class... Ports, class State>
constexpr auto call(State state, bool* flags, typename Ports::Pointer... data) {
    if constexpr (std::is_member_function_pointer_v<decltype(Method)>) {
#if __has_cpp_attribute(clang::always_inline)
        [[clang::always_inline]]
#endif
        return (state->*Method)(Ports::bind(data, flags)...);
    } else {
#if __has_cpp_attribute(clang::always_inline)
        [[clang::always_inline]]
#endif
        return Method(Ports::bind(data, flags)...);
    }
}

}  // namespace tapeout::detail
