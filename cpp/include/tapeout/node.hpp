#pragma once

#include <tapeout/port.hpp>
#include <tapeout/type.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace tapeout {

enum class MethodKind { init, compute, event, cleanup };

namespace detail {

template <auto Pointer>
struct DirectPointer {
    template <class Owner>
    constexpr auto operator()(std::type_identity<Owner>) const noexcept {
        return Pointer;
    }
};

template <MethodKind Kind, class Owner, FixedString Name, class Getter>
struct Method {
    using owner = Owner;
    static constexpr auto kind = Kind;
    static constexpr auto name = Name.view();
    static constexpr auto pointer = Getter{}(std::type_identity<Owner>{});
};

}  // namespace detail

template <detail::FixedString Output, detail::FixedString Function>
struct Shape {
    static constexpr auto name = Output.view();
    static constexpr auto function = Function.view();
};

template <class... Outputs>
struct shapes {};

template <class... Ms>
struct methods {
    // Registry methods are in pack order. Generated calls must not redo overload resolution.
    template <std::size_t I>
    static constexpr auto pointer = std::tuple_element_t<I, std::tuple<Ms...>>::pointer;
};

namespace detail {

// Recover the registered type, including aliases that share a wire type (size_t and uint64_t).
template <class First, class... Rest>
consteval auto init_pointer(methods<First, Rest...>*) {
    if constexpr (First::kind == MethodKind::init) return First::pointer;
    else return init_pointer(static_cast<methods<Rest...>*>(nullptr));
}

template <class T, FixedString Name>
auto param_tuple(Param<T, Name>*) -> std::tuple<T>;
auto param_tuple(...) -> std::tuple<>;

template <class R, class... Args>
auto init_params(R (*)(Args...)) -> decltype(std::tuple_cat(param_tuple(static_cast<Args*>(nullptr))...));

template <class Node>
using param_t = std::tuple_element_t<0, decltype(init_params(
    init_pointer(static_cast<typename Node::tapeout_methods*>(nullptr))))>;

}  // namespace detail
}  // namespace tapeout

#define TAPEOUT_METHOD(kind, Owner, member) \
    ::tapeout::detail::Method<::tapeout::MethodKind::kind, Owner, TAPEOUT_DETAIL_STRINGIFY(member), \
                              decltype([](auto _to_id) { return &decltype(_to_id)::type::member; })>
#define TAPEOUT_OVERLOAD(kind, Owner, member, ...) \
    ::tapeout::detail::Method<::tapeout::MethodKind::kind, Owner, TAPEOUT_DETAIL_STRINGIFY(member), \
                              ::tapeout::detail::DirectPointer<static_cast<__VA_ARGS__>(&Owner::member)>>
