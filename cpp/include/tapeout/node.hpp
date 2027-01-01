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

}  // namespace tapeout

#define TAPEOUT_METHOD(kind, Owner, member) \
    ::tapeout::detail::Method<::tapeout::MethodKind::kind, Owner, TAPEOUT_DETAIL_STRINGIFY(member), \
                              decltype([](auto _to_id) { return &decltype(_to_id)::type::member; })>
#define TAPEOUT_OVERLOAD(kind, Owner, member, ...) \
    ::tapeout::detail::Method<::tapeout::MethodKind::kind, Owner, TAPEOUT_DETAIL_STRINGIFY(member), \
                              ::tapeout::detail::DirectPointer<static_cast<__VA_ARGS__>(&Owner::member)>>
