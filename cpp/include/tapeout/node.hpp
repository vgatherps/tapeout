#pragma once

#include <tapeout/port.hpp>
#include <tapeout/type.hpp>

#include <cstddef>
#include <tuple>

namespace tapeout {

enum class MethodKind { init, compute, event };

namespace detail {

template <MethodKind Kind, class Owner, FixedString Name, auto Pointer>
struct Method {
    using owner = Owner;
    static constexpr auto kind = Kind;
    static constexpr auto name = Name.view();
    static constexpr auto pointer = Pointer;
};

}  // namespace detail

template <class... Ms>
struct methods {
    // Registry methods are in pack order. Generated calls must not redo overload resolution.
    template <std::size_t I>
    static constexpr auto pointer = std::tuple_element_t<I, std::tuple<Ms...>>::pointer;
};

}  // namespace tapeout

#define TAPEOUT_METHOD(kind, Owner, member) \
    ::tapeout::detail::Method<::tapeout::MethodKind::kind, Owner, TAPEOUT_DETAIL_STRINGIFY(member), &Owner::member>
#define TAPEOUT_OVERLOAD(kind, Owner, member, ...) \
    ::tapeout::detail::Method<::tapeout::MethodKind::kind, Owner, TAPEOUT_DETAIL_STRINGIFY(member), \
                              static_cast<__VA_ARGS__>(&Owner::member)>
