#pragma once

#include <tapeout/node.hpp>
#include <tapeout/port.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace tapeout {

enum class PortAccess { read, write };
enum class PortKind {
    scalar, tensor, aggregate_scalar, aggregate_tensor, event_payload, event_tensor_payload, event, event_tensor, param
};

namespace detail {

template <class Methods>
struct methods_tuple;

template <class... Ms>
struct methods_tuple<methods<Ms...>> {
    using type = std::tuple<Ms...>;
};

template <class... Args>
struct PortList {
    static constexpr std::size_t size = sizeof...(Args);
};

template <class F>
struct method_signature {
    static constexpr bool valid = false;
};
template <class R, class... Args>
struct method_signature<R (*)(Args...)> {
    static constexpr bool valid = true;
    static constexpr bool is_static = true;
    using owner = void;
    using result = R;
    using ports = PortList<Args...>;
};
template <class R, class... Args>
struct method_signature<R (*)(Args...) noexcept> : method_signature<R (*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...)> : method_signature<R (*)(Args...)> {
    using owner = C;
    static constexpr bool is_static = false;
};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) noexcept> : method_signature<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) const> : method_signature<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) const noexcept> : method_signature<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) &> : method_signature<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) & noexcept> : method_signature<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) const &> : method_signature<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...) const & noexcept> : method_signature<R (C::*)(Args...)> {};

template <class T, PortAccess Access, PortKind Kind, bool Ephemeral = false, bool Immutable = false>
struct PortInfo {
    using value = T;
    using element = typename TensorTraits<T>::element;
    static constexpr PortAccess access = Access;
    static constexpr PortKind kind = Kind;
    static constexpr bool ephemeral = Ephemeral;
    static constexpr bool immutable = Immutable;
};

template <class F>
struct port_traits;
template <class T, FixedString Name>
struct port_traits<In<T, Name>> : PortInfo<T, PortAccess::read, Tensor<T> ? PortKind::tensor : PortKind::scalar> {};
template <class T, FixedString Name, std::size_t N>
struct port_traits<ListIn<T, Name, N>>
    : PortInfo<T, PortAccess::read, Tensor<T> ? PortKind::aggregate_tensor : PortKind::aggregate_scalar> {
    static constexpr std::size_t length = N;
};
template <class T, FixedString Name>
struct port_traits<Out<T, Name>> : PortInfo<T, PortAccess::write, Tensor<T> ? PortKind::tensor : PortKind::scalar> {};
template <class T, FixedString Name>
struct port_traits<EphemeralOut<T, Name>>
    : PortInfo<T, PortAccess::write, Tensor<T> ? PortKind::tensor : PortKind::scalar, true> {};
template <class T, FixedString Name>
struct port_traits<ConstOut<T, Name>> : PortInfo<T, PortAccess::write, PortKind::scalar, false, true> {};
template <class T, FixedString Name>
struct port_traits<EventIn<T, Name>>
    : PortInfo<T, PortAccess::read, Tensor<T> ? PortKind::event_tensor_payload : PortKind::event_payload> {};
template <class T, FixedString Name>
struct port_traits<EventOut<T, Name>>
    : PortInfo<T, PortAccess::write, Tensor<T> ? PortKind::event_tensor : PortKind::event> {};
template <class T, FixedString Name>
struct port_traits<Param<T, Name>> : PortInfo<T, PortAccess::read, PortKind::param> {};

template <class F>
concept Port = requires { typename port_traits<F>::value; };

template <class Tag>
using ports_of = typename method_signature<std::remove_cv_t<decltype(Tag::pointer)>>::ports;

}  // namespace detail
}  // namespace tapeout
