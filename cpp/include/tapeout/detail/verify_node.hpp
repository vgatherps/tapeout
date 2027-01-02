#pragma once

#include <tapeout/detail/param_scalar.hpp>
#include <tapeout/name.hpp>
#include <tapeout/node.hpp>
#include <tapeout/type.hpp>
#include <tapeout/value.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace tapeout::detail {

template <class ValueT, bool ExpectedCopyAssignable>
consteval bool verify_value_contract() {
    static_assert(std::is_nothrow_destructible_v<ValueT>,
                  "tapeout: value specialization destructor must be noexcept");
    if constexpr (ExpectedCopyAssignable) {
        static_assert(std::is_copy_assignable_v<ValueT>,
                      "tapeout: value specialization is not copy-assignable as advertised");
    }
    static_assert(sizeof(tapeout::Value<ValueT>) > 0,
                  "tapeout: value specialization must provide tapeout::Value<T>");
    return std::is_nothrow_destructible_v<ValueT> &&
           (!ExpectedCopyAssignable || std::is_copy_assignable_v<ValueT>);
}

template <class Methods>
struct methods_tuple;

template <class... Ms>
struct methods_tuple<methods<Ms...>> {
    using type = std::tuple<Ms...>;
};

template <bool Matches>
consteval bool verify_tensor_size() {
    static_assert(Matches,
                  "tapeout: tensor size in the graph differs from the size this port declares");
    return true;
}

template <class Arg, class Declared>
inline constexpr bool port_matches = std::is_same_v<Arg, Declared>;

template <class T, FixedString Name, std::size_t N>
    requires (N != std::dynamic_extent)
inline constexpr bool port_matches<ListIn<T, Name, N>, ListIn<T, Name>> = true;

template <template <class, FixedString> class Port, FixedString Name, class Arg, class Declared>
    requires FixedTensorArgument<Arg, Declared>
inline constexpr bool port_matches<Port<Arg, Name>, Port<Declared, Name>> =
    verify_tensor_size<tensor_size_matches<Arg, Declared>()>();

// Table is a pointer because Clang 18 can't match an array reference in the specialization below.
template <class Port, auto Table>
struct TensorListPort {};

template <Tensor V, auto Table, std::size_t Count>
consteval bool list_sizes_match() {
    constexpr auto& sizes = TensorTraits<V>::extents;
    for (std::size_t member = 0; member < Count; ++member) {
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] != std::dynamic_extent && sizes[i] != Table[member].dims[i]) return false;
        }
    }
    return true;
}

template <class Graph, std::size_t Count, auto Table, Tensor V, FixedString Name, std::size_t N>
    requires std::is_same_v<typename TensorTraits<V>::list_entry, std::remove_cvref_t<decltype(Table[0])>>
inline constexpr bool port_matches<TensorListPort<ListIn<Graph, Name, Count>, Table>, ListIn<V, Name, N>> =
    verify_tensor_size<list_sizes_match<V, Table, Count>()>() &&
    port_matches<ListIn<Graph, Name, Count>, ListIn<V, Name, N>>;

template <class F>
struct verify_sig {
    static constexpr bool valid = false;
};
template <class R, class... Args>
struct verify_sig<R (*)(Args...)> {
    static constexpr bool valid = true;
    static constexpr bool is_static = true;
    using owner = void;
    using result = R;

    template <class... Expected>
    static consteval bool matches_ports() {
        if constexpr (sizeof...(Expected) == sizeof...(Args)) return (port_matches<Expected, Args> && ...);
        else return false;
    }
};
template <class R, class... Args>
struct verify_sig<R (*)(Args...) noexcept> : verify_sig<R (*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...)> : verify_sig<R (*)(Args...)> {
    using owner = C;
    static constexpr bool is_static = false;
};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) noexcept> : verify_sig<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) const> : verify_sig<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) const noexcept> : verify_sig<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) &> : verify_sig<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) & noexcept> : verify_sig<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) const &> : verify_sig<R (C::*)(Args...)> {};
template <class R, class C, class... Args>
struct verify_sig<R (C::*)(Args...) const & noexcept> : verify_sig<R (C::*)(Args...)> {};

template <class Node, bool ExpectedHasState, std::size_t ExpectedMethodCount>
consteval bool verify_node_contract() {
    static_assert(std::is_nothrow_destructible_v<Node>,
                  "tapeout: specialization destructor must be noexcept");
    static_assert((!std::is_empty_v<Node>) == ExpectedHasState,
                  "tapeout: specialization statefulness (has_state) does not match registry family contract");
    using mt = typename methods_tuple<typename Node::tapeout_methods>::type;
    static_assert(std::tuple_size_v<mt> == ExpectedMethodCount,
                  "tapeout: specialization method count does not match registry family contract");
    return std::is_nothrow_destructible_v<Node> && ((!std::is_empty_v<Node>) == ExpectedHasState) &&
           (std::tuple_size_v<mt> == ExpectedMethodCount);
}

template <class Node, std::size_t Index, MethodKind ExpectedKind, FixedString ExpectedName, bool ExpectedStatic,
          class... ExpectedPorts>
consteval bool verify_method_contract() {
    using mt = typename methods_tuple<typename Node::tapeout_methods>::type;
    using tag = std::tuple_element_t<Index, mt>;
    using sig = verify_sig<std::remove_cv_t<decltype(tag::pointer)>>;
    static_assert(sig::valid, "tapeout: specialization method has invalid signature");
    static_assert(std::is_same_v<typename tag::owner, Node>,
                  "tapeout: specialization method tag owner does not match node specialization");
    static_assert(tag::pointer != nullptr,
                  "tapeout: specialization method pointer must not be null");
    static_assert(tag::kind == ExpectedKind,
                  "tapeout: specialization method kind does not match registry family contract");
    static_assert(tag::name == ExpectedName.view(),
                  "tapeout: specialization method name/order does not match registry family contract");
    static_assert(sig::is_static == ExpectedStatic,
                  "tapeout: specialization method receiver (static vs member) does not match registry family contract");
    if constexpr (!ExpectedStatic) {
        static_assert(std::is_same_v<typename sig::owner, Node>,
                      "tapeout: specialization method receiver owner does not match node type");
    }
    if constexpr (ExpectedKind == MethodKind::init) {
        static_assert(std::is_same_v<typename sig::result, Node>,
                      "tapeout: specialization init method must return node type");
    } else {
        static_assert(std::is_void_v<typename sig::result>,
                      "tapeout: specialization compute/event method must return void");
    }
    if constexpr (ExpectedKind == MethodKind::cleanup) {
        static_assert(std::is_nothrow_invocable_v<decltype(tag::pointer), Node&>,
                      "tapeout: cleanup is noexcept");
    }
    static_assert(sig::template matches_ports<ExpectedPorts...>(),
                  "tapeout: specialization method port types/names do not match registry family contract");
    return true;
}

template <class Node, std::size_t ExpectedArity>
consteval bool verify_nttp_arity() {
    using values_tuple = std::remove_cv_t<decltype(CppType<Node>::nttp_values)>;
    static_assert(std::tuple_size_v<values_tuple> == ExpectedArity,
                  "tapeout: specialization NTTP arity does not match registry (possible stale header)");
    return std::tuple_size_v<values_tuple> == ExpectedArity;
}

template <class Node, std::size_t ArgIndex, FixedString ExpectedName, FixedString ExpectedKind,
          class ExpectedCppType>
consteval bool verify_nttp_scalar_arg() {
    using values_tuple = std::remove_cv_t<decltype(CppType<Node>::nttp_values)>;
    using params_tuple = typename CppType<Node>::nttp_params;
    static_assert(ArgIndex < std::tuple_size_v<values_tuple>,
                  "tapeout: specialization NTTP arity does not match registry");
    static_assert(ArgIndex < std::tuple_size_v<params_tuple>,
                  "tapeout: specialization NTTP parameter list arity does not match registry");
    using param_decl = std::tuple_element_t<ArgIndex, params_tuple>;
    static_assert(param_decl::name == ExpectedName.view(),
                  "tapeout: specialization NTTP parameter name/order does not match registry (possible stale header)");
    using actual_t = std::remove_cv_t<std::tuple_element_t<ArgIndex, values_tuple>>;
    static_assert(nttp_scalar<actual_t>().name == ExpectedKind.view(),
                  "tapeout: specialization scalar NTTP type does not match registry (possible stale header)");
    static_assert(std::is_same_v<actual_t, ExpectedCppType>,
                  "tapeout: specialization scalar NTTP C++ type does not match registry (possible stale header)");
    using declared_t = std::remove_cv_t<typename param_decl::type>;
    static_assert(
        std::is_same_v<declared_t, ExpectedCppType>,
        "tapeout: specialization scalar NTTP declared parameter C++ type does not match registry (possible stale header)");
    return true;
}

template <class Node, std::size_t ArgIndex, FixedString ExpectedName, class ExpectedStruct>
consteval bool verify_nttp_struct_arg() {
    using values_tuple = std::remove_cv_t<decltype(CppType<Node>::nttp_values)>;
    using params_tuple = typename CppType<Node>::nttp_params;
    static_assert(ArgIndex < std::tuple_size_v<values_tuple>,
                  "tapeout: specialization NTTP arity does not match registry");
    static_assert(ArgIndex < std::tuple_size_v<params_tuple>,
                  "tapeout: specialization NTTP parameter list arity does not match registry");
    using param_decl = std::tuple_element_t<ArgIndex, params_tuple>;
    static_assert(param_decl::name == ExpectedName.view(),
                  "tapeout: specialization NTTP parameter name/order does not match registry (possible stale header)");
    using actual_t = std::remove_cv_t<std::tuple_element_t<ArgIndex, values_tuple>>;
    static_assert(std::is_same_v<actual_t, ExpectedStruct>,
                  "tapeout: specialization struct NTTP type does not match registry (possible stale header)");
    using declared_t = std::remove_cv_t<typename param_decl::type>;
    static_assert(
        std::is_same_v<declared_t, ExpectedStruct>,
        "tapeout: specialization struct NTTP declared parameter C++ type does not match registry (possible stale header)");
    return true;
}

template <class FieldType, FixedString ExpectedKind, class ExpectedCppType>
consteval bool verify_nttp_field_type() {
    using actual_t = std::remove_cvref_t<FieldType>;
    static_assert(nttp_scalar<actual_t>().name == ExpectedKind.view(),
                  "tapeout: NTTP struct field type does not match registry (possible stale header)");
    static_assert(std::is_same_v<actual_t, ExpectedCppType>,
                  "tapeout: NTTP struct field C++ type does not match registry (possible stale header)");
    return true;
}

struct any_init {
    template <class T>
    operator T() const noexcept;
};

template <class T, std::size_t... I>
consteval bool brace_constructible_with(std::index_sequence<I...>) {
    return requires { T{((void)I, any_init{})...}; };
}

template <class StructT, std::size_t ExpectedFieldCount>
consteval bool verify_param_struct_arity() {
    static_assert(std::is_aggregate_v<StructT>, "tapeout: parameter struct must be an aggregate");
    static_assert(brace_constructible_with<StructT>(std::make_index_sequence<ExpectedFieldCount>{}),
                  "tapeout: parameter struct field count is smaller than registry (possible stale header)");
    static_assert(!brace_constructible_with<StructT>(std::make_index_sequence<ExpectedFieldCount + 1>{}),
                  "tapeout: parameter struct has extra/defaulted fields not present in registry (possible stale header)");
    return true;
}

}  // namespace tapeout::detail
