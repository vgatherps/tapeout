#pragma once

#include <tapeout/detail/param_scalar.hpp>
#include <tapeout/name.hpp>
#include <tapeout/node.hpp>
#include <tapeout/port.hpp>
#include <tapeout/type.hpp>

#include <rfl/field_names_t.hpp>
#include <rfl/internal/cpp20/num_fields.hpp>
#include <rfl/internal/ptr_tuple_t.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tapeout {

enum class PortAccess { read, write };
enum class PortKind {
    scalar, tensor, aggregate_scalar, aggregate_tensor, event_payload, event_tensor_payload, event, event_tensor, param
};

namespace detail {

constexpr bool is_event_input(PortKind kind) {
    return kind == PortKind::event_payload || kind == PortKind::event_tensor_payload;
}

template <class Tag>
inline constexpr bool is_method = false;
template <MethodKind Kind, class Owner, FixedString Name, class Getter>
inline constexpr bool is_method<Method<Kind, Owner, Name, Getter>> = true;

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

// The address of type_tag<T> identifies T in constant expressions.
template <class T>
inline constexpr char type_tag = 0;

template <class... B>
consteval bool all_of(B... results) {
    return (results && ...);
}

template <class S>
consteval bool fields_are_named() {
    for (const std::string_view name : CppType<S>::field_names) {
        if (!is_identifier(name)) {
            return false;
        }
    }
    return true;
}

template <class S>
consteval bool no_python_keyword_fields() {
    for (const std::string_view name : CppType<S>::field_names) {
        if (is_python_keyword(name)) {
            return false;
        }
    }
    return true;
}

template <class T>
consteval bool check_cpp_type() {
    constexpr bool declared = requires { CppType<T>::name; CppType<T>::header; };
    static_assert(declared, "tapeout: declare the public spelling and header with TAPEOUT_TYPE");
    return declared;
}

struct ParamField {
    std::string_view name;
    std::string_view type;
    std::string_view cpp_type;
};

// Use the raw member pointers: a serialization view can unwrap or flatten non-scalar fields.
template <class T, class F>
constexpr auto visit_param_fields(F f) {
    return f(static_cast<rfl::field_names_t<T>*>(nullptr), static_cast<rfl::internal::ptr_tuple_t<T>*>(nullptr));
}

template <class T, class... Parents>
consteval bool check_param_type() {
    constexpr auto kind = param_kind<T>;
    if constexpr (kind == ParamKind::scalar) {
        return true;
    } else if constexpr (kind != ParamKind::structure) {
        using Item = typename T::value_type;
        if constexpr (kind == ParamKind::array) {
            static_assert(std::tuple_size_v<T> > 0, "tapeout: a parameter array must have at least one element");
        } else if constexpr (kind == ParamKind::optional) {
            static_assert(sizeof...(Parents) > 0,
                          "tapeout: a Param cannot be std::optional; put the optional value in a struct field");
            static_assert(param_kind<Item> != ParamKind::optional,
                          "tapeout: nested optional parameters cannot distinguish two nulls");
        }
        return check_param_type<Item, Parents..., T>();
    } else if constexpr ((std::is_same_v<T, Parents> || ...)) {
        static_assert(!(std::is_same_v<T, Parents> || ...), "tapeout: recursive parameter structs are not supported");
        return false;
    } else {
        // Tuple-like bindings do not name members. Designated initializers can only name direct members.
        constexpr bool supported = std::is_class_v<T> && std::is_aggregate_v<T> && requires { T{}; } &&
                                   !requires { std::tuple_size<T>::value; };
        static_assert(supported, "tapeout: unsupported runtime parameter type");
        constexpr bool has_base = requires { T{rfl::internal::cpp20::any_base<T>(0)}; };
        static_assert(!has_base, "tapeout: parameter structs cannot have bases");
        if constexpr (!supported || has_base) return false;
        else if constexpr (!check_cpp_type<T>()) return false;
        else return visit_param_fields<T>([]<auto... Names, class... Types>(
            rfl::Literal<Names...>*, rfl::Tuple<Types*...>*) {
            static_assert(!is_python_keyword(unqualified(CppType<T>::name)),
                          "tapeout: a param struct's short name is not a Python keyword");
            static_assert(sizeof...(Types) > 0, "tapeout: a param struct has at least one field");
            static_assert((is_identifier(Names.string_view()) && ...),
                          "tapeout: every field of a param struct is named by an ASCII identifier");
            static_assert((!is_python_keyword(Names.string_view()) && ...),
                          "tapeout: node short names, port names and param field names are not Python keywords");
            constexpr bool valid = (check_param_type<Types, Parents..., T>() && ...);
            static_assert(valid, "tapeout: every field of a parameter struct must be a parameter type");
            return valid;
        });
    }
}

template <class T>
inline constexpr auto nttp_fields = []<auto... Names, class... Types>(rfl::Literal<Names...>*, rfl::Tuple<Types*...>*) {
    static_assert((!nttp_scalar<Types>().name.empty() && ...),
                  "tapeout: every field of an NTTP struct must be a supported NTTP scalar");
    static_assert((is_identifier(Names.string_view()) && ...),
                  "tapeout: every field of a param struct is named by an ASCII identifier");
    static_assert((!is_python_keyword(Names.string_view()) && ...),
                  "tapeout: node short names, port names and param field names are not Python keywords");
    return std::array<ParamField, sizeof...(Types)>{
        ParamField{Names.string_view(), nttp_scalar<Types>().name, nttp_scalar<Types>().cpp_type}...};
}(static_cast<rfl::field_names_t<T>*>(nullptr), static_cast<rfl::internal::ptr_tuple_t<T>*>(nullptr));

template <class T>
consteval bool check_nttp_type() {
    constexpr bool scalar = !nttp_scalar<T>().name.empty();
    constexpr bool supported = scalar || (std::is_class_v<T> && std::is_aggregate_v<T> && requires { T{}; } &&
                                          !requires { std::tuple_size<T>::value; });
    static_assert(supported, "tapeout: an NTTP must be a supported NTTP scalar or a struct of supported NTTP scalars");
    constexpr bool has_base = requires { T{rfl::internal::cpp20::any_base<T>(0)}; };
    static_assert(!has_base, "tapeout: NTTP structs cannot have bases");
    if constexpr (!supported || scalar || has_base) {
        return scalar;
    } else if constexpr (!check_cpp_type<T>()) {
        return false;
    } else {
        constexpr bool short_name_ok = !is_python_keyword(unqualified(CppType<T>::name));
        static_assert(short_name_ok, "tapeout: an NTTP struct's short name is not a Python keyword");
        static_assert(!nttp_fields<T>.empty(), "tapeout: an NTTP struct has at least one field");
        return short_name_ok && !nttp_fields<T>.empty();
    }
}

template <class Param>
consteval bool check_nttp_param() {
    using T = typename Param::type;
    if constexpr (std::is_floating_point_v<T>) {
        static_assert(std::ranges::all_of(Param::probes, [](T value) {
                          return value >= std::numeric_limits<T>::lowest() && value <= std::numeric_limits<T>::max();
                      }),
                      "tapeout: NTTP floating-point probes must be finite");
    }
    return check_nttp_type<T>();
}

template <class... Params>
consteval bool check_nttp_types(std::tuple<Params...>*) {
    return all_of(check_nttp_param<Params>()...);
}

// a structured value requires a class aggregate with at least one field, each of a value type.
template <class T>
consteval bool has_value_fields() {
    if constexpr (std::is_class_v<T> && std::is_aggregate_v<T>) {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (ValueType<field_type<I, T>> && ...);
        }(std::make_index_sequence<field_count<T>>{});
    } else {
        return false;
    }
}

template <class T>
consteval bool check_value_type() {
    if constexpr (!check_cpp_type<T>()) {
        return false;
    } else {
        constexpr std::string_view name = Value<T>::name;
        constexpr bool name_ok = is_identifier(name) && !is_python_keyword(name);
        static_assert(name_ok, "tapeout: a value type name is an ASCII identifier and not a Python keyword");
        constexpr bool nttp_ok =
            !CppType<T>::is_template || check_nttp_types(static_cast<nttp_params_of<T>*>(nullptr));
        if constexpr (!name_ok || !nttp_ok) {
            return false;
        } else if constexpr (Value<T>::has_fields) {
            constexpr bool shaped = has_value_fields<T>();
            static_assert(shaped,
                          "tapeout: a structured value requires a class aggregate with at least one field, each of a value type");
            if constexpr (!shaped) {
                return false;
            } else {
                constexpr bool no_empty_fields = []<std::size_t... I>(std::index_sequence<I...>) {
                    return (!std::is_empty_v<field_type<I, T>> && ...);
                }(std::make_index_sequence<field_count<T>>{});
                static_assert(no_empty_fields,
                              "tapeout: an empty value type carries no data and is not a field of a struct value type");
                constexpr bool no_template_fields = []<std::size_t... I>(std::index_sequence<I...>) {
                    return (!CppType<field_type<I, T>>::is_template && ...);
                }(std::make_index_sequence<field_count<T>>{});
                static_assert(no_template_fields,
                              "tapeout: struct value type fields cannot be parameterized TAPEOUT_TEMPLATE value types");
                constexpr bool named = fields_are_named<T>();
                static_assert(named, "tapeout: every field of a struct value type is named by an ASCII identifier");
                if constexpr (!no_empty_fields || !no_template_fields || !named) {
                    return false;
                } else {
                    constexpr bool fields_ok = no_python_keyword_fields<T>();
                    static_assert(fields_ok, "tapeout: field names of a struct value type are not Python keywords");
                    return fields_ok && []<std::size_t... I>(std::index_sequence<I...>) {
                        return all_of(check_value_type<field_type<I, T>>()...);
                    }(std::make_index_sequence<field_count<T>>{});
                }
            }
        } else {
            return true;
        }
    }
}

template <class F>
consteval bool check_port_type() {
    using T = typename port_traits<F>::value;
    if constexpr (port_traits<F>::kind == PortKind::param) {
        return check_param_type<T>();
    } else {
        return check_value_type<typename port_traits<F>::element>();
    }
}

template <class N, MethodKind Kind, class Sig, class... Args>
consteval bool check_ports(PortList<Args...>) {
    constexpr bool ports = (Port<Args> && ...);
    static_assert(ports, "tapeout: every method argument must be an In, ListIn, Out, EphemeralOut, ConstOut, EventIn, "
                         "EventOut or Param passed by value");
    if constexpr (!ports) {
        return false;
    } else {
        constexpr bool allowed = (!is_python_keyword(Args::port_name) && ...);
        static_assert(allowed, "tapeout: node short names, port names and param field names are not Python keywords");
        constexpr bool unique = [] {
            std::array<std::string_view, sizeof...(Args)> names{Args::port_name...};
            std::sort(names.begin(), names.end());
            return std::adjacent_find(names.begin(), names.end()) == names.end();
        }();
        static_assert(unique, "tapeout: port names are unique within a method");

        constexpr auto params = (0 + ... + (port_traits<Args>::kind == PortKind::param));
        constexpr auto events = (0 + ... + is_event_input(port_traits<Args>::kind));
        constexpr bool has_const_out = (port_traits<Args>::immutable || ...);
        constexpr bool has_mutable_out =
            ((port_traits<Args>::access == PortAccess::write && !port_traits<Args>::immutable) || ...);
        constexpr bool has_read = ((port_traits<Args>::access == PortAccess::read) || ...);
        constexpr bool init = Kind == MethodKind::init;
        constexpr bool event = Kind == MethodKind::event;
        constexpr bool result_ok = init ? Sig::is_static && std::is_same_v<typename Sig::result, N>
                                        : std::is_void_v<typename Sig::result>;
        constexpr bool params_ok = init ? params <= 1 : params == 0;
        constexpr bool events_ok = event ? events == 1 : events == 0;
        constexpr bool const_out_in_init_ok = init || !has_const_out;
        constexpr bool const_out_stateless_ok = !init || !has_const_out || std::is_empty_v<N>;
        constexpr bool const_out_reads_ok = !init || !has_const_out || !has_read;
        constexpr bool const_out_writes_ok = !init || !has_const_out || !has_mutable_out;
        if constexpr (init) {
            static_assert(result_ok, "tapeout: init is a static member function returning the node type");
            static_assert(params_ok, "tapeout: init takes at most one Param");
            static_assert(const_out_stateless_ok, "tapeout: ConstOut requires a stateless node");
            static_assert(const_out_reads_ok, "tapeout: init with ConstOut takes no read ports");
            static_assert(const_out_writes_ok, "tapeout: init with ConstOut cannot mix mutable and immutable outputs");
        } else {
            static_assert(result_ok, "tapeout: compute and event return void");
            static_assert(params_ok, "tapeout: Param appears only in init");
            static_assert(const_out_in_init_ok, "tapeout: ConstOut appears only in init");
        }
        if constexpr (event) {
            static_assert(events_ok, "tapeout: an event method takes exactly one EventIn");
        } else {
            static_assert(events_ok, "tapeout: init and compute take no EventIn");
        }
        if constexpr (!allowed || !unique || !result_ok || !params_ok || !events_ok || !const_out_in_init_ok ||
                      !const_out_stateless_ok || !const_out_reads_ok || !const_out_writes_ok) {
            return false;
        } else {
            return all_of(check_port_type<Args>()...);
        }
    }
}

// Each check returns false where going on would cascade into unrelated errors after the static_assert has
// already named the broken rule.
template <class N, class Tag>
consteval bool check_method() {
    static_assert(is_method<Tag>, "tapeout: list a member with TAPEOUT_METHOD or TAPEOUT_OVERLOAD");
    if constexpr (!is_method<Tag>) {
        return false;
    } else {
        using sig = method_signature<std::remove_cv_t<decltype(Tag::pointer)>>;
        static_assert(sig::valid, "tapeout: a method cannot be &&-qualified or variadic");
        if constexpr (!sig::valid) {
            return false;
        } else {
            constexpr bool owned = std::is_same_v<N, typename Tag::owner> &&
                                   (sig::is_static || std::is_same_v<N, typename sig::owner>) && Tag::pointer != nullptr;
            static_assert(owned, "tapeout: every method in tapeout_methods is a member function of the node");
            constexpr bool named = is_identifier(Tag::name);
            static_assert(named, "tapeout: a method name is an ASCII identifier");
            constexpr bool receiver_ok = sig::is_static || !std::is_empty_v<N>;
            static_assert(receiver_ok, "tapeout: a node without state (an empty struct) has only static methods");
            if constexpr (Tag::kind == MethodKind::cleanup) {
                constexpr bool shape = !sig::is_static && sig::ports::size == 0 && std::is_void_v<typename sig::result>;
                static_assert(shape, "tapeout: cleanup is a void member function without ports");
                constexpr bool nothrow = std::is_nothrow_invocable_v<decltype(Tag::pointer), N&>;
                static_assert(!shape || nothrow, "tapeout: cleanup is noexcept");
                return owned && named && receiver_ok && shape && nothrow;
            } else {
                return owned && named && receiver_ok && check_ports<N, Tag::kind, sig>(typename sig::ports{});
            }
        }
    }
}

template <class Tag>
using ports_of = typename method_signature<std::remove_cv_t<decltype(Tag::pointer)>>::ports;

struct MethodFact {
    std::string_view name;
    const void* signature;
};

template <class Tag>
consteval MethodFact method_fact() {
    return {Tag::name, &type_tag<std::remove_cv_t<decltype(Tag::pointer)>>};
}

struct PortFact {
    std::string_view name;
    PortAccess access;
    PortKind kind;
    const void* type;
    std::size_t method;
    bool ephemeral;
    bool immutable;
};

template <class... Ms>
consteval auto all_port_facts() {
    std::array<PortFact, (ports_of<Ms>::size + ... + 0)> facts{};
    std::size_t next = 0;
    std::size_t method = 0;
    auto append = [&]<class... Args>(PortList<Args...>) {
        ((facts[next++] = {Args::port_name, port_traits<Args>::access, port_traits<Args>::kind,
                           &type_tag<Args>, method, port_traits<Args>::ephemeral, port_traits<Args>::immutable}), ...);
        ++method;
    };
    (append(ports_of<Ms>{}), ...);
    return facts;
}

struct ValueFact {
    std::string_view name;
    std::string_view cpp_type;
    const void* type;
    bool is_template;
};

// Visit nested fields once per distinct type. Parameters have their own names, separate from graph values.
template <class T>
constexpr bool unique_value_name(std::vector<ValueFact>& seen) {
    for (const auto& entry : seen) {
        if (entry.type == &type_tag<T>) {
            return true;
        }
        if (entry.is_template && CppType<T>::is_template && entry.cpp_type == CppType<T>::name &&
            entry.name == Value<T>::name) {
            return true;
        }
        if (entry.name == Value<T>::name) {
            return false;
        }
    }
    seen.push_back({Value<T>::name, CppType<T>::name, &type_tag<T>, CppType<T>::is_template});
    if constexpr (Value<T>::has_fields) {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return (unique_value_name<field_type<I, T>>(seen) && ...);
        }(std::make_index_sequence<field_count<T>>{});
    }
    return true;
}

template <class F>
constexpr bool unique_port_value_name(std::vector<ValueFact>& seen) {
    if constexpr (port_traits<F>::kind == PortKind::param) {
        return true;
    } else {
        return unique_value_name<typename port_traits<F>::element>(seen);
    }
}

template <class... Ms>
consteval bool unique_value_names() {
    std::vector<ValueFact> seen;
    auto visit = [&]<class... Args>(PortList<Args...>) {
        return (unique_port_value_name<Args>(seen) && ...);
    };
    return (visit(ports_of<Ms>{}) && ...);
}

template <class Facts, class Pred>
consteval bool any_pair(const Facts& facts, Pred pred) {
    for (std::size_t i = 0; i < facts.size(); ++i) {
        for (std::size_t j = i + 1; j < facts.size(); ++j) {
            if (pred(facts[i], facts[j])) {
                return true;
            }
        }
    }
    return false;
}

// Like any_pair, over port facts of different methods only. Facts of one method are contiguous.
template <class Facts, class Pred>
consteval bool any_cross_method_pair(const Facts& facts, Pred pred) {
    std::size_t method_end = 0;
    for (std::size_t i = 0; i < facts.size(); ++i) {
        if (i == method_end) {
            while (method_end < facts.size() && facts[method_end].method == facts[i].method) {
                ++method_end;
            }
        }
        for (std::size_t j = method_end; j < facts.size(); ++j) {
            if (pred(facts[i], facts[j])) {
                return true;
            }
        }
    }
    return false;
}

template <class... Params, std::size_t M>
consteval bool nttp_collides_with_ports(std::tuple<Params...>*, const std::array<PortFact, M>& ports) {
    constexpr std::array<std::string_view, sizeof...(Params)> names{Params::name...};
    for (const std::string_view name : names) {
        for (const auto& port : ports) {
            if (port.name == name) {
                return true;
            }
        }
    }
    return false;
}

template <std::size_t I, class T>
struct ConstOutSlot {
    T value;
    constexpr ConstOutSlot() : value(Value<T>::invalid()) {}
};

template <class Seq, class... Ts>
struct ConstOutStorage;

template <std::size_t... I, class... Ts>
struct ConstOutStorage<std::index_sequence<I...>, Ts...> : ConstOutSlot<I, Ts>... {};

template <class Tag, class... Ports>
consteval bool eval_const_out_init(PortList<Ports...>) {
    ConstOutStorage<std::index_sequence_for<Ports...>, typename port_traits<Ports>::value...> storage{};
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (void)Tag::pointer(
            Ports{static_cast<ConstOutSlot<I, typename port_traits<Ports>::value>&>(storage).value}...);
    }(std::index_sequence_for<Ports...>{});
    return true;
}

constexpr bool valid_shape_path(std::string_view path) {
    if (path.find('.') == std::string_view::npos) return false;
    for (;;) {
        const auto dot = path.find('.');
        const auto part = path.substr(0, dot);
        if (!is_identifier(part) || is_python_keyword(part) || part == "__debug__") return false;
        if (dot == std::string_view::npos) return true;
        path.remove_prefix(dot + 1);
    }
}

template <class T>
inline constexpr bool is_shape_list = false;
template <class... Ss>
inline constexpr bool is_shape_list<shapes<Ss...>> = true;

template <class T>
inline constexpr bool is_shape = false;
template <FixedString Output, FixedString Function>
inline constexpr bool is_shape<Shape<Output, Function>> = true;

template <class S, class... Ms>
consteval bool check_shape() {
    constexpr bool output = std::ranges::any_of(all_port_facts<Ms...>(), [](const PortFact& port) {
        return port.name == S::name && port.access == PortAccess::write &&
               (port.kind == PortKind::tensor || port.kind == PortKind::event_tensor);
    });
    static_assert(output, "tapeout: Shape must name a tensor output of the node");
    static_assert(valid_shape_path(S::function), "tapeout: Shape requires a dotted Python function path");
    return output && valid_shape_path(S::function);
}

template <class... Ms, class... Ss>
consteval bool check_shapes(shapes<Ss...>) {
    constexpr bool valid = (is_shape<Ss> && ...);
    static_assert(valid, "tapeout: each entry in tapeout_shapes must be a tapeout::Shape");
    if constexpr (!valid) {
        return false;
    } else {
        constexpr std::array<std::string_view, sizeof...(Ss)> names{Ss::name...};
        constexpr bool duplicate = any_pair(names, std::equal_to<>{});
        static_assert(!duplicate, "tapeout: each tensor output has at most one Shape");
        return !duplicate && all_of(check_shape<Ss, Ms...>()...);
    }
}

template <class N, class... Ms>
consteval bool check_across() {
    constexpr std::array<MethodFact, sizeof...(Ms)> listed{method_fact<Ms>()...};
    constexpr bool repeated = any_pair(listed, [](const MethodFact& a, const MethodFact& b) {
        return a.name == b.name && a.signature == b.signature;
    });
    static_assert(!repeated, "tapeout: a method is listed once in tapeout_methods");
    if constexpr (repeated) {
        return false;
    } else {
        constexpr bool same_name = any_pair(listed, [](const MethodFact& a, const MethodFact& b) {
            return a.name == b.name;
        });
        static_assert(!same_name, "tapeout: listed methods have distinct names");
        if constexpr (same_name) {
            return false;
        } else {
            constexpr bool value_name_shared = !unique_value_names<Ms...>();
            static_assert(!value_name_shared,
                          "tapeout: two distinct C++ value types in one node have the same value name");
            if constexpr (value_name_shared) {
                return false;
            } else {
                constexpr auto ports = all_port_facts<Ms...>();
                if constexpr (requires { typename N::tapeout_shapes; }) {
                    using Shapes = typename N::tapeout_shapes;
                    static_assert(is_shape_list<Shapes>, "tapeout: declare tapeout_shapes as tapeout::shapes<...>");
                    if constexpr (!is_shape_list<Shapes>) {
                        return false;
                    } else if (!check_shapes<Ms...>(Shapes{})) {
                        return false;
                    }
                }
                constexpr bool nttp_port_collision =
                    nttp_collides_with_ports(static_cast<nttp_params_of<N>*>(nullptr), ports);
                static_assert(!nttp_port_collision,
                              "tapeout: NTTP parameter names must not collide with port names");
                constexpr bool any_const_out = [&] {
                    for (const auto& port : ports) {
                        if (port.immutable) return true;
                    }
                    return false;
                }();
                constexpr bool const_out_only_init = !any_const_out || sizeof...(Ms) == 1;
                static_assert(const_out_only_init,
                              "tapeout: a node with ConstOut lists only init in tapeout_methods");
                constexpr bool same_event = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return is_event_input(a.kind) && is_event_input(b.kind) && a.name == b.name;
                });
                static_assert(!same_event, "tapeout: two event methods must have different EventIn names");
                constexpr bool param_reused = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return a.name == b.name && (a.kind == PortKind::param) != (b.kind == PortKind::param);
                });
                static_assert(!param_reused, "tapeout: the Param port's name is not used by a port of another method");
                constexpr bool inconsistent = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return a.name == b.name && a.kind != PortKind::param && b.kind != PortKind::param &&
                           a.type != b.type;
                });
                static_assert(same_event || param_reused || !inconsistent,
                              "tapeout: a port name has one access, kind, value type, list length and ephemeral setting "
                              "across the node's methods");
                constexpr bool ephemeral_shared = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return a.name == b.name && a.ephemeral && b.ephemeral;
                });
                static_assert(!ephemeral_shared,
                              "tapeout: an EphemeralOut port has one writer; use Out for a port with several writers");
                constexpr bool ok = !nttp_port_collision && const_out_only_init && !same_event && !param_reused &&
                                    !inconsistent && !ephemeral_shared;
                if constexpr (ok && any_const_out) {
                    using InitTag = std::tuple_element_t<0, std::tuple<Ms...>>;
                    return eval_const_out_init<InitTag>(ports_of<InitTag>{});
                } else {
                    return ok;
                }
            }
        }
    }
}

template <class Methods>
inline constexpr bool is_method_list = false;
template <class... Ms>
inline constexpr bool is_method_list<methods<Ms...>> = true;

template <class Tag>
consteval bool tag_is(MethodKind kind) {
    if constexpr (is_method<Tag>) {
        return Tag::kind == kind;
    } else {
        return false;
    }
}

template <class N, class... Ms>
consteval bool check_methods(methods<Ms...>) {
    constexpr std::size_t inits = (std::size_t{tag_is<Ms>(MethodKind::init)} + ... + 0);
    static_assert(inits <= 1, "tapeout: a node has at most one init");
    constexpr std::size_t computes = (std::size_t{tag_is<Ms>(MethodKind::compute)} + ... + 0);
    static_assert(computes <= 1, "tapeout: a node has at most one compute");
    constexpr std::size_t cleanups = (std::size_t{tag_is<Ms>(MethodKind::cleanup)} + ... + 0);
    static_assert(cleanups <= 1, "tapeout: a node has at most one cleanup");
    static_assert(cleanups < sizeof...(Ms),
                  "tapeout: a node lists at least one method in tapeout_methods other than cleanup");
    constexpr bool can_initialize = inits != 0 || requires { N{}; };
    static_assert(can_initialize, "tapeout: a node without init is value-initializable with N{}");
    constexpr bool each = all_of(check_method<N, Ms>()...);
    if constexpr (cleanups == sizeof...(Ms) || inits > 1 || computes > 1 || cleanups > 1 || !can_initialize || !each) {
        return false;
    } else {
        return check_across<N, Ms...>();
    }
}

}  // namespace detail

template <class N>
consteval bool check_node() {
    constexpr bool has_alias = requires { typename N::tapeout_methods; };
    static_assert(has_alias, "tapeout: a node declares using tapeout_methods = tapeout::methods<...>");
    if constexpr (!has_alias) {
        return false;
    } else {
        constexpr bool listed = detail::is_method_list<typename N::tapeout_methods>;
        static_assert(listed, "tapeout: a node declares using tapeout_methods = tapeout::methods<...>");
        if constexpr (!listed || !detail::check_cpp_type<N>()) {
            return false;
        } else {
            constexpr bool short_name_ok = !detail::is_python_keyword(detail::unqualified(CppType<N>::name));
            static_assert(short_name_ok,
                          "tapeout: node short names, port names and param field names are not Python keywords");
            static_assert(std::is_nothrow_destructible_v<N>, "tapeout: a node type is destructible without throwing");
            constexpr bool nttp_ok = detail::check_nttp_types(static_cast<detail::nttp_params_of<N>*>(nullptr));
            if constexpr (!short_name_ok || !std::is_nothrow_destructible_v<N> || !nttp_ok) {
                return false;
            } else {
                return detail::check_methods<N>(typename N::tapeout_methods{});
            }
        }
    }
}

}  // namespace tapeout
