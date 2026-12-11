#pragma once

#include <tapeout/name.hpp>
#include <tapeout/node.hpp>
#include <tapeout/port.hpp>
#include <tapeout/reflect.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tapeout {

enum class MethodKind { init, compute, event };
enum class PortAccess { read, write };
enum class PortKind { scalar, event_payload, event, param };

namespace detail {

template <class Tag>
struct method_tag {
    static constexpr bool valid = false;
};
template <auto M>
struct method_tag<init<M>> {
    static constexpr bool valid = true;
    static constexpr MethodKind kind = MethodKind::init;
    static constexpr auto pointer = M;
};
template <auto M>
struct method_tag<compute<M>> {
    static constexpr bool valid = true;
    static constexpr MethodKind kind = MethodKind::compute;
    static constexpr auto pointer = M;
};
template <auto M>
struct method_tag<event<M>> {
    static constexpr bool valid = true;
    static constexpr MethodKind kind = MethodKind::event;
    static constexpr auto pointer = M;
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
    using result = R;
    using ports = PortList<Args...>;
};
template <class R, class... Args>
struct method_signature<R (*)(Args...) noexcept> : method_signature<R (*)(Args...)> {};
template <class R, class C, class... Args>
struct method_signature<R (C::*)(Args...)> : method_signature<R (*)(Args...)> {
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

template <class T, PortAccess Access, PortKind Kind>
struct PortInfo {
    using value = T;
    static constexpr PortAccess access = Access;
    static constexpr PortKind kind = Kind;
};

template <class F>
struct port_traits;
template <class T, FixedString Name>
struct port_traits<In<T, Name>> : PortInfo<T, PortAccess::read, PortKind::scalar> {};
template <class T, FixedString Name>
struct port_traits<Out<T, Name>> : PortInfo<T, PortAccess::write, PortKind::scalar> {};
template <class T, FixedString Name>
struct port_traits<EventIn<T, Name>> : PortInfo<T, PortAccess::read, PortKind::event_payload> {};
template <class T, FixedString Name>
struct port_traits<EventOut<T, Name>> : PortInfo<T, PortAccess::write, PortKind::event> {};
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
    for (const std::string_view name : field_names<S>()) {
        if (!is_identifier(name)) {
            return false;
        }
    }
    return true;
}

template <class S>
consteval bool no_python_keyword_fields() {
    for (const std::string_view name : field_names<S>()) {
        if (is_python_keyword(name)) {
            return false;
        }
    }
    return true;
}

// Fundamental and standard-library types can use aliases such as std::uint64_t and std::string.
template <class T>
consteval bool compared_with_compiler_name() {
    return (std::is_class_v<T> || std::is_enum_v<T> || std::is_union_v<T>) && !type_name<T>().starts_with("std::");
}

template <class T>
consteval bool check_cpp_name() {
    constexpr std::string_view name = cpp_name<T>;
    constexpr bool spelled = is_qualified_name(name);
    static_assert(spelled,
                  "tapeout: cpp_name must consist of ASCII identifiers joined by :: (no template arguments or spaces)");
    if constexpr (!spelled) {
        return false;
    } else if constexpr (compared_with_compiler_name<T>()) {
        constexpr bool matches = name == type_name<T>();
        static_assert(matches, "tapeout: cpp_name must match the type's qualified C++ name");
        return matches;
    } else {
        return true;
    }
}

// These are the parameter types the Python generator can validate, independent of graph values.
template <class T>
consteval std::string_view param_scalar_name() {
    constexpr std::pair<const void*, std::string_view> scalars[] = {
        {&type_tag<double>, "f64"},       {&type_tag<float>, "f32"},
        {&type_tag<std::int64_t>, "i64"}, {&type_tag<std::uint64_t>, "u64"},
        {&type_tag<bool>, "bool"},        {&type_tag<std::string>, "string"},
    };
    for (const auto& [type, name] : scalars) {
        if (type == &type_tag<T>) {
            return name;
        }
    }
    return {};
}

template <class T>
consteval bool check_param_type() {
    constexpr bool scalar = !param_scalar_name<T>().empty();
    constexpr bool supported = scalar || (std::is_class_v<T> && std::is_aggregate_v<T>);
    static_assert(supported, "tapeout: a parameter must be a supported scalar or a struct of supported scalars");
    if constexpr (!supported) {
        return false;
    } else if constexpr (!check_cpp_name<T>()) {
        return false;
    } else if constexpr (scalar) {
        return true;
    } else {
        constexpr bool short_name_ok = !is_python_keyword(unqualified(cpp_name<T>));
        static_assert(short_name_ok, "tapeout: a param struct's short name is not a Python keyword");
        constexpr std::size_t fields = field_count<T>;
        static_assert(fields > 0, "tapeout: a param struct has at least one field");
        if constexpr (!short_name_ok || fields == 0) {
            return false;
        } else {
            constexpr bool scalars = [&]<std::size_t... I>(std::index_sequence<I...>) {
                return (!param_scalar_name<field_type<I, T>>().empty() && ...);
            }(std::make_index_sequence<fields>{});
            static_assert(scalars, "tapeout: every field of a parameter struct must be a supported scalar");
            constexpr bool named = fields_are_named<T>();
            static_assert(named, "tapeout: every field of a param struct is named by an ASCII identifier");
            if constexpr (!scalars || !named) {
                return false;
            } else {
                constexpr bool not_keywords = no_python_keyword_fields<T>();
                static_assert(not_keywords,
                              "tapeout: node short names, port names and param field names are not Python keywords");
                return not_keywords && [&]<std::size_t... I>(std::index_sequence<I...>) {
                    return all_of(check_cpp_name<field_type<I, T>>()...);
                }(std::make_index_sequence<fields>{});
            }
        }
    }
}

// Fields<T> requires a class aggregate with at least one field, each of a value type.
template <class T>
consteval bool has_value_fields() {
    if constexpr (std::is_class_v<T> && std::is_aggregate_v<T>) {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return sizeof...(I) > 0 && (ValueType<field_type<I, T>> && ...);
        }(std::make_index_sequence<field_count<T>>{});
    } else {
        return false;
    }
}

template <class T>
consteval bool check_value_type() {
    constexpr std::string_view name = Value<T>::name;
    constexpr bool name_ok = is_identifier(name) && !is_python_keyword(name);
    static_assert(name_ok, "tapeout: a value type name is an ASCII identifier and not a Python keyword");
    if constexpr (!name_ok || !check_cpp_name<T>()) {
        return false;
    } else if constexpr (Value<T>::has_fields) {
        constexpr bool shaped = has_value_fields<T>();
        static_assert(shaped,
                      "tapeout: Fields<T> requires a class aggregate with at least one field, each of a value type");
        if constexpr (!shaped) {
            return false;
        } else {
            constexpr bool no_empty_fields = []<std::size_t... I>(std::index_sequence<I...>) {
                return (!std::is_empty_v<field_type<I, T>> && ...);
            }(std::make_index_sequence<field_count<T>>{});
            static_assert(no_empty_fields,
                          "tapeout: an empty value type carries no data and is not a field of a struct value type");
            constexpr bool named = fields_are_named<T>();
            static_assert(named, "tapeout: every field of a struct value type is named by an ASCII identifier");
            if constexpr (!no_empty_fields || !named) {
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

template <class F>
consteval bool check_port_type() {
    using T = typename port_traits<F>::value;
    if constexpr (port_traits<F>::kind == PortKind::param) {
        return check_param_type<T>();
    } else {
        return check_value_type<T>();
    }
}

template <class N, MethodKind Kind, class Sig, class... Args>
consteval bool check_ports(PortList<Args...>) {
    constexpr bool ports = (Port<Args> && ...);
    static_assert(ports, "tapeout: every method argument must be an In, Out, EventIn, EventOut or Param passed by value");
    if constexpr (!ports) {
        return false;
    } else {
        constexpr bool named = (is_identifier(Args::port_name) && ...);
        static_assert(named, "tapeout: every port name is an ASCII identifier");
        constexpr bool allowed = (!is_python_keyword(Args::port_name) && ...);
        static_assert(allowed, "tapeout: node short names, port names and param field names are not Python keywords");
        constexpr bool unique = [] {
            std::array<std::string_view, sizeof...(Args)> names{Args::port_name...};
            std::sort(names.begin(), names.end());
            return std::adjacent_find(names.begin(), names.end()) == names.end();
        }();
        static_assert(unique, "tapeout: port names are unique within a method");

        constexpr auto params = (0 + ... + (port_traits<Args>::kind == PortKind::param));
        constexpr auto events = (0 + ... + (port_traits<Args>::kind == PortKind::event_payload));
        constexpr bool init = Kind == MethodKind::init;
        constexpr bool event = Kind == MethodKind::event;
        constexpr bool result_ok = init ? Sig::is_static && std::is_same_v<typename Sig::result, N>
                                        : std::is_void_v<typename Sig::result>;
        constexpr bool params_ok = init ? params <= 1 : params == 0;
        constexpr bool events_ok = event ? events == 1 : events == 0;
        if constexpr (init) {
            static_assert(result_ok, "tapeout: init is a static member function returning the node type");
            static_assert(params_ok, "tapeout: init takes at most one Param");
        } else {
            static_assert(result_ok, "tapeout: compute and event return void");
            static_assert(params_ok, "tapeout: Param appears only in init");
        }
        if constexpr (event) {
            static_assert(events_ok, "tapeout: an event method takes exactly one EventIn");
        } else {
            static_assert(events_ok, "tapeout: init and compute take no EventIn");
        }
        if constexpr (!named || !allowed || !unique || !result_ok || !params_ok || !events_ok) {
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
    using tag = method_tag<Tag>;
    static_assert(tag::valid, "tapeout: every entry of tapeout_methods is tapeout::init, tapeout::compute or tapeout::event");
    if constexpr (!tag::valid) {
        return false;
    } else {
        constexpr bool owned = qualifier(qualified_member_name<tag::pointer>()) == type_name<N>();
        static_assert(owned, "tapeout: every method in tapeout_methods is a member function of the node");
        constexpr bool named = is_identifier(member_name<tag::pointer>());
        static_assert(named, "tapeout: a method name is an ASCII identifier");
        using sig = method_signature<std::remove_cv_t<decltype(tag::pointer)>>;
        static_assert(sig::valid, "tapeout: a method cannot be &&-qualified or variadic");
        if constexpr (!owned || !named || !sig::valid) {
            return false;
        } else {
            constexpr bool receiver_ok = sig::is_static || !std::is_empty_v<N>;
            static_assert(receiver_ok, "tapeout: a node without state (an empty struct) has only static methods");
            return receiver_ok && check_ports<N, tag::kind, sig>(typename sig::ports{});
        }
    }
}

template <class Tag>
using ports_of = typename method_signature<std::remove_cv_t<decltype(method_tag<Tag>::pointer)>>::ports;

struct MethodFact {
    std::string_view name;
    const void* signature;
};

template <class Tag>
consteval MethodFact method_fact() {
    constexpr auto pointer = method_tag<Tag>::pointer;
    return {member_name<pointer>(), &type_tag<std::remove_cv_t<decltype(pointer)>>};
}

struct PortFact {
    std::string_view name;
    PortAccess access;
    PortKind kind;
    const void* type;
    std::size_t method;
};

template <class... Ms>
consteval auto all_port_facts() {
    std::array<PortFact, (ports_of<Ms>::size + ... + 0)> facts{};
    std::size_t next = 0;
    std::size_t method = 0;
    auto append = [&]<class... Args>(PortList<Args...>) {
        ((facts[next++] = {Args::port_name, port_traits<Args>::access, port_traits<Args>::kind,
                           &type_tag<typename port_traits<Args>::value>, method}), ...);
        ++method;
    };
    (append(ports_of<Ms>{}), ...);
    return facts;
}

struct ValueFact {
    std::string_view name;
    const void* type;
};

// Visit nested fields once per distinct type. Parameters have their own names, separate from graph values.
template <class T>
constexpr bool unique_value_name(std::vector<ValueFact>& seen) {
    for (const auto& entry : seen) {
        if (entry.type == &type_tag<T>) {
            return true;
        }
        if (entry.name == Value<T>::name) {
            return false;
        }
    }
    seen.push_back({Value<T>::name, &type_tag<T>});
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
        return unique_value_name<typename port_traits<F>::value>(seen);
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

template <class... Ms>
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
                constexpr bool same_event = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return a.kind == PortKind::event_payload && b.kind == PortKind::event_payload && a.name == b.name;
                });
                static_assert(!same_event, "tapeout: two event methods must have different EventIn names");
                constexpr bool param_reused = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return a.name == b.name && (a.kind == PortKind::param) != (b.kind == PortKind::param);
                });
                static_assert(!param_reused, "tapeout: the Param port's name is not used by a port of another method");
                constexpr bool inconsistent = any_cross_method_pair(ports, [](const PortFact& a, const PortFact& b) {
                    return a.name == b.name && a.kind != PortKind::param && b.kind != PortKind::param &&
                           (a.access != b.access || a.kind != b.kind || a.type != b.type);
                });
                static_assert(same_event || param_reused || !inconsistent,
                              "tapeout: a port name has one access, kind and value type across the node's methods");
                return !same_event && !param_reused && !inconsistent;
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
    if constexpr (method_tag<Tag>::valid) {
        return method_tag<Tag>::kind == kind;
    } else {
        return false;
    }
}

template <class N, class... Ms>
consteval bool check_methods(methods<Ms...>) {
    static_assert(sizeof...(Ms) > 0, "tapeout: a node lists at least one method in tapeout_methods");
    constexpr std::size_t inits = (std::size_t{tag_is<Ms>(MethodKind::init)} + ... + 0);
    static_assert(inits <= 1, "tapeout: a node has at most one init");
    constexpr std::size_t computes = (std::size_t{tag_is<Ms>(MethodKind::compute)} + ... + 0);
    static_assert(computes <= 1, "tapeout: a node has at most one compute");
    constexpr bool can_initialize = inits != 0 || requires { N{}; };
    static_assert(can_initialize, "tapeout: a node without init is value-initializable with N{}");
    constexpr bool each = all_of(check_method<N, Ms>()...);
    if constexpr (sizeof...(Ms) == 0 || inits > 1 || computes > 1 || !can_initialize || !each) {
        return false;
    } else {
        return check_across<Ms...>();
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
        if constexpr (!listed || !detail::check_cpp_name<N>()) {
            return false;
        } else {
            constexpr bool short_name_ok = !detail::is_python_keyword(detail::unqualified(cpp_name<N>));
            static_assert(short_name_ok,
                          "tapeout: node short names, port names and param field names are not Python keywords");
            static_assert(std::is_destructible_v<N>, "tapeout: a node type is destructible");
            if constexpr (!short_name_ok || !std::is_destructible_v<N>) {
                return false;
            } else {
                return detail::check_methods<N>(typename N::tapeout_methods{});
            }
        }
    }
}

}  // namespace tapeout
