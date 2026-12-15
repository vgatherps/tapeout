#pragma once

#include <tapeout/name.hpp>
#include <tapeout/node_rules.hpp>
#include <tapeout/port.hpp>
#include <tapeout/type.hpp>
#include <tapeout/value.hpp>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tapeout {

struct PortDesc {
    std::string name;
    PortAccess access;
    PortKind kind;
    std::string type;
    bool ephemeral = false;
};

struct MethodDesc {
    MethodKind kind;
    std::string name;
    bool is_static;
    std::string event_port;
    std::vector<PortDesc> ports;
};

struct ParamFieldDesc {
    std::string name;
    std::string type;
};

struct ParamsDesc {
    std::string cpp_type;
    std::string cpp_header;
    std::string type;
    std::vector<ParamFieldDesc> fields;
};

struct TypeFieldDesc {
    std::string name;
    std::string type;

    friend bool operator==(const TypeFieldDesc&, const TypeFieldDesc&) = default;
};

struct TypeDesc {
    std::string name;
    std::string cpp_type;
    std::string cpp_header;
    bool copy_assignable;
    std::string kind;
    std::vector<TypeFieldDesc> fields;

    friend bool operator==(const TypeDesc&, const TypeDesc&) = default;
};

struct NodeDesc {
    std::string name;
    std::string cpp_type;
    std::string cpp_header;
    bool has_state;
    std::optional<ParamsDesc> params;
    std::vector<MethodDesc> methods;
    std::vector<TypeDesc> value_types;
};

namespace detail {

template <class T>
void add_value_type(NodeDesc& node, std::vector<const void*>& seen) {
    if (std::find(seen.begin(), seen.end(), &type_tag<T>) != seen.end()) {
        return;
    }
    seen.push_back(&type_tag<T>);
    TypeDesc type{std::string(Value<T>::name), std::string(CppType<T>::name), std::string(CppType<T>::header),
                  std::is_copy_assignable_v<T>, Value<T>::has_fields ? "struct" : "opaque", {}};
    if constexpr (Value<T>::has_fields) {
        type.fields.reserve(field_count<T>);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (type.fields.push_back({std::string(CppType<T>::field_names[I]),
                                    std::string(Value<field_type<I, T>>::name)}), ...);
        }(std::make_index_sequence<field_count<T>>{});
    }
    node.value_types.push_back(std::move(type));
    if constexpr (Value<T>::has_fields) {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (add_value_type<field_type<I, T>>(node, seen), ...);
        }(std::make_index_sequence<field_count<T>>{});
    }
}

template <class T>
ParamsDesc params_desc() {
    constexpr auto scalar = param_scalar<T>();
    if constexpr (!scalar.name.empty()) {
        return {std::string(scalar.cpp_type), {}, std::string(scalar.name), {}};
    } else {
        ParamsDesc desc{std::string(CppType<T>::name), std::string(CppType<T>::header), "struct", {}};
        desc.fields.reserve(param_fields<T>.size());
        for (const auto& field : param_fields<T>) {
            desc.fields.push_back({std::string(field.name), std::string(field.type)});
        }
        return desc;
    }
}

template <class F>
void add_port(NodeDesc& node, MethodDesc& method, std::vector<const void*>& seen) {
    using info = port_traits<F>;
    constexpr auto name = F::port_name;
    if constexpr (info::kind == PortKind::param) {
        node.params = params_desc<typename info::value>();
        method.ports.push_back({std::string(name), info::access, info::kind, node.params->type});
    } else {
        using T = typename info::value;
        method.ports.push_back(
            {std::string(name), info::access, info::kind, std::string(Value<T>::name), info::ephemeral});
        if constexpr (info::kind == PortKind::event_payload) {
            method.event_port = name;
        }
        add_value_type<T>(node, seen);
    }
}

template <class Tag>
void add_method(NodeDesc& node, std::vector<const void*>& seen) {
    using sig = method_signature<std::remove_cv_t<decltype(Tag::pointer)>>;
    MethodDesc method{Tag::kind, std::string(Tag::name), sig::is_static, {}, {}};
    [&]<class... Args>(PortList<Args...>) {
        method.ports.reserve(sizeof...(Args));
        (add_port<Args>(node, method, seen), ...);
    }(typename sig::ports{});
    node.methods.push_back(std::move(method));
}

}  // namespace detail

template <class N>
NodeDesc describe() {
    if constexpr (check_node<N>()) {
        constexpr std::string_view cpp_type = CppType<N>::name;
        NodeDesc node{std::string(detail::unqualified(cpp_type)), std::string(cpp_type),
                      std::string(CppType<N>::header), !std::is_empty_v<N>, {}, {}, {}};
        std::vector<const void*> seen;
        [&]<class... Tags>(methods<Tags...>) {
            (detail::add_method<Tags>(node, seen), ...);
        }(typename N::tapeout_methods{});
        return node;
    } else {
        return {};
    }
}

}  // namespace tapeout
