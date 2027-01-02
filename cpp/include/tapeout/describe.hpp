#pragma once

#include <tapeout/name.hpp>
#include <tapeout/node_rules.hpp>
#include <tapeout/port.hpp>
#include <tapeout/type.hpp>
#include <tapeout/value.hpp>

#include <rfl/to_view.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace tapeout {

struct NttpScalarVal {
    std::string type;
    double f64_val = 0.0;
    float f32_val = 0.0f;
    std::int64_t i64_val = 0;
    std::uint64_t u64_val = 0;
    bool bool_val = false;

    friend bool operator==(const NttpScalarVal& a, const NttpScalarVal& b) {
        if (a.type != b.type) {
            return false;
        }
        if (a.type == "f64") {
            return std::bit_cast<std::uint64_t>(a.f64_val) == std::bit_cast<std::uint64_t>(b.f64_val);
        }
        if (a.type == "f32") {
            return std::bit_cast<std::uint32_t>(a.f32_val) == std::bit_cast<std::uint32_t>(b.f32_val);
        }
        if (a.type == "i64") {
            return a.i64_val == b.i64_val;
        }
        if (a.type == "u64") {
            return a.u64_val == b.u64_val;
        }
        if (a.type == "bool") {
            return a.bool_val == b.bool_val;
        }
        return true;
    }
};

struct NttpValueDesc {
    std::string type;
    NttpScalarVal scalar{};
    std::vector<std::pair<std::string, NttpScalarVal>> fields{};

    friend bool operator==(const NttpValueDesc&, const NttpValueDesc&) = default;
};

struct PortTypeArgParam {
    std::string name;

    friend bool operator==(const PortTypeArgParam&, const PortTypeArgParam&) = default;
};

using PortTypeArgDesc = std::variant<PortTypeArgParam, NttpValueDesc>;
using PortDimDesc = std::variant<PortTypeArgParam, std::size_t>;

struct PortDesc {
    std::string name;
    PortAccess access;
    PortKind kind;
    std::string type;
    bool ephemeral = false;
    bool immutable = false;
    std::vector<PortTypeArgDesc> type_args{};
    std::vector<PortDimDesc> dims{};
    std::string shape_fn{};
    std::optional<PortDimDesc> length{};
};

struct MethodDesc {
    MethodKind kind;
    std::string name;
    bool is_static;
    std::string event_port;
    std::vector<PortDesc> ports;
};

struct ParamsDesc {
    std::string cpp_type;
    std::string cpp_header;
    std::string type;
    std::vector<ParamsDesc> fields;  // Named struct fields or a container's one unnamed item.
    std::string name{};
    std::size_t length = 0;

    friend bool operator==(const ParamsDesc&, const ParamsDesc&) = default;
};

struct NttpParamDesc {
    std::string name;
    ParamsDesc schema;
    std::string source = "explicit";

    friend bool operator==(const NttpParamDesc&, const NttpParamDesc&) = default;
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
    std::vector<NttpParamDesc> nttp_params{};

    friend bool operator==(const TypeDesc&, const TypeDesc&) = default;
};

struct NodeDesc {
    std::string name;
    std::string cpp_type;
    std::string cpp_header;
    bool has_state;
    std::optional<ParamsDesc> params;
    std::vector<NttpParamDesc> nttp_params;
    std::vector<MethodDesc> methods;
    std::vector<TypeDesc> value_types;
    std::string error{};
};

namespace detail {

template <class T>
NttpScalarVal to_nttp_scalar_val(T v) {
    constexpr auto scalar = nttp_scalar<T>();
    NttpScalarVal out{std::string(scalar.name)};
    if constexpr (std::is_same_v<T, double>) {
        out.f64_val = v;
    } else if constexpr (std::is_same_v<T, float>) {
        out.f32_val = v;
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
        out.i64_val = v;
    } else if constexpr (std::is_same_v<T, std::uint64_t> || std::is_same_v<T, std::size_t>) {
        out.u64_val = static_cast<std::uint64_t>(v);
    } else if constexpr (std::is_same_v<T, bool>) {
        out.bool_val = v;
    }
    return out;
}

template <class T>
NttpValueDesc to_nttp_value_desc(const T& v) {
    constexpr auto scalar = nttp_scalar<T>();
    if constexpr (!scalar.name.empty()) {
        return NttpValueDesc{std::string(scalar.name), to_nttp_scalar_val(v), {}};
    } else {
        NttpValueDesc out{"struct", {}, {}};
        auto view = rfl::to_view(v);
        out.fields.reserve(nttp_fields<T>.size());
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (out.fields.emplace_back(std::string(nttp_fields<T>[I].name),
                                     to_nttp_scalar_val(*rfl::get<I>(view.values()))), ...);
        }(std::make_index_sequence<nttp_fields<T>.size()>{});
        return out;
    }
}

template <class T>
ParamsDesc params_desc(std::string_view name = {}) {
    constexpr auto kind = param_kind<T>;
    if constexpr (kind == ParamKind::scalar) {
        constexpr auto scalar = param_scalar<T>();
        return {std::string(scalar.cpp_type), {}, std::string(scalar.name), {}, std::string(name)};
    } else if constexpr (kind == ParamKind::structure) {
        ParamsDesc desc{std::string(CppType<T>::name), std::string(CppType<T>::header), "struct", {}, std::string(name)};
        visit_param_fields<T>([&]<auto... Names, class... Types>(rfl::Literal<Names...>*, rfl::Tuple<Types*...>*) {
            desc.fields.reserve(sizeof...(Types));
            (desc.fields.push_back(params_desc<Types>(Names.string_view())), ...);
        });
        return desc;
    } else {
        ParamsDesc desc{{}, {}, {}, {}, std::string(name)};
        if constexpr (kind == ParamKind::list) desc.type = "list";
        if constexpr (kind == ParamKind::matrix) desc.type = "matrix";
        if constexpr (kind == ParamKind::optional) desc.type = "optional";
        if constexpr (kind == ParamKind::array) {
            desc.type = "array";
            desc.length = std::tuple_size_v<T>;
        }
        desc.fields.push_back(params_desc<typename T::value_type>());
        return desc;
    }
}

template <class T>
ParamsDesc nttp_params_desc() {
    constexpr auto scalar = nttp_scalar<T>();
    if constexpr (!scalar.name.empty()) {
        return {std::string(scalar.cpp_type), {}, std::string(scalar.name), {}};
    } else {
        ParamsDesc desc{std::string(CppType<T>::name), std::string(CppType<T>::header), "struct", {}};
        desc.fields.reserve(nttp_fields<T>.size());
        for (const auto& field : nttp_fields<T>) {
            desc.fields.push_back(
                {std::string(field.cpp_type), {}, std::string(field.type), {}, std::string(field.name)});
        }
        return desc;
    }
}

template <class... Params>
std::vector<NttpParamDesc> build_nttp_params(std::tuple<Params...>*) {
    std::vector<NttpParamDesc> out;
    out.reserve(sizeof...(Params));
    (out.push_back({std::string(Params::name), nttp_params_desc<typename Params::type>()}), ...);
    return out;
}

template <class... Params>
void add_nttp_params(NodeDesc& node, std::tuple<Params...>* tag) {
    node.nttp_params = build_nttp_params(tag);
}

template <class T>
std::vector<PortTypeArgDesc> value_type_args() {
    std::vector<PortTypeArgDesc> args;
    if constexpr (CppType<T>::is_template) {
        constexpr auto vals = CppType<T>::nttp_values;
        constexpr std::size_t n = std::tuple_size_v<std::remove_cv_t<decltype(vals)>>;
        args.reserve(n);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (args.emplace_back(to_nttp_value_desc(std::get<I>(vals))), ...);
        }(std::make_index_sequence<n>{});
    }
    return args;
}

template <class T>
TypeDesc describe_value_type() {
    TypeDesc type{std::string(Value<T>::name), std::string(CppType<T>::name), std::string(CppType<T>::header),
                  std::is_copy_assignable_v<T>, Value<T>::has_fields ? "struct" : "opaque", {}, {}};
    if constexpr (CppType<T>::is_template) {
        type.nttp_params = build_nttp_params(static_cast<nttp_params_of<T>*>(nullptr));
    }
    if constexpr (Value<T>::has_fields) {
        type.fields.reserve(field_count<T>);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (type.fields.push_back({std::string(CppType<T>::field_names[I]),
                                    std::string(Value<field_type<I, T>>::name)}), ...);
        }(std::make_index_sequence<field_count<T>>{});
    }
    return type;
}

template <class T>
void add_value_type(NodeDesc& node, std::vector<std::string_view>& seen_templates, std::vector<const void*>& seen) {
    if constexpr (CppType<T>::is_template) {
        if (std::find(seen_templates.begin(), seen_templates.end(), CppType<T>::name) != seen_templates.end()) {
            return;
        }
        seen_templates.push_back(CppType<T>::name);
    } else {
        if (std::find(seen.begin(), seen.end(), &type_tag<T>) != seen.end()) {
            return;
        }
        seen.push_back(&type_tag<T>);
    }
    node.value_types.push_back(describe_value_type<T>());
    if constexpr (Value<T>::has_fields) {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (add_value_type<field_type<I, T>>(node, seen_templates, seen), ...);
        }(std::make_index_sequence<field_count<T>>{});
    }
}

inline void check_output_dims(NodeDesc& node, const PortDesc& port) {
    if (node.error.empty() && port.access == PortAccess::write && port.shape_fn.empty() &&
        std::ranges::find(port.dims, PortDimDesc{std::dynamic_extent}) != port.dims.end()) {
        node.error = "Node '" + node.name + "': output port '" + port.name +
                     "' has a dynamic dimension; declare a Shape for this output.";
    }
}

template <class N, class F>
void add_port(NodeDesc& node, MethodDesc& method, std::vector<std::string_view>& seen_templates,
              std::vector<const void*>& seen) {
    using info = port_traits<F>;
    constexpr auto name = F::port_name;
    if constexpr (info::kind == PortKind::param) {
        node.params = params_desc<typename info::value>();
        method.ports.push_back({std::string(name), info::access, info::kind, node.params->type});
    } else {
        using T = typename info::element;
        PortDesc port{std::string(name), info::access, info::kind, std::string(Value<T>::name),
                      info::ephemeral, info::immutable, value_type_args<T>()};
        if constexpr (requires { info::length; }) port.length = info::length;
        if constexpr (Tensor<typename info::value>) {
            if constexpr (info::access == PortAccess::write && requires { typename N::tapeout_shapes; }) {
                [&]<class... Ss>(shapes<Ss...>) {
                    ((Ss::name == name ? void(port.shape_fn = Ss::function) : void()), ...);
                }(typename N::tapeout_shapes{});
            }
            constexpr auto extents = TensorTraits<typename info::value>::extents;
            port.dims.assign(extents.begin(), extents.end());
            if (node.nttp_params.empty()) check_output_dims(node, port);
        }
        method.ports.push_back(std::move(port));
        if constexpr (is_event_input(info::kind)) {
            method.event_port = name;
        }
        add_value_type<T>(node, seen_templates, seen);
    }
}

template <class Tag>
void add_method(NodeDesc& node, std::vector<std::string_view>& seen_templates, std::vector<const void*>& seen) {
    using sig = method_signature<std::remove_cv_t<decltype(Tag::pointer)>>;
    MethodDesc method{Tag::kind, std::string(Tag::name), sig::is_static, {}, {}};
    [&]<class... Args>(PortList<Args...>) {
        method.ports.reserve(sizeof...(Args));
        (add_port<typename Tag::owner, Args>(node, method, seen_templates, seen), ...);
    }(typename sig::ports{});
    node.methods.push_back(std::move(method));
}

template <class N>
NodeDesc describe_concrete() {
    if constexpr (check_node<N>()) {
        constexpr std::string_view cpp_type = CppType<N>::name;
        NodeDesc node{std::string(unqualified(cpp_type)), std::string(cpp_type),
                      std::string(CppType<N>::header), !std::is_empty_v<N>, {}, {}, {}, {}};
        add_nttp_params(node, static_cast<nttp_params_of<N>*>(nullptr));
        std::vector<std::string_view> seen_templates;
        std::vector<const void*> seen;
        [&]<class... Tags>(methods<Tags...>) {
            (add_method<Tags>(node, seen_templates, seen), ...);
        }(typename N::tapeout_methods{});
        return node;
    } else {
        return {};
    }
}

// Pass 0 is the base specialization; pass 1 varies this argument alone.
template <class T, int Pass>
consteval T default_scalar_probe() {
    if constexpr (std::is_same_v<T, bool>) {
        return Pass != 0;
    } else if constexpr (std::is_floating_point_v<T>) {
        return Pass == 0 ? T{1.25} : T{2.75};
    } else {
        return Pass == 0 ? T{2} : T{3};
    }
}

template <class S, int Pass, class... FieldTs>
consteval S probe_struct_fields(rfl::Tuple<FieldTs*...>*) {
    return S{default_scalar_probe<FieldTs, Pass>()...};
}

template <class Param, int Pass>
consteval typename Param::type probe_nttp_param() {
    using T = typename Param::type;
    if constexpr (!Param::probes.empty()) {
        return Param::probes[Pass];
    } else if constexpr (std::is_arithmetic_v<T>) {
        return default_scalar_probe<T, Pass>();
    } else {
        return probe_struct_fields<T, Pass>(static_cast<rfl::internal::ptr_tuple_t<T>*>(nullptr));
    }
}

template <template <auto...> class Template, class ParamsTuple, std::size_t VaryIndex, std::size_t... I>
auto instantiate_probe(std::index_sequence<I...>)
    -> typename CppTemplate<Template>::template instantiate<
        probe_nttp_param<std::tuple_element_t<I, ParamsTuple>, (I == VaryIndex ? 1 : 0)>()...>;

inline std::string verify_probe_structure(const NodeDesc& base, const NodeDesc& probe,
                                          std::string_view param_name) {
    const std::string prefix =
        "Node '" + base.name + "' (probing template parameter '" + std::string(param_name) + "'): ";
    if (base.has_state != probe.has_state) {
        return prefix + "has_state varies across template specializations; family contract requires fixed statefulness.";
    }
    if (base.params != probe.params) {
        return prefix + "runtime Params schema varies across template specializations.";
    }
    if (base.methods.size() != probe.methods.size()) {
        return prefix + "method count varies across template specializations.";
    }
    for (std::size_t m = 0; m < base.methods.size(); ++m) {
        const auto& bm = base.methods[m];
        const auto& pm = probe.methods[m];
        if (bm.kind != pm.kind || bm.name != pm.name || bm.is_static != pm.is_static ||
            bm.event_port != pm.event_port || bm.ports.size() != pm.ports.size()) {
            return prefix + "method '" + bm.name + "' signature varies across template specializations.";
        }
        for (std::size_t p = 0; p < bm.ports.size(); ++p) {
            const auto& bp = bm.ports[p];
            const auto& pp = pm.ports[p];
            if (bp.name != pp.name || bp.access != pp.access || bp.kind != pp.kind || bp.type != pp.type ||
                bp.ephemeral != pp.ephemeral || bp.immutable != pp.immutable ||
                bp.type_args.size() != pp.type_args.size() || bp.dims.size() != pp.dims.size() ||
                bp.shape_fn != pp.shape_fn) {
                return prefix + "port '" + bp.name + "' interface varies across template specializations.";
            }
        }
    }
    if (base.value_types != probe.value_types) {
        return prefix + "value type definitions (such as copy_assignable or fields) vary across template specializations.";
    }
    return {};
}

template <template <auto...> class Template, class Probe>
consteval bool probe_matches_family() {
    static_assert(
        CppType<Probe>::is_template,
        "tapeout: family reflection probe resolves to a concrete TAPEOUT_TYPE alias instead of the template family");
    if constexpr (CppType<Probe>::is_template) {
        static_assert(
            CppType<Probe>::name == CppTemplate<Template>::name &&
                CppType<Probe>::header == CppTemplate<Template>::header &&
                std::is_same_v<typename CppType<Probe>::nttp_params,
                               typename CppTemplate<Template>::nttp_params>,
            "tapeout: family reflection probe resolves to a different TAPEOUT_TEMPLATE declaration");
    }
    return CppType<Probe>::is_template && CppType<Probe>::name == CppTemplate<Template>::name &&
           CppType<Probe>::header == CppTemplate<Template>::header &&
           std::is_same_v<typename CppType<Probe>::nttp_params,
                          typename CppTemplate<Template>::nttp_params>;
}

inline bool matches_probe(const PortTypeArgDesc& arg, const NttpValueDesc& probe) {
    return std::get<NttpValueDesc>(arg) == probe;
}

inline bool matches_probe(const PortDimDesc& dim, const NttpValueDesc& probe) {
    const auto size = std::get<std::size_t>(dim);
    return (probe.type == "u64" && size == probe.scalar.u64_val) ||
           (probe.type == "i64" && std::cmp_equal(size, probe.scalar.i64_val));
}

template <template <auto...> class Template, class... Params>
NodeDesc describe_family_impl(std::tuple<Params...>*) {
    using ParamsTuple = std::tuple<Params...>;
    constexpr std::size_t K = sizeof...(Params);
    static_assert(check_nttp_types(static_cast<ParamsTuple*>(nullptr)));

    using BaseInst = decltype(instantiate_probe<Template, ParamsTuple, K>(std::make_index_sequence<K>{}));
    constexpr bool base_matches = probe_matches_family<Template, BaseInst>();
    constexpr bool alts_match = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return (probe_matches_family<Template, decltype(instantiate_probe<Template, ParamsTuple, I>(
                                                   std::make_index_sequence<K>{}))>() &&
                ...);
    }(std::make_index_sequence<K>{});
    if constexpr (!base_matches || !alts_match) {
        return {};
    } else {
        NodeDesc base = describe_concrete<BaseInst>();
        const std::array base_vals{to_nttp_value_desc(probe_nttp_param<Params, 0>())...};
        const std::array alt_vals{to_nttp_value_desc(probe_nttp_param<Params, 1>())...};
        for (std::size_t k = 0; k < K; ++k) {
            const auto finite_fields = [](const NttpValueDesc& probe) {
                return std::ranges::all_of(probe.fields, [](const auto& field) {
                    return std::isfinite(field.second.f32_val) && std::isfinite(field.second.f64_val);
                });
            };
            if (!finite_fields(base_vals[k]) || !finite_fields(alt_vals[k])) {
                base.error = "Node '" + base.name + "': template parameter '" + base.nttp_params[k].name +
                             "' requires finite reflection probes.";
                return base;
            }
            if (base_vals[k] == alt_vals[k]) {
                base.error = "Node '" + base.name + "': template parameter '" + base.nttp_params[k].name +
                             "' produced identical reflection probes; supply two distinct examples.";
                return base;
            }
        }

        const auto probes = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array{describe_concrete<decltype(instantiate_probe<Template, ParamsTuple, I>(
                std::make_index_sequence<K>{}))>()...};
        }(std::make_index_sequence<K>{});
        for (std::size_t k = 0; k < K; ++k) {
            if (std::string err = verify_probe_structure(base, probes[k], base.nttp_params[k].name); !err.empty()) {
                base.error = std::move(err);
                return base;
            }
        }

        for (std::size_t m = 0; m < base.methods.size(); ++m) {
            for (std::size_t p = 0; p < base.methods[m].ports.size(); ++p) {
                auto& port = base.methods[m].ports[p];
                const auto resolve = [&](auto get, const char* label, std::optional<std::size_t> index = {}) {
                    auto& arg = get(port);
                    std::optional<std::size_t> parameter;
                    for (std::size_t k = 0; k < K; ++k) {
                        const auto& alt = get(probes[k].methods[m].ports[p]);
                        if (arg == alt) continue;
                        if (parameter || !matches_probe(arg, base_vals[k]) || !matches_probe(alt, alt_vals[k])) {
                            base.error = "Node '" + base.name + "': port '" + port.name + "' " + label;
                            if (index) base.error += " " + std::to_string(*index);
                            if constexpr (std::is_same_v<decltype(arg), PortTypeArgDesc&>) {
                                base.error += " of '" + port.type + "'";
                            }
                            base.error += " has an unrepresentable dependency on template parameters.";
                            return false;
                        }
                        parameter = k;
                    }
                    if (parameter) {
                        auto& param = base.nttp_params[*parameter];
                        arg = PortTypeArgParam{param.name};
                        if (port.access == PortAccess::read) param.source = "inferred";
                    }
                    return true;
                };
                for (std::size_t j = 0; j < port.type_args.size(); ++j) {
                    if (!resolve([j](auto& x) -> auto& { return x.type_args[j]; }, "type argument", j)) return base;
                }
                if (port.length && !resolve([](auto& x) -> auto& { return *x.length; }, "length")) return base;
                if (!port.shape_fn.empty()) {
                    std::ranges::fill(port.dims, std::dynamic_extent);
                } else {
                    for (std::size_t j = 0; j < port.dims.size(); ++j) {
                        if (!resolve([j](auto& x) -> auto& { return x.dims[j]; }, "dimension", j)) {
                            if (port.access == PortAccess::write) base.error += " Declare a Shape for this output.";
                            return base;
                        }
                    }
                }
                check_output_dims(base, port);
                if (!base.error.empty()) return base;
            }
        }
        return base;
    }
}

}  // namespace detail

template <class N>
NodeDesc describe() {
    static_assert(detail::check_cpp_type<N>());
    if constexpr (detail::check_cpp_type<N>()) {
        static_assert(!CppType<N>::is_template,
                      "tapeout: use tapeout::describe_family<Template>() / tapeout::RegisterFamily<Template> "
                      "to register a templated node family");
        if constexpr (!CppType<N>::is_template) {
            return detail::describe_concrete<N>();
        }
    }
    return {};
}

template <template <auto...> class Template>
NodeDesc describe_family() {
    constexpr bool declared = requires {
        CppTemplate<Template>::name;
        CppTemplate<Template>::header;
        typename CppTemplate<Template>::nttp_params;
    };
    static_assert(declared, "tapeout: declare the node template with TAPEOUT_TEMPLATE");
    if constexpr (declared) {
        return detail::describe_family_impl<Template>(
            static_cast<typename CppTemplate<Template>::nttp_params*>(nullptr));
    } else {
        return {};
    }
}

}  // namespace tapeout
