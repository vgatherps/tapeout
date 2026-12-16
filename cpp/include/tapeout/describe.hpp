#pragma once

#include <tapeout/name.hpp>
#include <tapeout/node_rules.hpp>
#include <tapeout/port.hpp>
#include <tapeout/type.hpp>
#include <tapeout/value.hpp>

#include <rfl/to_view.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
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

struct ParamBoundsDesc {
    std::optional<NttpScalarVal> min_inc{};
    std::optional<NttpScalarVal> min_exc{};
    std::optional<NttpScalarVal> max_inc{};
    std::optional<NttpScalarVal> max_exc{};

    friend bool operator==(const ParamBoundsDesc&, const ParamBoundsDesc&) = default;
};

struct PortDesc {
    std::string name;
    PortAccess access;
    PortKind kind;
    std::string type;
    bool ephemeral = false;
    bool immutable = false;
    std::vector<PortTypeArgDesc> type_args{};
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
    std::string cpp_type{};

    friend bool operator==(const ParamFieldDesc&, const ParamFieldDesc&) = default;
};

struct ParamsDesc {
    std::string cpp_type;
    std::string cpp_header;
    std::string type;
    std::vector<ParamFieldDesc> fields;

    friend bool operator==(const ParamsDesc&, const ParamsDesc&) = default;
};

struct NttpParamDesc {
    std::string name;
    ParamsDesc schema;
    std::string source = "explicit";
    std::optional<ParamBoundsDesc> bounds{};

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
std::optional<ParamBoundsDesc> to_bounds_desc(const NttpBounds<T>& b) {
    if (b.empty()) {
        return std::nullopt;
    }
    ParamBoundsDesc desc{};
    if constexpr (!nttp_scalar<T>().name.empty() && !std::is_same_v<T, bool>) {
        if (b.has_min_inc) desc.min_inc = to_nttp_scalar_val(b.min_inc);
        if (b.has_min_exc) desc.min_exc = to_nttp_scalar_val(b.min_exc);
        if (b.has_max_inc) desc.max_inc = to_nttp_scalar_val(b.max_inc);
        if (b.has_max_exc) desc.max_exc = to_nttp_scalar_val(b.max_exc);
    }
    return desc;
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
            desc.fields.push_back({std::string(field.name), std::string(field.type), std::string(field.cpp_type)});
        }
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
            desc.fields.push_back({std::string(field.name), std::string(field.type), std::string(field.cpp_type)});
        }
        return desc;
    }
}

template <class... Params>
std::vector<NttpParamDesc> build_nttp_params(std::tuple<Params...>*) {
    std::vector<NttpParamDesc> out;
    out.reserve(sizeof...(Params));
    (out.push_back({std::string(Params::name), nttp_params_desc<typename Params::type>(), "explicit",
                    to_bounds_desc(Params::bounds)}),
     ...);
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
    node.value_types.push_back(std::move(type));
    if constexpr (Value<T>::has_fields) {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (add_value_type<field_type<I, T>>(node, seen_templates, seen), ...);
        }(std::make_index_sequence<field_count<T>>{});
    }
}

template <class F>
void add_port(NodeDesc& node, MethodDesc& method, std::vector<std::string_view>& seen_templates,
              std::vector<const void*>& seen) {
    using info = port_traits<F>;
    constexpr auto name = F::port_name;
    if constexpr (info::kind == PortKind::param) {
        node.params = params_desc<typename info::value>();
        method.ports.push_back({std::string(name), info::access, info::kind, node.params->type});
    } else {
        using T = typename info::value;
        method.ports.push_back({std::string(name), info::access, info::kind, std::string(Value<T>::name),
                                info::ephemeral, info::immutable, value_type_args<T>()});
        if constexpr (info::kind == PortKind::event_payload) {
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
        (add_port<Args>(node, method, seen_templates, seen), ...);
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

// Compute two distinct legal probe values (Pass 0 = base, Pass 1 = alternate) for one NTTP parameter.
template <class T, int Pass>
consteval T probe_unbounded_scalar() {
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
    return S{probe_unbounded_scalar<FieldTs, Pass>()...};
}

template <class T>
struct ProbePair {
    bool valid = false;
    T first{};
    T second{};
};

template <class T>
consteval T next_float_up(T x) noexcept {
    using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    if (x == T{0}) {
        return std::numeric_limits<T>::denorm_min();
    }
    U bits = std::bit_cast<U>(x);
    if (x > T{0}) {
        ++bits;
    } else {
        --bits;
    }
    return std::bit_cast<T>(bits);
}

template <class T>
consteval T next_float_down(T x) noexcept {
    return -next_float_up(-x);
}

template <class T>
consteval bool scalar_nttp_equal(T a, T b) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        return std::bit_cast<U>(a) == std::bit_cast<U>(b);
    } else {
        return a == b;
    }
}

template <class T>
consteval bool in_nttp_bounds(T x, const NttpBounds<T>& b) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        if (!is_finite_nttp_float(x)) return false;
    }
    if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
        if (b.has_min_inc && x < b.min_inc) return false;
        if (b.has_min_exc && x <= b.min_exc) return false;
        if (b.has_max_inc && x > b.max_inc) return false;
        if (b.has_max_exc && x >= b.max_exc) return false;
    }
    return true;
}

template <class Param>
consteval ProbePair<typename Param::type> select_probe_pair() {
    using T = typename Param::type;
    constexpr auto b = Param::bounds;

    if constexpr (b.has_probes) {
        if constexpr (std::is_same_v<T, bool> || std::is_arithmetic_v<T>) {
            const bool ok = !scalar_nttp_equal(b.probe0, b.probe1) && in_nttp_bounds(b.probe0, b) &&
                            in_nttp_bounds(b.probe1, b);
            return {ok, b.probe0, b.probe1};
        } else {
            return {true, b.probe0, b.probe1};
        }
    } else if constexpr (std::is_same_v<T, bool>) {
        return {true, false, true};
    } else if constexpr (std::is_integral_v<T>) {
        constexpr T min_lim = std::numeric_limits<T>::min();
        constexpr T max_lim = std::numeric_limits<T>::max();
        if constexpr (b.has_min_exc) {
            if (b.min_exc == max_lim) return {false, T{}, T{}};
        }
        if constexpr (b.has_max_exc) {
            if (b.max_exc == min_lim) return {false, T{}, T{}};
        }
        T lo = min_lim;
        if (b.has_min_inc && b.min_inc > lo) lo = b.min_inc;
        if (b.has_min_exc && static_cast<T>(b.min_exc + T{1}) > lo) lo = static_cast<T>(b.min_exc + T{1});
        T hi = max_lim;
        if (b.has_max_inc && b.max_inc < hi) hi = b.max_inc;
        if (b.has_max_exc && static_cast<T>(b.max_exc - T{1}) < hi) hi = static_cast<T>(b.max_exc - T{1});
        if (lo >= hi) return {false, T{}, T{}};
        if (lo <= T{2} && hi >= T{3}) {
            return {true, T{2}, T{3}};
        }
        return {true, lo, static_cast<T>(lo + T{1})};
    } else if constexpr (std::is_floating_point_v<T>) {
        constexpr bool has_lo = b.has_min_inc || b.has_min_exc;
        constexpr bool has_hi = b.has_max_inc || b.has_max_exc;
        constexpr T default_a = T{1.25};
        constexpr T default_b = T{2.75};
        if (in_nttp_bounds(default_a, b) && in_nttp_bounds(default_b, b)) {
            return {true, default_a, default_b};
        }
        auto try_pair = [&](T a, T c) -> ProbePair<T> {
            if (!scalar_nttp_equal(a, c) && in_nttp_bounds(a, b) && in_nttp_bounds(c, b)) {
                return {true, a, c};
            }
            return {false, T{}, T{}};
        };
        if constexpr (has_lo && has_hi) {
            T lo = b.has_min_inc ? b.min_inc : b.min_exc;
            if (b.has_min_inc && b.has_min_exc && b.min_exc > lo) lo = b.min_exc;
            T hi = b.has_max_inc ? b.max_inc : b.max_exc;
            if (b.has_max_inc && b.has_max_exc && b.max_exc < hi) hi = b.max_exc;
            if (lo >= hi) return {false, T{}, T{}};
            // Scale-safe convex combinations avoid overflow when lo < 0 and hi > 0.
            T q1 = static_cast<T>(lo * T{0.75} + hi * T{0.25});
            T q3 = static_cast<T>(lo * T{0.25} + hi * T{0.75});
            if (auto r = try_pair(q1, q3); r.valid) return r;
            T first = in_nttp_bounds(lo, b) ? lo : next_float_up(lo);
            T second = next_float_up(first);
            return try_pair(first, second);
        } else if constexpr (has_lo) {
            T lo = b.has_min_inc ? b.min_inc : b.min_exc;
            if (b.has_min_inc && b.has_min_exc && b.min_exc > lo) lo = b.min_exc;
            T mag = lo < T{0} ? -lo : lo;
            T step = mag * T{0.25};
            if (step < T{1.25}) step = T{1.25};
            if (lo <= std::numeric_limits<T>::max() - step * T{2}) {
                if (auto r = try_pair(static_cast<T>(lo + step), static_cast<T>(lo + step * T{2})); r.valid) {
                    return r;
                }
            }
            if (!in_nttp_bounds(lo, b) && lo >= std::numeric_limits<T>::max()) {
                return {false, T{}, T{}};
            }
            T first = in_nttp_bounds(lo, b) ? lo : next_float_up(lo);
            if (!is_finite_nttp_float(first) || first >= std::numeric_limits<T>::max()) {
                return {false, T{}, T{}};
            }
            T second = next_float_up(first);
            return try_pair(first, second);
        } else {
            T hi = b.has_max_inc ? b.max_inc : b.max_exc;
            if (b.has_max_inc && b.has_max_exc && b.max_exc < hi) hi = b.max_exc;
            T mag = hi < T{0} ? -hi : hi;
            T step = mag * T{0.25};
            if (step < T{1.25}) step = T{1.25};
            if (hi >= std::numeric_limits<T>::lowest() + step * T{2}) {
                if (auto r = try_pair(static_cast<T>(hi - step * T{2}), static_cast<T>(hi - step)); r.valid) {
                    return r;
                }
            }
            if (!in_nttp_bounds(hi, b) && hi <= std::numeric_limits<T>::lowest()) {
                return {false, T{}, T{}};
            }
            T second = in_nttp_bounds(hi, b) ? hi : next_float_down(hi);
            if (!is_finite_nttp_float(second) || second <= std::numeric_limits<T>::lowest()) {
                return {false, T{}, T{}};
            }
            T first = next_float_down(second);
            return try_pair(first, second);
        }
    } else {
        return {true, probe_struct_fields<T, 0>(static_cast<rfl::internal::ptr_tuple_t<T>*>(nullptr)),
                probe_struct_fields<T, 1>(static_cast<rfl::internal::ptr_tuple_t<T>*>(nullptr))};
    }
}

template <class Param, int Pass>
consteval typename Param::type probe_nttp_param() {
    constexpr auto pair = select_probe_pair<Param>();
    return Pass == 0 ? pair.first : pair.second;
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
                bp.type_args.size() != pp.type_args.size()) {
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

template <template <auto...> class Template, class... Params>
NodeDesc describe_family_impl(std::tuple<Params...>*) {
    using ParamsTuple = std::tuple<Params...>;
    constexpr std::size_t K = sizeof...(Params);
    static_assert(check_nttp_types(static_cast<ParamsTuple*>(nullptr)));

    constexpr std::array<bool, K> probe_ok{select_probe_pair<Params>().valid...};
    constexpr bool all_probes_valid = (select_probe_pair<Params>().valid && ...);
    if constexpr (!all_probes_valid) {
        constexpr std::array<std::string_view, K> names{Params::name...};
        std::string_view bad_name;
        for (std::size_t k = 0; k < K; ++k) {
            if (!probe_ok[k]) {
                bad_name = names[k];
                break;
            }
        }
        NodeDesc err_desc{};
        err_desc.name = std::string(unqualified(CppTemplate<Template>::name));
        err_desc.cpp_type = std::string(CppTemplate<Template>::name);
        err_desc.cpp_header = std::string(CppTemplate<Template>::header);
        err_desc.error = "Node '" + err_desc.name + "': template parameter '" + std::string(bad_name) +
                         "' could not produce two distinct in-bounds reflection probes; widen bounds or "
                         "supply distinct in-bounds probes with with_probes(a, b).";
        return err_desc;
    } else {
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

            std::vector<NttpValueDesc> base_vals;
            std::vector<NttpValueDesc> alt_vals;
            base_vals.reserve(K);
            alt_vals.reserve(K);
            (base_vals.push_back(to_nttp_value_desc(probe_nttp_param<Params, 0>())), ...);
            (alt_vals.push_back(to_nttp_value_desc(probe_nttp_param<Params, 1>())), ...);

            for (std::size_t k = 0; k < K; ++k) {
                if (base_vals[k] == alt_vals[k]) {
                    base.error = "Node '" + base.name + "': template parameter '" + base.nttp_params[k].name +
                                 "' produced identical reflection probes; supply two distinct in-bounds probes.";
                    return base;
                }
            }

            std::vector<NodeDesc> probes;
            probes.reserve(K);
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (probes.push_back(
                     describe_concrete<decltype(instantiate_probe<Template, ParamsTuple, I>(
                         std::make_index_sequence<K>{}))>()),
                 ...);
            }(std::make_index_sequence<K>{});

            for (std::size_t k = 0; k < K; ++k) {
                if (std::string err = verify_probe_structure(base, probes[k], base.nttp_params[k].name); !err.empty()) {
                    base.error = std::move(err);
                    return base;
                }
            }

            // Resolve each port's parameterized value type arguments across the 1 + K probes.
            // Supported relationships are direct parameter references (e.g. Vec<N>) and fixed
            // literals (e.g. Vec<4>). Reflection probes cannot prove that an arbitrary C++
            // expression is constant across all inputs: for example, Vec<N / 2 + 1> evaluates to
            // Vec<2> for both default probes N=2 and N=3, so registration would advertise fixed
            // Vec<2> and any later mismatch (e.g. N=32 -> Vec<17>) is caught only when compiling
            // the specialization's static signature assertion. Derived expressions are unsupported
            // by automatic probe inference and require explicit family declarations.
            std::vector<bool> bound_by_input(K, false);
            for (std::size_t m = 0; m < base.methods.size(); ++m) {
                auto& bm = base.methods[m];
                for (std::size_t p = 0; p < bm.ports.size(); ++p) {
                    auto& bp = bm.ports[p];
                    for (std::size_t j = 0; j < bp.type_args.size(); ++j) {
                        const auto& v_base = std::get<NttpValueDesc>(bp.type_args[j]);
                        std::vector<std::size_t> varied_by;
                        for (std::size_t k = 0; k < K; ++k) {
                            const auto& v_k = std::get<NttpValueDesc>(probes[k].methods[m].ports[p].type_args[j]);
                            if (!(v_k == v_base)) {
                                varied_by.push_back(k);
                            }
                        }
                        if (varied_by.empty()) {
                            // Invariant across all probes; recorded as a fixed literal argument.
                            continue;
                        }
                        if (varied_by.size() == 1) {
                            const std::size_t k = varied_by[0];
                            const auto& v_k = std::get<NttpValueDesc>(probes[k].methods[m].ports[p].type_args[j]);
                            if (v_base == base_vals[k] && v_k == alt_vals[k]) {
                                bp.type_args[j] = PortTypeArgParam{base.nttp_params[k].name};
                                if (bp.access == PortAccess::read) {
                                    bound_by_input[k] = true;
                                }
                                continue;
                            }
                        }
                        base.error = "Node '" + base.name + "': port '" + bp.name + "' type argument " +
                                     std::to_string(j) + " of '" + bp.type +
                                     "' has an unrepresentable dependency on template parameters.";
                        return base;
                    }
                }
            }

            for (std::size_t k = 0; k < K; ++k) {
                base.nttp_params[k].source = bound_by_input[k] ? "inferred" : "explicit";
            }
            return base;
        }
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
