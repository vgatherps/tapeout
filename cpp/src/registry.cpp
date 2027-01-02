#include <tapeout/registry.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace tapeout {

namespace {

using Json = nlohmann::ordered_json;

std::vector<DescribeFn>& registry_entries() {
    static std::vector<DescribeFn> entries;
    return entries;
}

void append_error(std::string& error, std::string_view kind, const std::string& name, std::string_view key,
                  const std::string& value, std::string_view rule) {
    if (!error.empty()) {
        error += ' ';
    }
    error += kind;
    error += " '" + name + "': ";
    error += key;
    error += " " + Json(value).dump(-1, ' ', true, Json::error_handler_t::replace) + " ";
    error += rule;
}

void check_spelling(std::string& error, std::string_view kind, const std::string& name, const std::string& cpp_type,
                    bool scalar) {
    if (!detail::is_qualified_name(cpp_type) && !(scalar && detail::is_scalar_spelling(cpp_type))) {
        append_error(error, kind, name, "cpp_type", cpp_type,
                     "must name a public C++ type; use an alias for template specializations.");
    }
}

void check_header(std::string& error, std::string_view kind, const std::string& name, const std::string& cpp_header) {
    if (!detail::valid_header(cpp_header)) {
        append_error(error, kind, name, "cpp_header", cpp_header,
                     "must be relative to an include root, e.g. \"nodes/basic.hpp\" "
                     "(no '.' or '..' segments; use [A-Za-z0-9_.+-]).");
    }
}

void check_params(std::string& error, const std::string& node, const ParamsDesc& params) {
    if (params.type == "struct") {
        check_spelling(error, "Parameters of node", node, params.cpp_type, false);
        check_header(error, "Parameters of node", node, params.cpp_header);
    }
    for (const auto& field : params.fields) check_params(error, node, field);
}

std::string_view method_kind_name(MethodKind kind) {
    switch (kind) {
        case MethodKind::init: return "init";
        case MethodKind::compute: return "compute";
        case MethodKind::event: return "event";
        case MethodKind::cleanup: return "cleanup";
    }
    return {};
}

std::string_view port_kind_name(PortKind kind) {
    switch (kind) {
        case PortKind::scalar: return "scalar";
        case PortKind::tensor: return "tensor";
        case PortKind::aggregate_scalar: return "aggregate_scalar";
        case PortKind::aggregate_tensor: return "aggregate_tensor";
        case PortKind::event_payload: return "event_payload";
        case PortKind::event_tensor_payload: return "event_tensor_payload";
        case PortKind::event: return "event";
        case PortKind::event_tensor: return "event_tensor";
        case PortKind::param: return "param";
    }
    return {};
}

Json scalar_payload_json(const NttpScalarVal& val) {
    if (val.type == "f64") return Json(val.f64_val);
    if (val.type == "f32") return Json(static_cast<double>(val.f32_val));
    if (val.type == "i64") return Json(val.i64_val);
    if (val.type == "u64") return Json(val.u64_val);
    if (val.type == "bool") return Json(val.bool_val);
    return Json();
}

Json to_tagged_json(const NttpScalarVal& val) {
    return Json{{"kind", val.type}, {"value", scalar_payload_json(val)}};
}

Json to_tagged_json(const NttpValueDesc& val) {
    if (val.type != "struct") {
        return to_tagged_json(val.scalar);
    }
    Json obj = Json::object();
    for (const auto& [name, field_val] : val.fields) {
        obj[name] = to_tagged_json(field_val);
    }
    return Json{{"kind", "struct"}, {"value", std::move(obj)}};
}

Json to_json(const ParamsDesc& params) {
    Json obj = Json::object();
    if (!params.name.empty()) {
        obj["name"] = params.name;
        obj["type"] = params.type;
    }
    if (!params.cpp_type.empty()) obj["cpp_type"] = params.cpp_type;
    if (params.name.empty()) obj["type"] = params.type;
    if (params.type == "struct") {
        obj["cpp_header"] = params.cpp_header;
        Json fields = Json::array();
        for (const auto& field : params.fields) fields.push_back(to_json(field));
        obj["fields"] = std::move(fields);
    } else if (!params.fields.empty()) {
        obj["item"] = to_json(params.fields.front());
        if (params.type == "array") obj["length"] = params.length;
    }
    return obj;
}

Json to_json(const NttpParamDesc& param, bool include_source) {
    Json obj{{"name", param.name}, {"cpp_type", param.schema.cpp_type}, {"type", param.schema.type}};
    if (include_source) obj["source"] = param.source;
    if (param.schema.type == "struct") {
        obj["cpp_header"] = param.schema.cpp_header;
        Json fields = Json::array();
        for (const auto& field : param.schema.fields) fields.push_back(to_json(field));
        obj["fields"] = std::move(fields);
    }
    return obj;
}

Json to_json(const TypeDesc& type) {
    Json obj{{"name", type.name}, {"cpp_type", type.cpp_type}, {"cpp_header", type.cpp_header},
             {"copy_assignable", type.copy_assignable}, {"kind", type.kind}};
    if (!type.nttp_params.empty()) {
        Json nttps = Json::array();
        for (const NttpParamDesc& param : type.nttp_params) {
            nttps.push_back(to_json(param, false));
        }
        obj["nttp_params"] = std::move(nttps);
    }
    if (type.kind == "struct") {
        Json fields = Json::array();
        for (const TypeFieldDesc& field : type.fields) {
            fields.push_back(Json{{"name", field.name}, {"type", field.type}});
        }
        obj["fields"] = std::move(fields);
    }
    return obj;
}

std::string type_label(const TypeDesc& type) {
    std::string label = type.cpp_type;
    if (!type.nttp_params.empty()) {
        label += "<";
        for (std::size_t i = 0; i < type.nttp_params.size(); ++i) {
            if (i > 0) label += ", ";
            label += type.nttp_params[i].name + ": " + type.nttp_params[i].schema.type;
        }
        label += ">";
    }
    label += " (" + type.kind;
    for (std::size_t i = 0; i < type.fields.size(); ++i) {
        label += i == 0 ? ": " : ", ";
        label += type.fields[i].name + " " + type.fields[i].type;
    }
    return label + ") from " + type.cpp_header + (type.copy_assignable ? "" : " (not copy assignable)");
}

Json to_json(const PortTypeArgDesc& arg) {
    return std::visit(
        [](const auto& item) -> Json {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, PortTypeArgParam>) {
                return Json{{"kind", "parameter"}, {"value", item.name}};
            } else {
                return Json{{"kind", "literal"}, {"value", to_tagged_json(item)}};
            }
        },
        arg);
}

Json to_json(const PortDimDesc& dim) {
    if (const auto* param = std::get_if<PortTypeArgParam>(&dim)) return Json(param->name);
    const auto size = std::get<std::size_t>(dim);
    return size == std::dynamic_extent ? Json(nullptr) : Json(size);
}

Json to_json(const PortDesc& port) {
    Json obj{
        {"name", port.name},
        {"access", port.access == PortAccess::read ? "read" : "write"},
        {"kind", port_kind_name(port.kind)},
        {"type", port.type},
    };
    if (!port.type_args.empty()) {
        Json args = Json::array();
        for (const PortTypeArgDesc& arg : port.type_args) {
            args.push_back(to_json(arg));
        }
        obj["type_args"] = std::move(args);
    }
    if (port.length) obj["length"] = to_json(*port.length);
    if (!port.dims.empty()) {
        obj["ndim"] = port.dims.size();
        if (!port.shape_fn.empty()) obj["shape_fn"] = port.shape_fn;
        Json dims = Json::array();
        for (const auto& dim : port.dims) dims.push_back(to_json(dim));
        obj["dims"] = std::move(dims);
    }
    if (port.ephemeral) {
        obj["ephemeral"] = true;
    }
    if (port.immutable) {
        obj["immutable"] = true;
    }
    return obj;
}

Json to_json(const MethodDesc& method) {
    Json obj{
        {"kind", method_kind_name(method.kind)},
        {"name", method.name},
        {"static", method.is_static},
    };
    if (method.kind == MethodKind::event) {
        obj["event_port"] = method.event_port;
    }
    Json ports = Json::array();
    for (const PortDesc& port : method.ports) {
        ports.push_back(to_json(port));
    }
    obj["ports"] = std::move(ports);
    return obj;
}

Json to_json(const NodeDesc& node) {
    Json obj{
        {"name", node.name},
        {"cpp_type", node.cpp_type},
        {"cpp_header", node.cpp_header},
        {"has_state", node.has_state},
    };
    if (node.params) {
        obj["params"] = to_json(*node.params);
    }
    if (!node.nttp_params.empty()) {
        Json nttps = Json::array();
        for (const NttpParamDesc& param : node.nttp_params) {
            nttps.push_back(to_json(param, true));
        }
        obj["nttp_params"] = std::move(nttps);
    }
    Json methods = Json::array();
    for (const MethodDesc& method : node.methods) {
        methods.push_back(to_json(method));
    }
    obj["methods"] = std::move(methods);
    return obj;
}

// One sentence per key shared by several items of a list sorted by that key.
template <class T, class KeyOf, class Label>
void append_shared_keys(std::string& error, const std::vector<T>& sorted, KeyOf key_of, Label label,
                        std::string_view subject, std::string_view key, std::string_view rule) {
    for (std::size_t first = 0; first < sorted.size();) {
        std::size_t last = first + 1;
        while (last < sorted.size() && key_of(sorted[last]) == key_of(sorted[first])) {
            ++last;
        }
        if (last - first > 1) {
            if (!error.empty()) {
                error += ' ';
            }
            error += subject;
            error += " share ";
            error += key;
            error += " '" + key_of(sorted[first]) + "': ";
            for (std::size_t i = first; i < last; ++i) {
                error += label(sorted[i]);
                error += i + 1 < last ? ", " : ". ";
            }
            error += rule;
        }
        first = last;
    }
}

}  // namespace

#ifdef TAPEOUT_INTERPRETER
nlohmann::json detail::interp::tagged_argument(const NttpValueDesc& value) {
    return to_tagged_json(value);
}

namespace {
void strip_metadata(Json& value) {
    if (value.is_object()) {
        // A literal can have user fields named doc or cpp_header.
        if (value.value("kind", "") == "literal") return;
        value.erase("cpp_header");
        value.erase("doc");
    }
    if (value.is_structured()) {
        for (auto& child : value) strip_metadata(child);
    }
}

template <class T>
nlohmann::json declaration(const T& desc) {
    auto result = to_json(desc);
    strip_metadata(result);
    return result;
}
}  // namespace

nlohmann::json detail::interp::contract(const NodeDesc& node) {
    auto result = declaration(node);
    // Family reflection leaves these dimensions to the shape function. Bind checks the concrete extents.
    if (!node.nttp_params.empty()) {
        for (auto& method : result.at("methods")) {
            for (auto& port : method.at("ports")) {
                if (port.contains("shape_fn")) std::fill(port.at("dims").begin(), port.at("dims").end(), nullptr);
            }
        }
    }
    return result;
}
nlohmann::json detail::interp::contract(const TypeDesc& type) { return declaration(type); }
#endif

void add_entry(DescribeFn describe) {
    registry_entries().push_back(describe);
}

RegistryResult registry_json(std::span<const NodeDesc> nodes) {
    std::vector<const NodeDesc*> sorted;
    std::vector<const TypeDesc*> types;
    std::string error;
    for (const NodeDesc& node : nodes) {
        sorted.push_back(&node);
    }
    std::sort(sorted.begin(), sorted.end(), [](const NodeDesc* a, const NodeDesc* b) {
        return std::tie(a->name, a->cpp_type) < std::tie(b->name, b->cpp_type);
    });
    std::vector<const TypeDesc*> collected;
    for (const NodeDesc* node : sorted) {
        if (!node->error.empty()) {
            if (!error.empty()) {
                error += ' ';
            }
            error += node->error;
        }
        check_header(error, "Node", node->name, node->cpp_header);
        check_spelling(error, "Node", node->name, node->cpp_type, false);
        if (node->params) check_params(error, node->name, *node->params);
        for (const NttpParamDesc& param : node->nttp_params) {
            const auto& params = param.schema;
            check_spelling(error, "NTTP parameter of node", node->name, params.cpp_type, params.type != "struct");
            if (params.type == "struct") {
                check_header(error, "NTTP parameter of node", node->name, params.cpp_header);
            }
        }
        for (const TypeDesc& type : node->value_types) {
            collected.push_back(&type);
        }
    }
    std::stable_sort(collected.begin(), collected.end(), [](const TypeDesc* a, const TypeDesc* b) {
        return std::tie(a->name, a->cpp_type) < std::tie(b->name, b->cpp_type);
    });
    for (std::size_t first = 0; first < collected.size();) {
        std::size_t last = first + 1;
        while (last < collected.size() && collected[last]->name == collected[first]->name &&
               collected[last]->cpp_type == collected[first]->cpp_type) {
            ++last;
        }
        const auto group = static_cast<std::ptrdiff_t>(types.size());
        for (std::size_t i = first; i < last; ++i) {
            const TypeDesc* type = collected[i];
            if (std::none_of(types.begin() + group, types.end(), [type](auto other) { return *other == *type; })) {
                check_header(error, "Value type", type->name, type->cpp_header);
                check_spelling(error, "Value type", type->name, type->cpp_type,
                               type->nttp_params.empty() && (type->kind == "opaque" || type->kind == "builtin"));
                for (const NttpParamDesc& param : type->nttp_params) {
                    const auto& params = param.schema;
                    check_spelling(error, "NTTP parameter of value type", type->name, params.cpp_type,
                                   params.type != "struct");
                    if (params.type == "struct") {
                        check_header(error, "NTTP parameter of value type", type->name, params.cpp_header);
                    }
                }
                types.push_back(type);
            }
        }
        first = last;
    }
    auto by_cpp_type = types;
    std::stable_sort(by_cpp_type.begin(), by_cpp_type.end(), [](const TypeDesc* a, const TypeDesc* b) {
        return std::tie(a->cpp_type, a->name) < std::tie(b->cpp_type, b->name);
    });
    by_cpp_type.erase(std::unique(by_cpp_type.begin(), by_cpp_type.end(),
                                  [](const TypeDesc* a, const TypeDesc* b) {
                                      return a->cpp_type == b->cpp_type && a->name == b->name;
                                  }),
                      by_cpp_type.end());

    append_shared_keys(error, sorted, [](const NodeDesc* node) -> const std::string& { return node->name; },
                       [](const NodeDesc* node) { return node->cpp_type; }, "Nodes", "the name",
                       "Node names must be unique within a registry.");
    append_shared_keys(error, types, [](const TypeDesc* type) -> const std::string& { return type->name; },
                       [](const TypeDesc* type) { return type_label(*type); }, "Value types", "the name",
                       "A value type name must have one definition within a registry.");
    append_shared_keys(error, by_cpp_type, [](const TypeDesc* type) -> const std::string& { return type->cpp_type; },
                       [](const TypeDesc* type) { return type->name; }, "Value types", "the C++ type",
                       "A C++ type has one value type name within a registry.");
    if (!error.empty()) {
        return {{}, std::move(error)};
    }

    Json types_json = Json::array();
    for (const TypeDesc* type : types) {
        types_json.push_back(to_json(*type));
    }
    Json nodes_json = Json::array();
    for (const NodeDesc* node : sorted) {
        nodes_json.push_back(to_json(*node));
    }
    Json doc{
        {"schema_version", 2},
        {"types", std::move(types_json)},
        {"nodes", std::move(nodes_json)},
    };
    return {doc.dump(2) + '\n', {}};
}

std::vector<NodeDesc> registered_nodes() {
    const auto& entries = registry_entries();
    std::vector<NodeDesc> nodes;
    nodes.reserve(entries.size());
    for (const auto& entry : entries) {
        nodes.push_back(entry());
    }
    return nodes;
}

int dump_registry(std::ostream& out, std::ostream& err) {
    const std::vector<NodeDesc> nodes = registered_nodes();
    if (nodes.empty()) {
        err << "No nodes are registered. A static node library must be linked whole "
               "($<LINK_LIBRARY:WHOLE_ARCHIVE,library>) or its registrations are dropped.\n";
        return 1;
    }
    const RegistryResult result = registry_json(nodes);
    if (!result.error.empty()) {
        err << result.error << '\n';
        return 1;
    }
    out << result.json;
    out.flush();
    if (!out) {
        err << "Writing the registry text failed.\n";
        return 1;
    }
    return 0;
}

}  // namespace tapeout
