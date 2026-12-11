#include <tapeout/registry.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace tapeout {

namespace {

Entry* registry_head = nullptr;

class JsonWriter {
public:
    void begin_object() { open('{'); }
    void end_object() { close('}'); }
    void begin_array() { open('['); }
    void end_array() { close(']'); }

    void key(std::string_view k) {
        before_value();
        write_string(k);
        out_ += ": ";
        after_key_ = true;
    }

    void string(std::string_view s) {
        before_value();
        write_string(s);
    }

    void boolean(bool b) {
        before_value();
        out_ += b ? "true" : "false";
    }

    void number(long long n) {
        before_value();
        out_ += std::to_string(n);
    }

    std::string finish() && {
        out_ += '\n';
        return std::move(out_);
    }

private:
    void open(char bracket) {
        before_value();
        out_ += bracket;
        ++depth_;
        first_ = true;
    }

    void close(char bracket) {
        --depth_;
        if (!first_) {
            newline();
        }
        out_ += bracket;
        first_ = false;
    }

    void before_value() {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (depth_ > 0) {
            if (!first_) {
                out_ += ',';
            }
            newline();
        }
        first_ = false;
    }

    void newline() {
        out_ += '\n';
        out_.append(2 * static_cast<std::size_t>(depth_), ' ');
    }

    void write_string(std::string_view s) {
        out_ += '"';
        for (const char c : s) {
            switch (c) {
                case '"': out_ += "\\\""; break;
                case '\\': out_ += "\\\\"; break;
                case '\n': out_ += "\\n"; break;
                case '\r': out_ += "\\r"; break;
                case '\t': out_ += "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        char buf[7];
                        std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                        out_ += buf;
                    } else {
                        out_ += c;
                    }
            }
        }
        out_ += '"';
    }

    std::string out_;
    int depth_ = 0;
    bool first_ = true;
    bool after_key_ = false;
};

std::string_view method_kind_name(MethodKind kind) {
    switch (kind) {
        case MethodKind::init: return "init";
        case MethodKind::compute: return "compute";
        case MethodKind::event: return "event";
    }
    return {};
}

std::string_view port_kind_name(PortKind kind) {
    switch (kind) {
        case PortKind::scalar: return "scalar";
        case PortKind::event_payload: return "event_payload";
        case PortKind::event: return "event";
        case PortKind::param: return "param";
    }
    return {};
}

void write_type(JsonWriter& w, const TypeDesc& type) {
    w.begin_object();
    w.key("name");
    w.string(type.name);
    w.key("cpp_type");
    w.string(type.cpp_type);
    w.key("kind");
    w.string(type.kind);
    if (type.kind == "struct") {
        w.key("fields");
        w.begin_array();
        for (const TypeFieldDesc& field : type.fields) {
            w.begin_object();
            w.key("name");
            w.string(field.name);
            w.key("type");
            w.string(field.type);
            w.end_object();
        }
        w.end_array();
    }
    w.end_object();
}

std::string type_label(const TypeDesc& type) {
    std::string label = type.cpp_type + " (" + type.kind;
    for (std::size_t i = 0; i < type.fields.size(); ++i) {
        label += i == 0 ? ": " : ", ";
        label += type.fields[i].name + " " + type.fields[i].type;
    }
    return label + ")";
}

void write_params(JsonWriter& w, const ParamsDesc& params) {
    w.begin_object();
    w.key("cpp_type");
    w.string(params.cpp_type);
    w.key("type");
    w.string(params.type);
    if (params.type == "struct") {
        w.key("fields");
        w.begin_array();
        for (const ParamFieldDesc& field : params.fields) {
            w.begin_object();
            w.key("name");
            w.string(field.name);
            w.key("type");
            w.string(field.type);
            w.end_object();
        }
        w.end_array();
    }
    w.end_object();
}

void write_port(JsonWriter& w, const PortDesc& port) {
    w.begin_object();
    w.key("name");
    w.string(port.name);
    w.key("access");
    w.string(port.access == PortAccess::read ? "read" : "write");
    w.key("kind");
    w.string(port_kind_name(port.kind));
    w.key("type");
    w.string(port.type);
    w.end_object();
}

void write_method(JsonWriter& w, const MethodDesc& method) {
    w.begin_object();
    w.key("kind");
    w.string(method_kind_name(method.kind));
    w.key("name");
    w.string(method.name);
    w.key("static");
    w.boolean(method.is_static);
    if (method.kind == MethodKind::event) {
        w.key("event_port");
        w.string(method.event_port);
    }
    w.key("ports");
    w.begin_array();
    for (const PortDesc& port : method.ports) {
        write_port(w, port);
    }
    w.end_array();
    w.end_object();
}

void write_node(JsonWriter& w, const NodeDesc& node) {
    w.begin_object();
    w.key("name");
    w.string(node.name);
    w.key("cpp_type");
    w.string(node.cpp_type);
    w.key("has_state");
    w.boolean(node.has_state);
    if (node.params) {
        w.key("params");
        write_params(w, *node.params);
    }
    w.key("methods");
    w.begin_array();
    for (const MethodDesc& method : node.methods) {
        write_method(w, method);
    }
    w.end_array();
    w.end_object();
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

void add_entry(Entry& entry) noexcept {
    entry.next = registry_head;
    registry_head = &entry;
}

RegistryResult registry_json(std::span<const NodeDesc> nodes) {
    std::vector<const NodeDesc*> sorted;
    std::vector<TypeDesc> types;
    for (const NodeDesc& node : nodes) {
        sorted.push_back(&node);
    }
    std::sort(sorted.begin(), sorted.end(), [](const NodeDesc* a, const NodeDesc* b) {
        return std::tie(a->name, a->cpp_type) < std::tie(b->name, b->cpp_type);
    });
    std::vector<const TypeDesc*> collected;
    for (const NodeDesc* node : sorted) {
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
            if (std::find(types.begin() + group, types.end(), *collected[i]) == types.end()) {
                types.push_back(*collected[i]);
            }
        }
        first = last;
    }
    std::vector<const TypeDesc*> by_cpp_type;
    for (const TypeDesc& type : types) {
        by_cpp_type.push_back(&type);
    }
    std::stable_sort(by_cpp_type.begin(), by_cpp_type.end(), [](const TypeDesc* a, const TypeDesc* b) {
        return std::tie(a->cpp_type, a->name) < std::tie(b->cpp_type, b->name);
    });
    by_cpp_type.erase(std::unique(by_cpp_type.begin(), by_cpp_type.end(),
                                  [](const TypeDesc* a, const TypeDesc* b) {
                                      return a->cpp_type == b->cpp_type && a->name == b->name;
                                  }),
                      by_cpp_type.end());

    std::string error;
    append_shared_keys(error, sorted, [](const NodeDesc* node) -> const std::string& { return node->name; },
                       [](const NodeDesc* node) { return node->cpp_type; }, "Nodes", "the name",
                       "Node names must be unique within a registry.");
    append_shared_keys(error, types, [](const TypeDesc& type) -> const std::string& { return type.name; },
                       [](const TypeDesc& type) { return type_label(type); }, "Value types", "the name",
                       "A value type name has one C++ type, kind and field list within a registry.");
    append_shared_keys(error, by_cpp_type, [](const TypeDesc* type) -> const std::string& { return type->cpp_type; },
                       [](const TypeDesc* type) { return type->name; }, "Value types", "the C++ type",
                       "A C++ type has one value type name within a registry.");
    if (!error.empty()) {
        return {{}, std::move(error)};
    }

    JsonWriter w;
    w.begin_object();
    w.key("schema_version");
    w.number(2);
    w.key("types");
    w.begin_array();
    for (const TypeDesc& type : types) {
        write_type(w, type);
    }
    w.end_array();
    w.key("nodes");
    w.begin_array();
    for (const NodeDesc* node : sorted) {
        write_node(w, *node);
    }
    w.end_array();
    w.end_object();
    return {std::move(w).finish(), {}};
}

std::vector<NodeDesc> registered_nodes() {
    std::vector<NodeDesc> nodes;
    for (const Entry* entry = registry_head; entry != nullptr; entry = entry->next) {
        nodes.push_back(entry->describe());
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
