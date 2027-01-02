#include <tapeout/board_abi.hpp>
#include <tapeout/constant.hpp>
#include <tapeout/detail/board_error.hpp>
#include <tapeout/detail/interpret.hpp>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace tapeout::detail::interp {

std::vector<const Type*>& types() {
    static std::vector<const Type*> table;
    return table;
}

std::vector<Node>& nodes() {
    static std::vector<Node> table;
    return table;
}

namespace {

using Json = nlohmann::json;
using Id = std::uint64_t;

const auto& array(const Json& value) { return value.get_ref<const Json::array_t&>(); }
const auto& text(const Json& value) { return value.get_ref<const std::string&>(); }

std::size_t number(const Json& value) {
    static_assert(sizeof(std::size_t) == sizeof(Id));
    if (!value.is_number_unsigned()) throw std::invalid_argument("expected an unsigned integer in plan");
    return value.get<std::size_t>();
}

Key read_key(const Json& record) {
    return {text(record.at("cpp_type")), record.at("args").dump()};
}

[[noreturn]] void missing_node(const Json& record, Id id) {
    const auto& type = text(record.at("cpp_type"));
    std::string message = "node " + std::to_string(id) + ": " + type;
    std::string args;
    bool aggregate = false;
    for (const auto& pair : array(record.at("args"))) {
        const auto& arg = pair.at(1);
        const auto& kind = text(arg.at("kind"));
        const auto& value = arg.at("value");
        std::string token;
        if (kind == "struct") {
            aggregate = true;
            for (const auto& [name, field] : value.items()) {
                if (!token.empty()) token += ", ";
                token += name + "=" + field.at("value").dump();
            }
            token = "{" + token + "}";
        } else {
            token = value.dump();
        }
        message += (args.empty() ? " with " : ", ") + text(pair.at(0)) + "=" + token;
        if (!args.empty()) args += ", ";
        args += token;
        if (kind == "f32") args += "f";
    }
    message += " is not in the interpreter library";
    if (args.empty()) message += "; rebuild it from the sources that produced the registry";
    else if (!aggregate) message += "; add tapeout::RegisterInstance<" + type + "<" + args + ">>";
    throw std::invalid_argument(message);
}

void check_contract(const Json& expected, const Json& actual, std::string_view kind) {
    if (expected == actual) return;
    auto change = Json::diff(expected, actual).at(0);
    throw std::invalid_argument(std::string(kind) + " " + text(expected.at("name")) +
                                " differs at " + text(change.at("path")) +
                                "; rebuild the library and registry together");
}

// The registry names template parameters; describe_concrete reports their values.
Json specialize(Json definition, const Json& args) {
    Json values = Json::object();
    for (const auto& pair : args) values[text(pair.at(0))] = pair.at(1);
    for (auto& param : definition.at("nttp_params")) param["source"] = "explicit";
    auto resolve = [&](Json& dim) {
        if (dim.is_string()) dim = values.at(text(dim)).at("value");
    };
    for (auto& method : definition.at("methods")) {
        for (auto& port : method.at("ports")) {
            if (port.contains("length")) resolve(port.at("length"));
            if (port.contains("dims")) {
                for (auto& dim : port.at("dims")) resolve(dim);
            }
            if (!port.contains("type_args")) continue;
            for (auto& arg : port.at("type_args")) {
                if (arg.at("kind") == "parameter")
                    arg = {{"kind", "literal"}, {"value", values.at(text(arg.at("value")))}};
            }
        }
    }
    return definition;
}

// Literals are graph data, not specializations a node library can enumerate.
template <class T, class Sample>
Node literal(const Json& args) {
    const auto value = args.at(0).at(1).at("value").get<T>();
    auto node = make_node<Sample>();
    node.state = storage<T>();
    node.constant = [value](std::byte* state, std::span<Offset>) { ::new (state) T(value); };
    return node;
}

const Node& find_node(const Json& record, Id id, std::deque<Node>& literals) {
    const auto& type = text(record.at("cpp_type"));
    if (type == "tapeout::ConstantF64")
        return literals.emplace_back(literal<double, ConstantF64<0.0>>(record.at("args")));
    if (type == "tapeout::ConstantF32")
        return literals.emplace_back(literal<float, ConstantF32<0.0f>>(record.at("args")));
    auto it = std::ranges::find(nodes(), read_key(record), &Node::key);
    if (it == nodes().end()) missing_node(record, id);
    return *it;
}

const Node& check_definition(const Json& record, const Json& declarations, Id id, std::deque<Node>& literals) {
    const auto& node = find_node(record, id, literals);
    const auto& expected = declarations.at(text(record.at("name")));
    const auto& args = record.at("args");
    if (args.empty()) check_contract(expected, node.definition, "node");
    else check_contract(specialize(expected, args), node.definition, "node");
    return node;
}

Offset narrow(std::size_t n) {
    if (n > UINT32_MAX) throw std::length_error("interpreter offsets must fit in 32 bits");
    return static_cast<Offset>(n);
}

struct Lifetime {
    std::byte* data;
    Storage storage;
    std::size_t count = 0;
};

struct Objects {
    std::vector<Lifetime> live;

    ~Objects() {
        for (auto it = live.rbegin(); it != live.rend(); ++it)
            while (it->count) it->storage.destroy(it->data + --it->count * it->storage.size);
    }
};

// The same offsets address board values and construction temporaries. Release the
// tail of the mapping after propagation without moving any live state.
struct Arena {
    std::size_t size = 0, alignment = alignof(std::max_align_t);
    std::byte* mapping = nullptr;
    std::size_t bytes = 0;

    Offset reserve(Storage storage, std::size_t count = 1) {
        if (!storage.size) return 0;
        alignment = std::max(alignment, storage.alignment);
        auto offset = size + (-size % storage.alignment);
        if (offset > UINT32_MAX || count > (UINT32_MAX - offset) / storage.size)
            throw std::length_error("interpreter board exceeds 4 GiB");
        size = offset + storage.size * count;
        return static_cast<Offset>(offset);
    }

    std::byte* allocate() {
        bytes = size + alignment;
        auto* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) throw std::bad_alloc();
        mapping = ::new (ptr) std::byte[bytes];
        return mapping + (-reinterpret_cast<std::uintptr_t>(mapping) % alignment);
    }

    void release_after(std::byte* end) {
        const auto page = static_cast<std::size_t>(getpagesize());
        const auto keep = (end - mapping + page - 1) / page * page;
        if (keep < bytes) {
            munmap(mapping + keep, bytes - keep);
            bytes = keep;
        }
    }

    ~Arena() { if (bytes && mapping) munmap(mapping, bytes); }
};

using List = std::variant<std::vector<std::uint32_t>, std::vector<ListTensor<1>>, std::vector<ListTensor<2>>>;

struct Tables {
    std::vector<List> lists;
    std::vector<p::Call> calls;
    std::vector<p::Arg> args;
    std::vector<p::Copy> copies;

    void run(const p::Memory& memory, std::span<const p::Step> steps) const {
        p::run(memory, steps, calls.data(), args.data(), copies.data());
    }
};

struct Instance {
    struct Target {
        Instance& board;
        p::Group group;
    };
    abi::Descriptor descriptor{};
    std::deque<std::string> names;
    std::vector<abi::Port> inputs, outputs;
    std::vector<abi::Input> handles;
    std::vector<abi::View> views;
    std::vector<abi::Group> groups;
    std::vector<Target> targets;
    Tables code;
    std::vector<p::Step> steps;
    std::vector<p::Clear> clears;
    std::vector<p::Call> cleanups;
    std::vector<std::uint64_t> ran, summary;
    std::int32_t pending = -1;
    Offset flag_count = 0;
    Arena arena;
    Objects objects;
    p::Memory memory{};

    void finish_calls() noexcept {
        for (std::size_t i = 0; i < summary.size(); ++i) {
            if (!summary[i]) continue;
            for (auto words = std::exchange(summary[i], 0); words; words &= words - 1) {
                auto word = 64 * i + std::countr_zero(words);
                for (auto bits = std::exchange(ran[word], 0); bits; bits &= bits - 1) {
                    const auto& op = cleanups[64 * word + std::countr_zero(bits)];
                    op.invoke(memory, op, nullptr, {});
                }
            }
        }
    }

    abi::String name(const Json& value) { return abi::String::from(names.emplace_back(text(value))); }
};

void cleanup(void* ptr) noexcept {
    auto& b = *static_cast<Instance*>(ptr);
    if (b.pending < 0) return;
    b.targets[b.pending].group.clear(b.memory.flags);
    b.finish_calls();
    b.pending = -1;
}

char* run(void* ptr) noexcept {
    auto& [b, group] = *static_cast<Instance::Target*>(ptr);
    if (b.pending >= 0) cleanup(&b);
    b.pending = group.index;
    try {
        b.code.run(b.memory, group.steps);
        return nullptr;
    } catch (...) { return board_error(); }
}

struct Shape {
    std::uint32_t dims[2]{};
    std::size_t rank() const { return dims[1] ? 2 : dims[0] ? 1 : 0; }
    std::size_t size() const { return std::size_t{dims[0]} * (dims[1] ? dims[1] : 1); }
    std::size_t elements() const { return dims[0] ? size() : 1; }
    p::Call call(decltype(p::Call::invoke) fn, Offset state, Offset first, std::int32_t ran) const {
        return {fn, state, first, ran, {dims[0] ? dims[0] : 1, dims[1] ? dims[1] : 1}};
    }
    bool operator==(const Shape&) const = default;
};

Shape shape(const Json& value) {
    Shape result;
    if (value.is_null()) return result;
    const auto& dims = array(value);
    if (dims.empty() || dims.size() > 2) throw std::invalid_argument("invalid tensor rank");
    for (std::size_t i = 0; i < dims.size(); ++i) {
        auto extent = number(dims[i]);
        if (!extent || extent > UINT32_MAX) throw std::invalid_argument("invalid tensor extent");
        result.dims[i] = static_cast<std::uint32_t>(extent);
    }
    return result;
}

struct Slot {
    const Type* type;
    abi::String abi_type;
    Offset offset;
    bool immutable, temporary;
    Shape shape;

    Offset reserve(Arena& arena) const {
        auto storage = type->storage;
        if (shape.size() >= (32 + storage.size - 1) / storage.size)
            storage.alignment = std::max<std::size_t>(storage.alignment, 32);
        return arena.reserve(storage, shape.elements());
    }

    abi::Port port(abi::String name, bool event) const {
        return {name, abi_type, abi::String::from(type->rtti), type->storage.size,
                type->storage.alignment, shape.size(), event};
    }
};

struct Address : Slot {
    std::size_t step;
};

bool fits(const PortDimDesc& declared, std::size_t size) {
    auto extent = std::get<std::size_t>(declared);
    return extent == std::dynamic_extent || extent == size;
}

bool fits(const PortDesc& port, Shape actual) {
    if (actual.rank() != port.dims.size()) return false;
    for (std::size_t i = 0; i < actual.rank(); ++i)
        if (!fits(port.dims[i], actual.dims[i])) return false;
    return true;
}

std::string shape_error(Shape actual, const PortDesc& port) {
    auto format = [](std::size_t rank, auto extent) {
        std::string result = "(";
        for (std::size_t i = 0; i < rank; ++i) {
            if (i) result += ", ";
            const std::size_t n = extent(i);
            result += n == std::dynamic_extent ? "*" : std::to_string(n);
        }
        return result + (rank == 1 ? ",)" : ")");
    };
    return "the graph passes shape " + format(actual.rank(), [&](auto i) { return actual.dims[i]; }) +
           ", the library declares " + format(port.dims.size(), [&](auto i) {
               return std::get<std::size_t>(port.dims[i]);
           });
}

struct State {
    Id id;
    const Node& node;
    Offset offset;
    Shape map;
    bool per_element;
    Offset param = 0;
    std::int32_t ran = -1;
};

struct Loader {
    Instance& board;
    std::deque<Node> literals{};
    std::vector<Slot> slots{};
    std::vector<State> states{};
    Objects temporary{};

    Address address(const Json& at) const {
        auto slot = slots.at(number(at.is_array() ? at.at(0) : at));
        Address result{slot, slot.type->storage.size};
        if (!at.is_array()) return result;
        if (!at.at(1).is_null()) {
            result.offset += number(at.at(1)) * result.step;
            result.shape = shape(at.at(2));
        }
        for (const auto& field : array(at.at(3))) {
            const auto& name = text(field);
            const auto& fields = result.type->fields;
            auto it = std::ranges::find(fields, name, &Type::Field::name);
            if (result.shape.rank() || it == fields.end()) throw std::invalid_argument("invalid field " + name);
            result.offset += it->offset;
            result.type = it->type;
            result.abi_type = abi::String::from(result.type->name);
        }
        return result;
    }

    void copy(Tables& code, const Json& spec) const {
        auto src = address(spec.at(0)), dst = address(spec.at(1));
        auto count = number(spec.at(2)), read = number(spec.at(3)), write = number(spec.at(4));
        if (dst.immutable || src.type != dst.type || !src.type->copy)
            throw std::invalid_argument("invalid gather copy");
        p::Copy op{src.type->copy, src.offset, dst.offset, narrow(count), 0, 0};
        const bool projected = spec.at(0).is_array() && !array(spec.at(0).at(3)).empty();
        if (count > 1 && (read != 1 || write != 1 || projected)) {
            op.source_step = narrow(src.step * read);
            op.target_step = narrow(dst.step * write);
        }
        code.copies.push_back(op);
    }

    template <class T>
    void list(Tables& code, p::Arg& out, const Json::array_t& members, const PortDesc& port, const Type* type) const {
        auto& table = code.lists.emplace_back().emplace<std::vector<T>>();
        table.reserve(members.size());
        for (const auto& ref : members) {
            auto value = address(ref);
            if (value.type != type)
                throw std::invalid_argument("invalid list member for port " + port.name);
            if (!fits(port, value.shape))
                throw std::invalid_argument("list port " + port.name + ": " + shape_error(value.shape, port));
            auto offset = value.offset;
            if constexpr (std::is_same_v<T, std::uint32_t>) {
                table.push_back(offset);
            } else {
                auto& item = table.emplace_back();
                item.offset = offset;
                std::copy_n(value.shape.dims, value.shape.rank(), item.dims);
            }
        }
        out.list = table.data();
        out.dims[0] = static_cast<std::uint32_t>(members.size());
    }

    void allocate(const Json& plan, Parameters& input) {
        auto& arena = board.arena;
        arena.size = board.flag_count = narrow(number(plan.at("flags")));
        value_type<double>();
        value_type<float>();
        const auto& definitions = array(plan.at("definitions"));
        std::vector<const Node*> checked(definitions.size());
        const auto& records = array(plan.at("nodes"));
        states.reserve(records.size());
        for (const auto& record : records) {
            auto id = number(record.at(0));
            auto index = number(record.at(1));
            auto& node = checked.at(index);
            if (!node) node = &check_definition(definitions[index], plan.at("declarations"), id, literals);
            auto map = shape(record.at(3));
            if (map.size() > UINT32_MAX) throw std::length_error("node mapping exceeds 32 bits");
            const bool per_element = node->load && map.rank() && input.per_element(id);
            auto& state = states.emplace_back(State{id, *node, arena.reserve(node->state, map.elements()),
                                                    map, per_element});
            for (std::size_t i = 0; i < node->methods.size(); ++i) {
                if (node->methods[i].kind != MethodKind::cleanup) continue;
                state.ran = static_cast<std::int32_t>(board.cleanups.size());
                board.cleanups.push_back(map.call(node->calls[map.rank() != 0][i], state.offset, 0, -1));
            }
        }
        std::vector<std::pair<const Type*, abi::String>> values;
        for (const auto& record : array(plan.at("types"))) {
            const auto& expected = record.at("definition");
            const auto& name = text(expected.at("name"));
            const auto args = record.at("args").dump();
            auto it = std::ranges::find_if(types(), [&](auto* type) {
                return type->name == name && type->key.args == args;
            });
            if (it == types().end())
                throw std::invalid_argument("value type " + name + " is not in the interpreter library");
            check_contract(expected, (*it)->definition, "value type");
            values.emplace_back(*it, board.name(record.at("abi")));
        }
        const auto& rows = array(plan.at("values"));
        const auto& scratch = array(plan.at("scratch"));
        slots.reserve(rows.size() + scratch.size());
        for (const auto& row : rows) {
            auto [type, name] = values.at(number(row.at(0)));
            const bool immutable = row.at(1).get<bool>(), temp = row.at(2).get<bool>();
            auto dims = shape(row.at(3));
            if (immutable && dims.rank()) throw std::invalid_argument("invalid tensor constant");
            auto& slot = slots.emplace_back(Slot{type, name, 0, immutable, temp, dims});
            if (!immutable && !temp) slot.offset = slot.reserve(arena);
        }
        const auto start = arena.size;
        for (const auto& index : scratch) {
            auto slot = slots.at(number(index));
            slot.offset = slot.reserve(arena);
            slot.temporary = false;
            slots.push_back(slot);
        }
        board.descriptor.scratch_bytes = arena.size - start;
        board.descriptor.board_bytes = arena.size;
        for (auto& slot : slots)
            if (slot.temporary) slot.offset = slot.reserve(arena);
        for (auto& s : states)
            s.param = arena.reserve(s.node.param, s.per_element ? s.map.elements() : 1);
        auto* base = arena.allocate();
        board.ran.resize((board.cleanups.size() + 63) / 64);
        board.summary.resize((board.ran.size() + 63) / 64);
        board.memory = {base, ::new (base) bool[board.flag_count]{}, board.ran.data(), board.summary.data()};
        for (auto& s : states) {
            if (!s.node.load) continue;
            auto* p = base + s.param;
            auto& live = temporary.live.emplace_back(Lifetime{p, s.node.param});
            const auto dims = s.per_element ? s.map : Shape{};
            s.node.load(p, input, s.id, dims.dims[0], dims.dims[1], live.count);
        }
        input.finish(plan.at("dead_params").get<std::vector<Id>>());
        board.objects.live.reserve(rows.size() + states.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& slot = slots[i];
            if (slot.immutable) continue;
            auto& objects = slot.temporary ? temporary : board.objects;
            auto& live = objects.live.emplace_back(Lifetime{base + slot.offset, slot.type->storage});
            for (; live.count < slot.shape.elements(); ++live.count)
                slot.type->construct(live.data + live.count * live.storage.size);
        }
        for (std::size_t i = 0; i < states.size(); ++i) {
            auto& s = states[i];
            if (!s.node.constant) continue;
            const auto& outputs = array(records[i].at(2));
            std::vector<Offset> offsets(s.node.methods[0].ports.size());
            s.node.constant(base + s.offset, offsets);
            board.objects.live.push_back({base + s.offset, s.node.state, 1});
            for (std::size_t j = 0; j < offsets.size(); ++j) {
                auto& slot = slots.at(number(outputs.at(j)));
                if (!slot.immutable || slot.type != s.node.types[0][j])
                    throw std::invalid_argument("invalid constant output");
                slot.offset = s.offset + offsets[j];
            }
        }
    }

    Offset arguments(Tables& code, const State& s, std::size_t method, const Json& args,
                     Shape map) const {
        auto first = narrow(code.args.size());
        const auto& desc = s.node.methods.at(method);
        for (std::size_t j = 0; j < desc.ports.size(); ++j) {
            const auto& port = desc.ports[j];
            auto& out = code.args.emplace_back();
            if (port.kind == PortKind::param) {
                out.offset = s.param;
                if (s.per_element) {
                    out.dims[0] = 1;
                    out.dims[1] = map.dims[0];
                }
                continue;
            }
            const auto& arg = args.at(j);
            auto stale = [&](const std::string& reason) {
                throw std::invalid_argument("node " + std::to_string(s.id) + " (" + std::string(s.node.key.cpp_type) +
                                            ") " + desc.name + " port " + port.name + ": " + reason +
                                            "; rebuild the library and registry together");
            };
            if (port.length) {
                const auto& members = array(arg);
                if (members.size() > UINT32_MAX || !fits(*port.length, members.size())) stale("list length mismatch");
                auto type = s.node.types[method][j];
                if (port.dims.empty()) list<Offset>(code, out, members, port, type);
                else if (port.dims.size() == 1) list<ListTensor<1>>(code, out, members, port, type);
                else list<ListTensor<2>>(code, out, members, port, type);
                continue;
            }
            bool mapped = map.rank() != 0;
            auto value = address(arg.is_array() ? arg.at(0) : arg);
            if (s.node.types[method][j] != value.type || (port.access == PortAccess::write && value.immutable))
                stale("value type mismatch");
            out.offset = value.offset;
            if (arg.is_array()) out.flag_or_count = narrow(number(arg.at(1)));
            if (mapped && value.shape.rank()) {
                if (value.shape != map) stale("map shape mismatch");
                const auto& strides = array(arg.at(2));
                for (std::size_t k = 0; k < map.rank(); ++k)
                    if (map.dims[k] > 1) out.dims[k] = narrow(number(strides[k]));
            } else {
                if (!fits(port, value.shape)) stale(shape_error(value.shape, port));
                std::copy_n(value.shape.dims, 2, out.dims);
            }
        }
        return first;
    }

    void tables(Tables& code, const Json& plan) const {
        const auto& calls = array(plan.at("calls"));
        code.calls.reserve(calls.size());
        for (const auto& row : calls) {
            const auto& s = states.at(number(row.at(0)));
            auto method = number(row.at(1));
            auto kind = s.node.methods.at(method).kind;
            if (kind != MethodKind::compute && kind != MethodKind::event)
                throw std::invalid_argument("invalid method");
            auto map = shape(row.at(3));
            auto fn = s.node.calls[map.rank() != 0][method];
            if (!fn || (s.node.state.size && map != s.map)) throw std::invalid_argument("invalid node mapping");
            auto first = arguments(code, s, method, row.at(2), map);
            auto& op = code.calls.emplace_back(map.call(fn, s.offset, first, s.ran));
            op.members = narrow(number(row.at(4)));
        }
        for (const auto& row : array(plan.at("copies"))) copy(code, row);
    }

    static p::Step step(const Json& row) {
        if (row.is_number()) return {p::Step::call, narrow(number(row)), 0};
        auto index = narrow(number(row.at(1)));
        const auto& kind = text(row.at(0));
        if (kind == "copy") return {p::Step::copy, index, 0};
        return {p::Step::guard, index, narrow(number(row.at(2)))};
    }

    void groups(const Json& plan) {
        tables(board.code, plan);
        for (const auto& row : array(plan.at("steps"))) board.steps.push_back(step(row));
        for (const auto& row : array(plan.at("clears")))
            board.clears.push_back({narrow(number(row.at(0))), narrow(number(row.at(1)))});
        for (const auto& row : array(plan.at("groups"))) {
            auto index = static_cast<int>(board.groups.size());
            auto steps = std::span(board.steps).subspan(number(row.at(1)), number(row.at(2)));
            auto clears = std::span(board.clears).subspan(number(row.at(3)), number(row.at(4)));
            board.groups.push_back({board.name(row.at(0))});
            board.targets.push_back({board, {index, steps, clears}});
        }
    }

    void initialize(const Json& plan) {
        Tables code;
        const auto& init = plan.at("init");
        tables(code, init);
        const auto& records = array(plan.at("nodes"));
        for (const auto& row : array(init.at("steps"))) {
            if (!row.is_array() || row.at(0) != "construct") {
                auto op = step(row);
                code.run(board.memory, {&op, 1});
                continue;
            }
            auto index = number(row.at(1));
            const auto& s = states.at(index);
            if (s.node.constant) continue;
            auto op = s.map.call(nullptr, s.offset, 0, -1);
            for (std::size_t m = 0; m < s.node.methods.size(); ++m)
                if (s.node.methods[m].kind == MethodKind::init)
                    op.first = arguments(code, s, m, records[index].at(2), s.map);
            std::size_t count = 0;
            auto& completed = s.node.state.size ? board.objects.live.emplace_back(
                Lifetime{board.memory.base + s.offset, s.node.state}).count : count;
            s.node.construct(board.memory, op, code.args.data(), completed);
        }
        board.finish_calls();
        std::fill_n(board.memory.flags, board.flag_count, false);
    }

    void load(const Json& plan, abi::String params) {
        const auto version = number(plan.at("version"));
        if (version != 1)
            throw std::invalid_argument("plan version " + std::to_string(version) + " needs a newer interpreter library");
        std::vector<Parameters::Name> names;
        for (const auto& row : array(plan.at("unique_names")))
            names.emplace_back(text(row.at(0)), number(row.at(1)));
        Parameters input(params.data, params.size, names);
        allocate(plan, input);
        auto* base = board.memory.base;
        auto* flags = board.memory.flags;
        for (const auto& record : array(plan.at("inputs"))) {
            auto value = address(record.at("value"));
            if (value.immutable) throw std::invalid_argument("input cannot write to a constant");
            board.inputs.push_back(value.port(board.name(record.at("name")), false));
            board.handles.push_back({base + value.offset, flags + number(record.at("flag")),
                                     &board.pending, &board, cleanup});
        }
        for (const auto& output : array(plan.at("outputs"))) {
            auto value = address(output.at("at"));
            const auto& event = output.at("event");
            board.outputs.push_back(value.port(board.name(output.at("name")), !event.is_null()));
            board.views.push_back({base + value.offset, event.is_null() ? nullptr : flags + number(event)});
        }
        groups(plan);
        initialize(plan);
        auto& api = board.descriptor;
        api.name = board.name(plan.at("name"));
        api.free_error = free_board_error;
        api.inputs = {board.inputs.data(), board.inputs.size()};
        api.outputs = {board.outputs.data(), board.outputs.size()};
        api.groups = {board.groups.data(), board.groups.size()};
        api.destroy = [](void* ptr) noexcept { delete static_cast<Instance*>(ptr); };
        api.input = [](void* ptr, std::size_t i) noexcept -> abi::Input {
            auto* b = static_cast<Instance*>(ptr);
            return b && i < b->handles.size() ? b->handles[i] : abi::Input{};
        };
        api.output = [](void* ptr, std::size_t i) noexcept -> abi::View {
            auto* b = static_cast<Instance*>(ptr);
            return b && i < b->views.size() ? b->views[i] : abi::View{};
        };
        api.group = [](void* ptr, std::size_t i) noexcept -> abi::GroupHandle {
            auto* b = static_cast<Instance*>(ptr);
            if (!b || i >= b->targets.size()) return {};
            return {&b->targets[i], run};
        };
        api.cleanup = cleanup;
    }
};

void* create(abi::String plan, abi::String params, const abi::Descriptor** descriptor, char** error) noexcept {
    try {
        auto board = std::make_unique<Instance>();
        Loader{*board}.load(Json::parse(std::string_view(plan)), params);
        board->arena.release_after(board->memory.base + board->descriptor.board_bytes);
        *descriptor = &board->descriptor;
        return board.release();
    } catch (...) {
        if (error) *error = board_error();
        return nullptr;
    }
}

}  // namespace
}  // namespace tapeout::detail::interp

extern "C" [[gnu::visibility("default")]] const tapeout::abi::Interpreter tapeout_interpreter_v4{
    tapeout::detail::interp::create, tapeout::detail::free_board_error};
