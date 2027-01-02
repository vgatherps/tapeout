#pragma once

#include <tapeout/describe.hpp>
#include <tapeout/detail/params.hpp>
#include <tapeout/detail/program.hpp>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

namespace tapeout::detail {

template <class T>
    requires (param_kind<T> == ParamKind::structure)
struct ParamReader<T> {
    static T read(const json_dom::Value& value, const std::string& path) {
        return visit_param_fields<T>([&]<auto... Names, class... Fields>(
                rfl::Literal<Names...>*, rfl::Tuple<Fields*...>*) {
            ParamFields fields(value, path, {Names.string_view()...});
            return T{fields.field<Fields>(Names.string_view().data())...};
        });
    }
};

namespace interp {

namespace p = program;
using Offset = std::uint32_t;

nlohmann::json tagged_argument(const NttpValueDesc& value);
nlohmann::json contract(const NodeDesc& node);
nlohmann::json contract(const TypeDesc& type);

struct Key {
    std::string_view cpp_type;
    std::string args;
    bool operator==(const Key&) const = default;
};

template <class T>
Key key() {
    auto args = nlohmann::json::array();
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (args.push_back({std::tuple_element_t<I, nttp_params_of<T>>::name,
                         tagged_argument(to_nttp_value_desc(std::get<I>(CppType<T>::nttp_values)))}), ...);
    }(std::make_index_sequence<std::tuple_size_v<nttp_params_of<T>>>{});
    // Comparing JSON numbers directly would merge +0.0 and -0.0.
    return {CppType<T>::name, args.dump()};
}

struct Storage {
    std::size_t size;
    std::size_t alignment;
    void (*destroy)(void*) noexcept;
};

template <class T>
constexpr Storage storage() {
    return {sizeof(T), alignof(T), [](void* p) noexcept { std::destroy_at(static_cast<T*>(p)); }};
}

struct Type {
    struct Field {
        std::string_view name;
        const Type* type;
        std::size_t offset;
    };
    Key key;
    std::string_view name;
    std::string_view rtti;
    nlohmann::json definition;
    Storage storage;
    void (*construct)(void*);
    decltype(p::Copy::invoke) copy = nullptr;
    std::vector<Field> fields{};
};

struct Node {
    Key key;
    nlohmann::json definition;
    Storage state;
    Storage param{};
    void (*load)(std::byte*, Parameters&, std::uint64_t, std::size_t, std::size_t, std::size_t&) = nullptr;
    void (*construct)(const p::Memory&, const p::Call&, const p::Arg*, std::size_t&) = nullptr;
    std::function<void(std::byte*, std::span<Offset>)> constant{};
    std::vector<MethodDesc> methods{};
    std::vector<std::vector<const Type*>> types{};
    std::vector<decltype(p::Call::invoke)> calls[2]{};
};

std::vector<const Type*>& types();
std::vector<Node>& nodes();

template <class T>
const Type* value_type() {
    static const Type* registered = [] {
        static Type type{key<T>(), Value<T>::name, typeid(T).name(), contract(describe_value_type<T>()), storage<T>(),
                         [](void* p) { ::new (p) T(Value<T>::invalid()); }};
        if constexpr (std::is_copy_assignable_v<T>) type.copy = p::copy<T>;
        if constexpr (field_count<T>) {
            T sample = Value<T>::invalid();
            auto address = [](const auto& x) {
                return reinterpret_cast<std::uintptr_t>(std::addressof(x));
            };
            [&]<class... F>(std::tuple<F...>*) {
                type.fields = {{F::name, value_type<typename F::type>(),
                                address(sample.*F::member) - address(sample)}...};
            }(static_cast<typename CppType<T>::fields*>(nullptr));
        }
        types().push_back(&type);
        return &type;
    }();
    return registered;
}

// A graph may pass a plain value through without calling any specialization.
template <class P>
void add_family_port() {
    using Info = port_traits<P>;
    if constexpr (Info::kind != PortKind::param) {
        using T = typename Info::element;
        if constexpr (!CppType<T>::is_template) value_type<T>();
    }
}

template <template <auto...> class Template>
void add_family() {
    using Params = typename CppTemplate<Template>::nttp_params;
    constexpr auto count = std::tuple_size_v<Params>;
    using Probe = decltype(instantiate_probe<Template, Params, count>(std::make_index_sequence<count>{}));
    []<class... Tags>(methods<Tags...>) {
        auto ports = []<class... P>(PortList<P...>) { (add_family_port<P>(), ...); };
        (ports(ports_of<Tags>{}), ...);
    }(typename Probe::tapeout_methods{});
}

// Keep the outputs together. A constant initializer can write several immovable values.
template <class Tag, class Seq, class... P>
struct Constant;

template <class Tag, std::size_t... I, class... P>
struct Constant<Tag, std::index_sequence<I...>, P...>
    : ConstOutStorage<std::index_sequence<I...>, typename port_traits<P>::value...> {
    template <std::size_t J, class Port>
    constexpr auto& output() {
        return static_cast<ConstOutSlot<J, typename port_traits<Port>::value>&>(*this).value;
    }
    constexpr Constant() { (void)Tag::pointer(P{output<I, P>()}...); }
    static consteval Constant make() { return Constant{}; }
    static void construct(std::byte* state, std::span<Offset> offsets) {
        auto* holder = ::new (state) Constant(make());
        ((offsets[I] = reinterpret_cast<std::byte*>(std::addressof(holder->template output<I, P>())) - state), ...);
    }
};

template <class P>
const Type* add_port(Node& node) {
    if constexpr (port_traits<P>::kind == PortKind::param) {
        using T = typename port_traits<P>::value;
        node.param = storage<T>();
        node.load = [](std::byte* out, Parameters& params, std::uint64_t id, std::size_t rows,
                       std::size_t cols, std::size_t& constructed) {
            if (!rows) {
                ::new (out) T(params.take<T>(id));
                ++constructed;
                return;
            }
            auto values = params.take_mapped<T>(id, rows, cols);
            // Keep real objects in the arena even when take_mapped returns vector<bool>.
            for (; constructed < values.size(); ++constructed)
                ::new (out + constructed * sizeof(T)) T(std::move(values[constructed]));
        };
        return nullptr;
    } else {
        return value_type<typename port_traits<P>::element>();
    }
}

template <class Tag, class... P>
void add_method(Node& node, PortList<P...>) {
    node.types.push_back({add_port<P>(node)...});
    auto& invoke = node.calls[0].emplace_back();
    auto& mapped = node.calls[1].emplace_back();
    if constexpr ((port_traits<P>::immutable || ...)) {
        using Holder = Constant<Tag, std::index_sequence_for<P...>, P...>;
        node.state = storage<Holder>();
        node.constant = Holder::construct;
    } else if constexpr (Tag::kind == MethodKind::init) {
        node.construct = [](const p::Memory& mem, const p::Call& op, const p::Arg* args, std::size_t& count) {
            using N = typename Tag::owner;
            auto init = [&]<std::size_t... I>(p::Index at, std::index_sequence<I...>) {
                if constexpr (std::is_empty_v<N>) {
                    (void)Tag::pointer(p::port<true, P>(mem, args[op.first + I], at)...);
                } else {
                    auto* state = mem.base + op.state + count * sizeof(N);
                    ::new (state) N(Tag::pointer(p::port<true, P>(mem, args[op.first + I], at)...));
                    ++count;
                }
            };
            for (Offset col = 0; col < op.shape[1]; ++col)
                for (Offset row = 0; row < op.shape[0]; ++row)
                    init({row, col}, std::index_sequence_for<P...>{});
        };
    } else {
        invoke = p::call<false, Tag, P...>;
        if constexpr (!((Tensor<typename port_traits<P>::value> || requires { port_traits<P>::length; } ||
                         port_traits<P>::kind == PortKind::event) || ...))
            mapped = p::call<true, Tag, P...>;
    }
}

template <class N>
Node make_node() {
    auto desc = describe_concrete<N>();
    Node node{key<N>(), contract(desc), std::is_empty_v<N> ? Storage{} : storage<N>()};
    node.methods = std::move(desc.methods);
    [&]<class... Tags>(methods<Tags...>) {
        (add_method<Tags>(node, ports_of<Tags>{}), ...);
        if constexpr (((Tags::kind != MethodKind::init) && ...)) {
            node.construct = [](const p::Memory& mem, const p::Call& op, const p::Arg*, std::size_t& count) {
                using Owner = typename std::tuple_element_t<0, std::tuple<Tags...>>::owner;
                for (std::size_t i = 0; i < std::size_t{op.shape[0]} * op.shape[1]; ++i) {
                    if constexpr (std::is_empty_v<Owner>) (void)Owner{};
                    else {
                        ::new (mem.base + op.state + count * sizeof(Owner)) Owner{};
                        ++count;
                    }
                }
            };
        }
    }(typename N::tapeout_methods{});
    return node;
}

template <class N>
void add_node() {
    nodes().push_back(make_node<N>());
}

}  // namespace interp
}  // namespace tapeout::detail
