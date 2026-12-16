#pragma once

#include <tapeout/name.hpp>

#include <array>
#include <cstddef>
#include <string_view>
#include <tuple>
#include <type_traits>

namespace tapeout {

template <class T>
struct CppType;

template <template <auto...> class Template>
struct CppTemplate;

// Structural C++20 bounds and optional reflection probe metadata for non-type template parameters.
// Reflection probes are used only during RegisterFamily extraction; they do not restrict which
// specializations a graph may instantiate. Automatic probe inference supports direct parameter
// references and fixed literals only — it cannot prove that a derived C++ expression (such as
// N / 2 + 1) is constant across all inputs.
template <class T>
struct NttpBounds {
    bool has_min_inc = false;
    T min_inc{};
    bool has_min_exc = false;
    T min_exc{};
    bool has_max_inc = false;
    T max_inc{};
    bool has_max_exc = false;
    T max_exc{};
    bool has_probes = false;
    T probe0{};
    T probe1{};

    constexpr bool empty() const noexcept {
        return !has_min_inc && !has_min_exc && !has_max_inc && !has_max_exc;
    }

    constexpr NttpBounds with_probes(T first, T second) const noexcept {
        NttpBounds copy = *this;
        copy.has_probes = true;
        copy.probe0 = first;
        copy.probe1 = second;
        return copy;
    }
};

template <class T>
consteval NttpBounds<T> probes(T first, T second) noexcept {
    NttpBounds<T> b{};
    b.has_probes = true;
    b.probe0 = first;
    b.probe1 = second;
    return b;
}

template <class T>
consteval NttpBounds<T> min_inc(T value) noexcept {
    NttpBounds<T> b{};
    b.has_min_inc = true;
    b.min_inc = value;
    return b;
}

template <class T>
consteval NttpBounds<T> min_exc(T value) noexcept {
    NttpBounds<T> b{};
    b.has_min_exc = true;
    b.min_exc = value;
    return b;
}

template <class T>
consteval NttpBounds<T> max_inc(T value) noexcept {
    NttpBounds<T> b{};
    b.has_max_inc = true;
    b.max_inc = value;
    return b;
}

template <class T>
consteval NttpBounds<T> max_exc(T value) noexcept {
    NttpBounds<T> b{};
    b.has_max_exc = true;
    b.max_exc = value;
    return b;
}

template <class T>
consteval NttpBounds<T> range_inc(T lo, T hi) noexcept {
    NttpBounds<T> b{};
    b.has_min_inc = true;
    b.min_inc = lo;
    b.has_max_inc = true;
    b.max_inc = hi;
    return b;
}

namespace detail {

template <FixedString Name>
consteval bool check_nttp_name() {
    constexpr std::size_t length = sizeof(Name.data) - 1;
    static_assert(Name.data[length] == '\0', "tapeout: an NTTP name must end in a null character");
    if constexpr (Name.data[length] == '\0') {
        constexpr std::string_view view{Name.data, length};
        static_assert(is_identifier(view), "tapeout: every NTTP name is an ASCII identifier");
        static_assert(!is_python_keyword(view),
                      "tapeout: node short names, port names, NTTP names and param field names are not Python keywords");
    }
    return true;
}

}  // namespace detail

// Declares a named C++20 non-type template parameter on a templated node or value type (used with TAPEOUT_TEMPLATE).
template <class T, detail::FixedString Name, NttpBounds<T> Bounds = NttpBounds<T>{}>
struct Nttp {
    static_assert(detail::check_nttp_name<Name>());
    using type = T;
    static constexpr std::string_view name{Name.data, sizeof(Name.data) - 1};
    static constexpr NttpBounds<T> bounds = Bounds;
};

namespace detail {

template <class P>
inline constexpr bool is_nttp = false;
template <class T, FixedString Name, NttpBounds<T> Bounds>
inline constexpr bool is_nttp<Nttp<T, Name, Bounds>> = true;

template <FixedString Name, class Owner, class T>
struct Field {
    using owner = Owner;
    using type = T;
    static constexpr std::string_view name = Name.view();
};

template <FixedString Name, class Owner, class Receiver, class T>
    requires (std::is_same_v<Owner, Receiver> && !std::is_function_v<T>)
auto field(T Receiver::*) -> Field<Name, Owner, T>;

template <class T, FixedString Name, FixedString Header, class... Fields>
struct TypeDeclaration {
    static constexpr bool is_template = false;
    static constexpr auto name = Name.view();
    static constexpr auto header = Header.view();
    static_assert(is_qualified_name(name) || (std::is_arithmetic_v<T> && is_scalar_spelling(name)),
                  "tapeout: use a public C++ type name or alias, without template arguments");
    static_assert(valid_header(header), "tapeout: cpp_header must be relative to an include root");
    static_assert((std::is_same_v<T, typename Fields::owner> && ...), "tapeout: every field belongs to its aggregate");
    using fields = std::tuple<Fields...>;
    using nttp_params = std::tuple<>;
    static constexpr std::tuple<> nttp_values{};
    static constexpr std::array<std::string_view, sizeof...(Fields)> field_names{Fields::name...};
    static_assert([] {
        for (std::size_t i = 0; i < field_names.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (field_names[i] == field_names[j]) {
                    return false;
                }
            }
        }
        return true;
    }(), "tapeout: each field is declared once");
};

template <FixedString Name, FixedString Header, class... Params>
struct TemplateFamilyDeclaration {
    static constexpr auto name = Name.view();
    static constexpr auto header = Header.view();
    static_assert(is_qualified_name(name),
                  "tapeout: use a public C++ template name, without template arguments");
    static_assert(valid_header(header), "tapeout: cpp_header must be relative to an include root");
    static_assert(sizeof...(Params) > 0,
                  "tapeout: TAPEOUT_TEMPLATE requires at least one tapeout::Nttp parameter");
    static_assert((is_nttp<Params> && ...),
                  "tapeout: list template parameters with tapeout::Nttp<T, Name>");
    using nttp_params = std::tuple<Params...>;
    static_assert([] {
        if constexpr ((is_nttp<Params> && ...)) {
            constexpr std::array<std::string_view, sizeof...(Params)> names{Params::name...};
            for (std::size_t i = 0; i < names.size(); ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    if (names[i] == names[j]) {
                        return false;
                    }
                }
            }
        }
        return true;
    }(), "tapeout: NTTP parameter names must be unique within a template");
};

template <class T, FixedString Name, FixedString Header, class ArgsTuple, class... Params>
struct TemplateTypeDeclaration : TemplateFamilyDeclaration<Name, Header, Params...> {
    static constexpr bool is_template = true;
    using fields = std::tuple<>;
    static constexpr std::array<std::string_view, 0> field_names{};
    static_assert([] {
        if constexpr ((is_nttp<Params> && ...)) {
            return std::is_same_v<ArgsTuple, std::tuple<typename Params::type...>>;
        } else {
            return true;
        }
    }(), "tapeout: TAPEOUT_TEMPLATE parameter types must match the template's NTTP parameter list");
};

template <class T>
inline constexpr std::size_t field_count = CppType<T>::field_names.size();

template <std::size_t I, class T>
using field_type = typename std::tuple_element_t<I, typename CppType<T>::fields>::type;

template <class T>
using nttp_params_of = typename CppType<T>::nttp_params;

}  // namespace detail
}  // namespace tapeout

#define TAPEOUT_DETAIL_STRINGIFY(token) #token
#define TAPEOUT_FIELD(Owner, member) \
    decltype(::tapeout::detail::field<TAPEOUT_DETAIL_STRINGIFY(member), Owner>(&Owner::member))
#define TAPEOUT_TYPE(Type, Header, ...) \
    template <> \
    struct tapeout::CppType<Type> \
        : tapeout::detail::TypeDeclaration<Type, TAPEOUT_DETAIL_STRINGIFY(Type), Header __VA_OPT__(,) __VA_ARGS__> {}
#define TAPEOUT_TEMPLATE(Template, Header, ...) \
    template <> \
    struct tapeout::CppTemplate<Template> \
        : tapeout::detail::TemplateFamilyDeclaration< \
              TAPEOUT_DETAIL_STRINGIFY(Template), Header __VA_OPT__(,) __VA_ARGS__> { \
        template <auto... TapeoutArgs> \
        using instantiate = Template<TapeoutArgs...>; \
    }; \
    template <auto... TapeoutArgs> \
    struct tapeout::CppType<Template<TapeoutArgs...>> \
        : tapeout::detail::TemplateTypeDeclaration< \
              Template<TapeoutArgs...>, \
              TAPEOUT_DETAIL_STRINGIFY(Template), \
              Header, \
              ::std::tuple<::std::remove_cv_t<decltype(TapeoutArgs)>...> \
              __VA_OPT__(,) __VA_ARGS__> { \
        template <auto... _ToArgs> \
        using rebind = Template<_ToArgs...>; \
        static constexpr auto nttp_values = ::std::tuple{TapeoutArgs...}; \
    }

TAPEOUT_TYPE(double, "tapeout/value.hpp");
TAPEOUT_TYPE(float, "tapeout/value.hpp");
