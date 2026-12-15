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

namespace detail {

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
    static constexpr auto name = Name.view();
    static constexpr auto header = Header.view();
    static_assert(is_qualified_name(name) || (std::is_arithmetic_v<T> && is_scalar_spelling(name)),
                  "tapeout: use a public C++ type name or alias, without template arguments");
    static_assert(valid_header(header), "tapeout: cpp_header must be relative to an include root");
    static_assert((std::is_same_v<T, typename Fields::owner> && ...), "tapeout: every field belongs to its aggregate");
    using fields = std::tuple<Fields...>;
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

template <class T>
inline constexpr std::size_t field_count = CppType<T>::field_names.size();

template <std::size_t I, class T>
using field_type = typename std::tuple_element_t<I, typename CppType<T>::fields>::type;

}  // namespace detail
}  // namespace tapeout

#define TAPEOUT_DETAIL_STRINGIFY(token) #token
#define TAPEOUT_FIELD(Owner, member) \
    decltype(::tapeout::detail::field<TAPEOUT_DETAIL_STRINGIFY(member), Owner>(&Owner::member))
#define TAPEOUT_TYPE(Type, Header, ...) \
    template <> \
    struct tapeout::CppType<Type> \
        : tapeout::detail::TypeDeclaration<Type, TAPEOUT_DETAIL_STRINGIFY(Type), Header __VA_OPT__(,) __VA_ARGS__> {}

TAPEOUT_TYPE(double, "tapeout/value.hpp");
TAPEOUT_TYPE(float, "tapeout/value.hpp");
