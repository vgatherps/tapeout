#pragma once

#include <tapeout/board.hpp>
#include <tapeout/detail/params.hpp>
#include <nlohmann/json.hpp>
#include <rfl/to_view.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

namespace tapeout::testing {
namespace detail {

using Json = nlohmann::json;
namespace json_dom = tapeout::detail::json_dom;

inline const json_dom::Value& request_field(const json_dom::Object& object, std::string_view name) {
    auto it = object.find(name);
    if (it == object.end()) throw std::invalid_argument("missing field: " + std::string(name));
    return it->second;
}

inline const std::string& request_string(const json_dom::Value& value) {
    if (!value.is_string()) throw std::invalid_argument("expected a string");
    return std::get<std::string>(value.data);
}

struct Adapter {
    std::string_view type;
    void (*set)(Board&, std::string_view, std::size_t, const json_dom::Value&);
    void (*get)(Board&, std::string_view, std::size_t, bool, Json&);
};

int serve(int argc, char** argv, std::span<const Adapter> adapters);

template <class T>
inline constexpr bool is_std_array = false;
template <class T, std::size_t N>
inline constexpr bool is_std_array<std::array<T, N>> = true;

template <class T>
T decode(const json_dom::Value& value) {
    if constexpr (ValueType<T>) {
        if (std::holds_alternative<std::monostate>(value.data)) return Value<T>::invalid();
    }
    if constexpr (std::same_as<T, Unit>) {
        throw std::invalid_argument("expected null for Unit");
    } else if constexpr (std::is_pointer_v<T> || std::ranges::view<T>) {
        throw std::invalid_argument("cannot store a pointer or view into a request");
    } else if constexpr (std::same_as<T, std::string>) {
        return request_string(value);
    } else if constexpr (std::same_as<T, bool>) {
        if (!value.is_bool()) throw std::invalid_argument("expected a boolean");
        return std::get<bool>(value.data);
    } else if constexpr (std::integral<T>) {
        // std::in_range requires a signed or unsigned integer type, not plain char.
        using Integer = std::conditional_t<std::is_signed_v<T>, std::make_signed_t<T>, std::make_unsigned_t<T>>;
        auto checked = [](auto number) {
            if (!std::in_range<Integer>(number)) throw std::invalid_argument("integer out of range");
            return static_cast<T>(number);
        };
        if (const auto* u = std::get_if<std::uint64_t>(&value.data)) return checked(*u);
        if (const auto* i = std::get_if<std::int64_t>(&value.data)) return checked(*i);
        throw std::invalid_argument("expected an integer");
    } else if constexpr (std::same_as<T, double> || std::same_as<T, float>) {
        if (const auto* text = std::get_if<std::string>(&value.data)) {
            if (*text == "inf") return std::numeric_limits<T>::infinity();
            if (*text == "-inf") return -std::numeric_limits<T>::infinity();
            throw std::invalid_argument("expected a number, null, inf or -inf");
        }
        return json_dom::floating_number<T>(value, "value");
    } else if constexpr (is_std_array<T>) {
        T result{};
        const auto* array = std::get_if<json_dom::Array>(&value.data);
        if (!array || array->size() != result.size())
            throw std::invalid_argument("expected an array of length " + std::to_string(result.size()));
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = decode<typename T::value_type>((*array)[i]);
        return result;
    } else if constexpr (std::is_aggregate_v<T>) {
        T result{};
        auto fields = rfl::to_view(result);
        const auto* object = std::get_if<json_dom::Object>(&value.data);
        if (!object || object->size() != fields.size())
            throw std::invalid_argument("expected an object with all fields");
        fields.apply([&](const auto& field) {
            using Member = std::remove_cvref_t<decltype(*field.get())>;
            *field.get() = decode<Member>(request_field(*object, field.name()));
        });
        return result;
    } else {
        // Arbitrary JSON conversions can borrow storage from the per-line request.
        throw std::invalid_argument("unsupported input type");
    }
}

template <class T>
Json encode(const T& value);

template <class T>
Json encode_valid(const T& value) {
    if constexpr (std::same_as<T, Unit>) {
        return nullptr;
    } else if constexpr (is_std_array<T>) {
        Json::array_t result;
        result.reserve(value.size());
        for (const auto& item : value) result.push_back(encode(item));
        return result;
    } else if constexpr (std::is_aggregate_v<T>) {
        Json result = Json::object();
        rfl::to_view(value).apply([&](const auto& field) {
            result[std::string(field.name())] = encode(*field.get());
        });
        return result;
    } else {
        if constexpr (std::same_as<T, double> || std::same_as<T, float>) {
            if (std::isinf(value)) return value > 0 ? "inf" : "-inf";
        }
        if constexpr (std::is_pointer_v<T>) {
            if (!value) return nullptr;
        }
        if constexpr (std::is_convertible_v<T, Json>) return value;
        else throw std::invalid_argument("unsupported output type");
    }
}

template <class T>
Json encode(const T& value) {
    if constexpr (ValueType<T>) {
        if (!Value<T>::is_valid(value)) return nullptr;
    }
    return encode_valid(value);
}

template <ValueType T>
void set(Board& board, std::string_view name, std::size_t count, const json_dom::Value& value) {
    if (count == 0) {
        auto input = board.input<T>(name);
        const T item = decode<T>(value);
        if constexpr (std::same_as<T, Unit>) input.mark();
        else input.set(item);
        return;
    }
    const auto* array = std::get_if<json_dom::Array>(&value.data);
    if (!array || array->size() != count) throw std::invalid_argument("expected an array of buffer length");
    std::vector<T> decoded;
    decoded.reserve(count);
    for (const auto& item : *array) decoded.push_back(decode<T>(item));
    auto input = board.input_buffer<T>(name);
    std::ranges::copy(decoded, input.values().begin());
    input.mark();
}

template <class View>
View payload(Board::EventView<View> event, Json& response) {
    response["fired"] = event.fired();
    return event;
}

template <ValueType T>
void get(Board& board, std::string_view name, std::size_t count, bool event, Json& response) {
    if (count == 0) {
        auto output = event ? payload(board.event<T>(name), response) : board.output<T>(name);
        const T* value = output.valid_ref();
        response["data"] = value ? encode_valid(*value) : Json(nullptr);
        return;
    }
    auto output = event ? payload(board.event_buffer<T>(name), response) : board.output_buffer<T>(name);
    Json::array_t data;
    data.reserve(count);
    for (const T& value : output.values()) data.push_back(encode(value));
    response["data"] = std::move(data);
}

template <ValueType T>
Adapter adapter() {
    Adapter result{typeid(T).name(), nullptr, get<T>};
    if constexpr (std::is_copy_assignable_v<T> && std::is_move_constructible_v<T> &&
                  std::is_default_constructible_v<T>) {
        result.set = set<T>;
    }
    return result;
}

}  // namespace detail

// Include the same value definitions as the board. Reflection reads the whole aggregate.
template <ValueType... Extra>
int server(int argc, char** argv) {
    static const detail::Adapter adapters[]{detail::adapter<double>(), detail::adapter<float>(),
                                            detail::adapter<Unit>(), detail::adapter<Extra>()...};
    return detail::serve(argc, argv, adapters);
}

}  // namespace tapeout::testing
