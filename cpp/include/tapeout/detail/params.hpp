#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>
#include <tapeout/detail/param_scalar.hpp>

namespace tapeout::detail {

namespace json_dom {

struct BigInt {
    double approx;
    std::string raw;
};

struct Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value, std::less<>>;

struct Value {
    using Storage = std::variant<std::monostate, bool, std::int64_t, std::uint64_t, BigInt, double,
                                 std::string, Array, Object>;
    Storage data{};

    bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
    bool is_i64() const noexcept { return std::holds_alternative<std::int64_t>(data); }
    bool is_u64() const noexcept { return std::holds_alternative<std::uint64_t>(data); }
    bool is_bigint() const noexcept { return std::holds_alternative<BigInt>(data); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data); }
};

inline bool is_raw_integer_token(std::string_view raw) noexcept {
    if (raw.empty()) return false;
    std::size_t pos = raw[0] == '-' ? 1 : 0;
    if (pos == raw.size()) return false;
    for (; pos < raw.size(); ++pos) {
        if (raw[pos] < '0' || raw[pos] > '9') return false;
    }
    return true;
}

// Check whether an arbitrary-length base-10 integer lexeme is exactly representable in IEEE-754 T.
template <class T>
inline bool decimal_integer_exact_in_float(std::string_view raw) {
    static_assert(std::is_floating_point_v<T>);
    std::size_t pos = raw[0] == '-' ? 1 : 0;
    while (pos < raw.size() && raw[pos] == '0') ++pos;
    if (pos == raw.size()) return true;  // zero
    const std::string_view digits_sv = raw.substr(pos);
    // Max finite IEEE-754 double is < 1.8e308 (309 digits); reject anything larger immediately.
    constexpr std::size_t max_decimal_digits = std::numeric_limits<T>::max_exponent10 + 2;
    if (digits_sv.size() > max_decimal_digits) return false;

    std::vector<unsigned char> digits;
    digits.reserve(digits_sv.size());
    for (char c : digits_sv) digits.push_back(static_cast<unsigned char>(c - '0'));

    std::size_t total_bits = 0;
    std::size_t first_one = std::numeric_limits<std::size_t>::max();
    constexpr std::size_t max_exp = static_cast<std::size_t>(std::numeric_limits<T>::max_exponent);
    constexpr std::size_t precision = static_cast<std::size_t>(std::numeric_limits<T>::digits);

    std::size_t start = 0;
    while (start < digits.size()) {
        unsigned int rem = 0;
        for (std::size_t i = start; i < digits.size(); ++i) {
            const unsigned int cur = rem * 10U + digits[i];
            digits[i] = static_cast<unsigned char>(cur / 2U);
            rem = cur % 2U;
        }
        while (start < digits.size() && digits[start] == 0) ++start;
        if (rem != 0 && first_one == std::numeric_limits<std::size_t>::max()) {
            first_one = total_bits;
        }
        ++total_bits;
        if (total_bits > max_exp) return false;
    }
    return (total_bits - first_one) <= precision;
}

class SaxBuilder : public nlohmann::json::json_sax_t {
public:
    explicit SaxBuilder(std::string_view context) : context_(context) {}

    Value root{};
    bool has_root = false;

    bool null() override { return push(Value{std::monostate{}}); }
    bool boolean(bool val) override { return push(Value{val}); }
    bool number_integer(number_integer_t val) override { return push(Value{static_cast<std::int64_t>(val)}); }
    bool number_unsigned(number_unsigned_t val) override { return push(Value{static_cast<std::uint64_t>(val)}); }

    bool number_float(number_float_t val, const string_t& s) override {
        if (is_raw_integer_token(s)) {
            return push(Value{BigInt{static_cast<double>(val), s}});
        }
        return push(Value{static_cast<double>(val)});
    }

    bool string(string_t& val) override { return push(Value{std::move(val)}); }
    bool binary(binary_t&) override { throw std::invalid_argument("unexpected binary JSON token"); }

    bool start_object(std::size_t) override {
        Value* slot = push_container(Value{Object{}});
        stack_.push_back(slot);
        return true;
    }

    bool key(string_t& val) override {
        auto& obj = std::get<Object>(stack_.back()->data);
        if (obj.contains(val)) {
            throw std::invalid_argument("duplicate " + std::string(context_) + " field: " + val);
        }
        pending_key_ = std::move(val);
        return true;
    }

    bool end_object() override {
        stack_.pop_back();
        return true;
    }

    bool start_array(std::size_t) override {
        Value* slot = push_container(Value{Array{}});
        stack_.push_back(slot);
        return true;
    }

    bool end_array() override {
        stack_.pop_back();
        return true;
    }

    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception& ex) override {
        throw std::invalid_argument(ex.what());
    }

private:
    Value* push_container(Value v) {
        if (stack_.empty()) {
            root = std::move(v);
            has_root = true;
            return &root;
        }
        Value* parent = stack_.back();
        if (parent->is_array()) {
            auto& arr = std::get<Array>(parent->data);
            arr.push_back(std::move(v));
            return &arr.back();
        }
        auto& obj = std::get<Object>(parent->data);
        auto [it, _] = obj.emplace(std::move(pending_key_), std::move(v));
        return &it->second;
    }

    bool push(Value v) {
        (void)push_container(std::move(v));
        return true;
    }

    std::string_view context_;
    std::vector<Value*> stack_{};
    std::string pending_key_{};
};

inline Value parse(const char* data, std::size_t size, std::string_view context) {
    SaxBuilder builder(context);
    if (!data || std::string_view(data, size).find('\0') != std::string_view::npos ||
        !nlohmann::json::sax_parse(data, data + size, &builder) || !builder.has_root)
        throw std::invalid_argument("invalid " + std::string(context) + " JSON");
    return std::move(builder.root);
}

// The parameter and stdio protocols handle their own non-finite spellings.
template <class T>
T floating_number(const Value& value, std::string_view path) {
    static_assert(std::is_floating_point_v<T>);
    auto error = [&](const std::string& reason) {
        return std::invalid_argument(std::string(path) + ": " + reason);
    };
    auto inexact = [&](const std::string& token) {
        return error(token + " cannot be represented exactly as " + std::string(param_scalar<T>().name));
    };
    auto integer = [&](auto number) {
        auto mag = static_cast<std::uint64_t>(number);
        if constexpr (std::is_signed_v<decltype(number)>) {
            if (number < 0) mag = std::uint64_t{0} - mag;
        }
        if (mag != 0 && std::bit_width(mag) - std::countr_zero(mag) > std::numeric_limits<T>::digits)
            throw inexact(std::to_string(number));
        return static_cast<T>(number);
    };
    if (const auto* u = std::get_if<std::uint64_t>(&value.data)) return integer(*u);
    if (const auto* i = std::get_if<std::int64_t>(&value.data)) return integer(*i);
    if (const auto* bi = std::get_if<BigInt>(&value.data)) {
        if (!std::isfinite(bi->approx) || std::abs(bi->approx) > std::numeric_limits<T>::max())
            throw error("number out of range");
        if (!decimal_integer_exact_in_float<T>(bi->raw)) throw inexact(bi->raw);
        return static_cast<T>(bi->approx);
    }
    if (const auto* d = std::get_if<double>(&value.data)) {
        if (std::abs(*d) > std::numeric_limits<T>::max()) throw error("number out of range");
        return static_cast<T>(*d);
    }
    throw error("expected a number");
}

}  // namespace json_dom

template <class T>
struct ParamReader {
    static T read(const json_dom::Value& value, const std::string& path) {
        auto error = [&](const char* reason) { return std::invalid_argument(path + ": " + reason); };
        if constexpr (std::is_floating_point_v<T>) {
            if (value.is_string()) {
                const auto& s = std::get<std::string>(value.data);
                if (s == "NaN") return std::numeric_limits<T>::quiet_NaN();
                if (s == "Infinity") return std::numeric_limits<T>::infinity();
                if (s == "-Infinity") return -std::numeric_limits<T>::infinity();
                throw error("expected a number");
            }
            return json_dom::floating_number<T>(value, path);
        } else if constexpr (std::is_same_v<T, bool>) {
            if (!value.is_bool()) throw error("expected a boolean");
            return std::get<bool>(value.data);
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (!value.is_string()) throw error("expected a string");
            return std::get<std::string>(value.data);
        } else {
            static_assert(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t> ||
                          (std::is_same_v<T, std::size_t> &&
                           sizeof(std::size_t) == sizeof(std::uint64_t)));
            if (value.is_bigint()) throw error("integer out of range");
            if (value.is_u64()) {
                const std::uint64_t u = std::get<std::uint64_t>(value.data);
                if (u > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
                    throw error("integer out of range");
                return static_cast<T>(u);
            }
            if (value.is_i64()) {
                const std::int64_t s = std::get<std::int64_t>(value.data);
                if (std::is_unsigned_v<T> && s < 0) throw error("expected an unsigned integer");
                return static_cast<T>(s);
            }
            throw error("expected an integer");
        }
    }
};

template <class T>
struct ParamReader<std::optional<T>> {
    static std::optional<T> read(const json_dom::Value& value, const std::string& path) {
        if (std::holds_alternative<std::monostate>(value.data)) return std::nullopt;
        return ParamReader<T>::read(value, path);
    }
};

inline const json_dom::Array& param_array(const json_dom::Value& value, const std::string& path) {
    if (!value.is_array()) throw std::invalid_argument(path + ": expected an array");
    return std::get<json_dom::Array>(value.data);
}

template <class T>
T param_item(const json_dom::Array& array, std::size_t i, const std::string& path) {
    return ParamReader<T>::read(array[i], path + "[" + std::to_string(i) + "]");
}

template <class T>
struct ParamReader<std::vector<T>> {
    static std::vector<T> read(const json_dom::Value& value, const std::string& path) {
        const auto& array = param_array(value, path);
        std::vector<T> result;
        result.reserve(array.size());
        for (std::size_t i = 0; i < array.size(); ++i) result.push_back(param_item<T>(array, i, path));
        return result;
    }
};

template <class T, std::size_t N>
struct ParamReader<std::array<T, N>> {
    static std::array<T, N> read(const json_dom::Value& value, const std::string& path) {
        const auto& array = param_array(value, path);
        if (array.size() != N) {
            throw std::invalid_argument(path + ": expected " + std::to_string(N) + " elements, got " +
                                        std::to_string(array.size()));
        }
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<T, N>{param_item<T>(array, I, path)...};
        }(std::make_index_sequence<N>{});
    }
};

template <class T>
std::vector<T> read_rows(const json_dom::Array& rows, std::size_t cols, const std::string& path) {
    for (std::size_t r = 1; r < rows.size(); ++r) {
        const auto row_path = path + "[" + std::to_string(r) + "]";
        const auto& row = param_array(rows[r], row_path);
        if (row.size() != cols)
            throw std::invalid_argument(row_path + ": expected " + std::to_string(cols) +
                                        " values like row 0, got " + std::to_string(row.size()));
    }
    // Append in column order so even struct elements need no default constructor.
    std::vector<T> result;
    result.reserve(rows.size() * cols);
    for (std::size_t c = 0; c < cols; ++c) {
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const auto& row = std::get<json_dom::Array>(rows[r].data);
            result.push_back(param_item<T>(row, c, path + "[" + std::to_string(r) + "]"));
        }
    }
    return result;
}

template <class T>
struct ParamReader<ParamMatrix<T>> {
    static ParamMatrix<T> read(const json_dom::Value& value, const std::string& path) {
        const auto& rows = param_array(value, path);
        const auto cols = rows.empty() ? 0 : param_array(rows.front(), path + "[0]").size();
        return {rows.size(), cols, read_rows<T>(rows, cols, path)};
    }
};

class ParamFields {
public:
    ParamFields(const json_dom::Value& value, const std::string& path, std::initializer_list<std::string_view> names)
        : object_(std::get_if<json_dom::Object>(&value.data)), path_(path) {
        if (!object_) throw std::invalid_argument(path + ": expected an object");
        for (const auto& [key, _] : *object_) {
            if (std::ranges::find(names, key) == names.end())
                throw std::invalid_argument(path + ": unknown field " + key);
        }
    }

    template <class T>
    T field(const char* name) const {
        auto it = object_->find(name);
        if (it == object_->end()) {
            if constexpr (param_kind<T> == ParamKind::optional) return std::nullopt;
            throw std::invalid_argument(path_ + ": missing field " + name);
        }
        return ParamReader<T>::read(it->second, path_ + "." + name);
    }

private:
    const json_dom::Object* object_;
    const std::string& path_;
};

class Parameters {
    using Id = std::uint64_t;

    struct Record {
        const json_dom::Value& value;
        bool per_element;
        std::string path;
    };

public:
    using Name = std::pair<std::string_view, Id>;

    Parameters(const char* data, std::size_t size, std::span<const Name> names)
        : records_(json_dom::parse(data, size, "parameter")), names_(names) {
        if (!records_.is_array()) throw std::invalid_argument("expected parameter array");
        for (const auto& record_val : std::get<json_dom::Array>(records_.data)) {
            constexpr auto error = "expected one parameter selector and value or values";
            if (!record_val.is_object()) throw std::invalid_argument(error);
            const auto& record = std::get<json_dom::Object>(record_val.data);
            auto val_it = record.find("value");
            const bool per_element = val_it == record.end();
            if (per_element) val_it = record.find("values");
            if (record.size() != 2 || val_it == record.end()) throw std::invalid_argument(error);
            Id id;
            std::string path;
            if (auto id_it = record.find("node_id"); id_it != record.end()) {
                id = ParamReader<Id>::read(id_it->second, "node_id");
                path = "node " + std::to_string(id);
            } else if (auto name_it = record.find("unique_name"); name_it != record.end()) {
                if (!name_it->second.is_string())
                    throw std::invalid_argument("unique_name must be a string");
                const auto& name = std::get<std::string>(name_it->second.data);
                auto it = std::ranges::lower_bound(names, name, {}, &Name::first);
                if (it == names.end() || it->first != name)
                    throw std::invalid_argument("unknown parameter name: " + name);
                id = it->second;
                path = name;
            } else {
                throw std::invalid_argument(error);
            }
            if (!values_.emplace(id, Record{val_it->second, per_element, std::move(path)}).second)
                throw std::invalid_argument("duplicate parameter for node " + std::to_string(id));
        }
    }
    Parameters(const Parameters&) = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&) = delete;
    Parameters& operator=(Parameters&&) = delete;

    bool per_element(Id id) const {
        auto it = values_.find(id);
        return it != values_.end() && it->second.per_element;
    }

    template <class T>
    T take(Id id) {
        auto [value, per_element, path] = pop(id);
        if (per_element) throw std::invalid_argument(path + ": per-element values need a mapped node");
        return ParamReader<T>::read(value, path);
    }

    template <class T>
    std::vector<T> take_mapped(Id id, std::size_t rows, std::size_t cols = 0) {
        auto [value, per_element, path] = pop(id);
        if (!per_element) {
            std::vector<T> shared;
            shared.push_back(ParamReader<T>::read(value, path));
            return shared;
        }

        // Mapped extents are positive. Zero columns denotes a vector.
        const auto& items = param_array(value, path);
        if (items.size() != rows) {
            throw std::invalid_argument(path + ": expected " + std::to_string(rows) +
                                        (cols ? " rows, got " : " per-element values, got ") +
                                        std::to_string(items.size()));
        }
        if (!cols) return ParamReader<std::vector<T>>::read(value, path);
        const auto width = param_array(items.front(), path + "[0]").size();
        if (width != cols)
            throw std::invalid_argument(path + "[0]: expected " + std::to_string(cols) +
                                        " per-element values, got " + std::to_string(width));
        return read_rows<T>(items, cols, path);
    }

    void finish(std::span<const Id> eliminated) const {
        for (const auto& [id, value] : values_) {
            if (!std::ranges::binary_search(eliminated, id))
                throw std::invalid_argument("unexpected parameter for node " + std::to_string(id));
        }
    }

private:
    Record pop(Id id) {
        auto entry = values_.extract(id);
        if (entry.empty()) {
            const auto node = "node " + std::to_string(id);
            const auto it = std::ranges::find(names_, id, &Name::second);
            if (it == names_.end()) throw std::invalid_argument("missing parameter for " + node);
            throw std::invalid_argument("missing parameter \"" + std::string(it->first) + "\" (" + node + ")");
        }
        return std::move(entry.mapped());
    }

    json_dom::Value records_;
    std::span<const Name> names_;
    std::map<Id, Record> values_;
};

}  // namespace tapeout::detail
