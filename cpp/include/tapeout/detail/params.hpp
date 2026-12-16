#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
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
#include <tapeout/name.hpp>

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
    bool is_float() const noexcept { return std::holds_alternative<double>(data); }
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
            throw std::invalid_argument("duplicate parameter field: " + val);
        }
        pending_key_ = std::move(val);
        has_pending_key_ = true;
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
        has_pending_key_ = false;
        auto [it, _] = obj.emplace(std::move(pending_key_), std::move(v));
        return &it->second;
    }

    bool push(Value v) {
        (void)push_container(std::move(v));
        return true;
    }

    std::vector<Value*> stack_{};
    std::string pending_key_{};
    bool has_pending_key_ = false;
};

}  // namespace json_dom

class Parameter {
public:
    Parameter(const json_dom::Value& value, std::string path) : value_(value), path_(std::move(path)) {}

    Parameter field(const char* name) const {
        const auto& obj = std::get<json_dom::Object>(value_.data);
        auto it = obj.find(name);
        if (it == obj.end()) fail(std::string("missing field ") + name);
        return {it->second, path_ + "." + name};
    }

    template <class T, FixedString Kind>
    T scalar() const {
        static_assert(param_scalar<T>().name == Kind.view(), "tapeout: registry parameter type mismatch");
        if constexpr (std::is_floating_point_v<T>) {
            if (value_.is_string()) {
                const auto& s = std::get<std::string>(value_.data);
                if (s == "NaN") return std::numeric_limits<T>::quiet_NaN();
                if (s == "Infinity") return std::numeric_limits<T>::infinity();
                if (s == "-Infinity") return -std::numeric_limits<T>::infinity();
                fail("expected a number");
            }
            if (value_.is_u64()) {
                const std::uint64_t mag = std::get<std::uint64_t>(value_.data);
                if (mag != 0 && std::bit_width(mag) - std::countr_zero(mag) > std::numeric_limits<T>::digits) {
                    fail(std::to_string(mag) + " cannot be represented exactly as " + std::string(Kind.view()));
                }
                return static_cast<T>(mag);
            }
            if (value_.is_i64()) {
                const std::int64_t s = std::get<std::int64_t>(value_.data);
                const std::uint64_t mag = s < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(s)
                                                : static_cast<std::uint64_t>(s);
                if (mag != 0 && std::bit_width(mag) - std::countr_zero(mag) > std::numeric_limits<T>::digits) {
                    fail(std::to_string(s) + " cannot be represented exactly as " + std::string(Kind.view()));
                }
                return static_cast<T>(s);
            }
            if (value_.is_bigint()) {
                const auto& bi = std::get<json_dom::BigInt>(value_.data);
                if (!std::isfinite(bi.approx) || std::abs(bi.approx) > std::numeric_limits<T>::max()) {
                    fail("number out of range");
                }
                if (!json_dom::decimal_integer_exact_in_float<T>(bi.raw)) {
                    fail(bi.raw + " cannot be represented exactly as " + std::string(Kind.view()));
                }
                return static_cast<T>(bi.approx);
            }
            if (value_.is_float()) {
                const double d = std::get<double>(value_.data);
                if (std::abs(d) > std::numeric_limits<T>::max()) fail("number out of range");
                return static_cast<T>(d);
            }
            fail("expected a number");
        } else if constexpr (std::is_same_v<T, bool>) {
            if (!value_.is_bool()) fail("expected a boolean");
            return std::get<bool>(value_.data);
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (!value_.is_string()) fail("expected a string");
            return std::get<std::string>(value_.data);
        } else {
            static_assert(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t> ||
                          (std::is_same_v<T, std::size_t> &&
                           sizeof(std::size_t) == sizeof(std::uint64_t)));
            if (value_.is_bigint()) fail("integer out of range");
            if (value_.is_u64()) {
                const std::uint64_t u = std::get<std::uint64_t>(value_.data);
                if (u > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
                    fail("integer out of range");
                return static_cast<T>(u);
            }
            if (value_.is_i64()) {
                const std::int64_t s = std::get<std::int64_t>(value_.data);
                if (std::is_unsigned_v<T> && s < 0) fail("expected an unsigned integer");
                return static_cast<T>(s);
            }
            fail("expected an integer");
        }
    }

private:
    [[noreturn]] void fail(const std::string& reason) const {
        throw std::invalid_argument(path_ + ": " + reason);
    }

    const json_dom::Value& value_;
    std::string path_;
};

class Parameters {
    using Id = std::uint64_t;

public:
    using Name = std::pair<std::string_view, Id>;

    Parameters(const char* data, std::size_t size, std::span<const Name> names) {
        if (!data || std::string_view(data, size).find('\0') != std::string_view::npos)
            throw std::invalid_argument("invalid parameter JSON");
        json_dom::SaxBuilder builder;
        if (!nlohmann::json::sax_parse(data, data + size, &builder) || !builder.has_root)
            throw std::invalid_argument("invalid parameter JSON");
        records_ = std::move(builder.root);
        if (!records_.is_array()) throw std::invalid_argument("expected parameter array");
        for (const auto& record_val : std::get<json_dom::Array>(records_.data)) {
            if (!record_val.is_object())
                throw std::invalid_argument("expected one parameter selector and value");
            const auto& record = std::get<json_dom::Object>(record_val.data);
            auto val_it = record.find("value");
            if (record.size() != 2 || val_it == record.end())
                throw std::invalid_argument("expected one parameter selector and value");
            Id id;
            if (auto id_it = record.find("node_id"); id_it != record.end()) {
                id = Parameter(id_it->second, "node_id").scalar<Id, "u64">();
            } else if (auto name_it = record.find("unique_name"); name_it != record.end()) {
                if (!name_it->second.is_string())
                    throw std::invalid_argument("unique_name must be a string");
                const auto& name = std::get<std::string>(name_it->second.data);
                auto it = std::ranges::lower_bound(names, name, {}, &Name::first);
                if (it == names.end() || it->first != name)
                    throw std::invalid_argument("unknown parameter name: " + name);
                id = it->second;
            } else {
                throw std::invalid_argument("expected node_id or unique_name");
            }
            if (!values_.emplace(id, &val_it->second).second)
                throw std::invalid_argument("duplicate parameter for node " + std::to_string(id));
        }
    }
    Parameters(const Parameters&) = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&) = delete;
    Parameters& operator=(Parameters&&) = delete;

    Parameter take(Id id, std::size_t fields = 0) {
        auto it = values_.find(id);
        auto path = "node " + std::to_string(id);
        if (it == values_.end()) throw std::invalid_argument("missing parameter for " + path);
        const auto& value = *it->second;
        values_.erase(it);
        if (fields) {
            if (!value.is_object() || std::get<json_dom::Object>(value.data).size() != fields)
                throw std::invalid_argument(path + ": expected exactly " + std::to_string(fields) + " fields");
        }
        return {value, std::move(path)};
    }

    void finish(std::span<const Id> eliminated) const {
        for (const auto& [id, value] : values_) {
            if (!std::ranges::binary_search(eliminated, id))
                throw std::invalid_argument("unexpected parameter for node " + std::to_string(id));
        }
    }

private:
    json_dom::Value records_;
    std::map<Id, const json_dom::Value*> values_;
};

}  // namespace tapeout::detail
