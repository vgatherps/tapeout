#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <tapeout/detail/param_scalar.hpp>
#include <tapeout/name.hpp>

namespace tapeout::detail {

class Parameter {
public:
    Parameter(const nlohmann::json& value, std::string path) : value_(value), path_(std::move(path)) {}

    Parameter field(const char* name) const {
        auto it = value_.find(name);
        if (it == value_.end()) fail(std::string("missing field ") + name);
        return {*it, path_ + "." + name};
    }

    template <class T, FixedString Kind>
    T scalar() const {
        static_assert(param_scalar<T>().name == Kind.view(), "tapeout: registry parameter type mismatch");
        if constexpr (std::is_floating_point_v<T>) {
            if (value_ == "NaN") return std::numeric_limits<T>::quiet_NaN();
            if (value_ == "Infinity") return std::numeric_limits<T>::infinity();
            if (value_ == "-Infinity") return -std::numeric_limits<T>::infinity();
            if (!value_.is_number()) fail("expected a number");
            if (std::abs(value_.get<double>()) > std::numeric_limits<T>::max()) fail("number out of range");
        } else if constexpr (std::is_same_v<T, bool>) {
            if (!value_.is_boolean()) fail("expected a boolean");
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (!value_.is_string()) fail("expected a string");
        } else {
            static_assert(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t> ||
                          (std::is_same_v<T, std::size_t> &&
                           sizeof(std::size_t) == sizeof(std::uint64_t)));
            if (!value_.is_number_integer()) fail("expected an integer");
            if (value_.is_number_unsigned()) {
                const auto u = value_.get<std::uint64_t>();
                if (u > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
                    fail("integer out of range");
                return static_cast<T>(u);
            }
            const auto s = value_.get<std::int64_t>();
            if (std::is_unsigned_v<T> && s < 0) fail("expected an unsigned integer");
            return static_cast<T>(s);
        }
        return value_.get<T>();
    }

private:
    [[noreturn]] void fail(const std::string& reason) const {
        throw std::invalid_argument(path_ + ": " + reason);
    }

    const nlohmann::json& value_;
    std::string path_;
};

class Parameters {
    using Json = nlohmann::json;
    using Id = std::uint64_t;

public:
    using Name = std::pair<std::string_view, Id>;

    Parameters(const char* data, std::size_t size, std::span<const Name> names) {
        if (!data || std::string_view(data, size).find('\0') != std::string_view::npos)
            throw std::invalid_argument("invalid parameter JSON");
        // A normal JSON object parse silently replaces earlier fields with the same name.
        std::vector<std::set<std::string>> keys;
        records_ = Json::parse(data, data + size, [&](int, Json::parse_event_t event, Json& token) {
            using Event = Json::parse_event_t;
            if (event == Event::object_start) keys.emplace_back();
            if (event == Event::object_end) keys.pop_back();
            if (event == Event::key && !keys.back().insert(token.get<std::string>()).second)
                throw std::invalid_argument("duplicate parameter field: " + token.get<std::string>());
            return true;
        });
        if (!records_.is_array()) throw std::invalid_argument("expected parameter array");
        for (const auto& record : records_) {
            if (record.size() != 2 || !record.contains("value"))
                throw std::invalid_argument("expected one parameter selector and value");
            Id id;
            if (record.contains("node_id")) {
                id = Parameter(record.at("node_id"), "node_id").scalar<Id, "u64">();
            } else if (record.contains("unique_name")) {
                const auto& label = record.at("unique_name");
                if (!label.is_string()) throw std::invalid_argument("unique_name must be a string");
                const auto& name = label.get_ref<const std::string&>();
                auto it = std::ranges::lower_bound(names, name, {}, &Name::first);
                if (it == names.end() || it->first != name)
                    throw std::invalid_argument("unknown parameter name: " + name);
                id = it->second;
            } else {
                throw std::invalid_argument("expected node_id or unique_name");
            }
            if (!values_.emplace(id, &record.at("value")).second)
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
        if (fields && (!value.is_object() || value.size() != fields))
            throw std::invalid_argument(path + ": expected exactly " + std::to_string(fields) + " fields");
        return {value, std::move(path)};
    }

    void finish(std::span<const Id> eliminated) const {
        for (const auto& [id, value] : values_) {
            if (!std::ranges::binary_search(eliminated, id))
                throw std::invalid_argument("unexpected parameter for node " + std::to_string(id));
        }
    }

private:
    Json records_;
    std::map<Id, const Json*> values_;
};

}  // namespace tapeout::detail
