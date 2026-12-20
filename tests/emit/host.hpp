#pragma once

#include <tapeout/board_abi.hpp>

#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

inline const tapeout::abi::Descriptor& lookup(std::string_view name) {
    for (const auto* desc : tapeout_boards) {
        if (desc->name == name) return *desc;
    }
    std::abort();
}

inline std::size_t find_name(auto table, std::string_view name) {
    for (std::size_t i = 0; i < table.size(); ++i) {
        if (table[i].name == name) return i;
    }
    std::abort();
}

inline void expect_runtime_error(auto&& call, std::string_view message) {
    try {
        call();
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(error.what() == message);
    }
}

struct Host {
    const tapeout::abi::Descriptor& api;
    void* board;

    explicit Host(const tapeout::abi::Descriptor& desc, std::string_view params = "[]")
        : api(desc), board(api.create(params)) {}
    Host(const Host&) = delete;
    ~Host() { api.destroy(board); }

    tapeout::abi::Input input(std::string_view name) const {
        return api.input(board, find_name(api.inputs, name));
    }
    tapeout::abi::View output(std::string_view name) const {
        return api.output(board, find_name(api.outputs, name));
    }
    const tapeout::abi::Group& group(std::string_view name) const {
        return api.groups[find_name(api.groups, name)];
    }
    void run(std::string_view name = "all") const {
        group(name).run(board);
    }
};

inline double value(tapeout::abi::View view) {
    return *static_cast<const double*>(view.data);
}
