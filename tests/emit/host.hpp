#pragma once

#include <tapeout/board.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string_view>

inline bool named(tapeout_name actual, std::string_view expected) {
    return std::string_view(actual.data, actual.size) == expected;
}

inline const tapeout_descriptor& lookup(std::string_view name) {
    for (size_t i = 0; i < tapeout_board_count; ++i) {
        if (named(tapeout_boards[i]->name, name)) return *tapeout_boards[i];
    }
    std::abort();
}

inline size_t find_name(const auto* table, size_t count, std::string_view name) {
    for (size_t i = 0; i < count; ++i) {
        if (named(table[i].name, name)) return i;
    }
    std::abort();
}

struct Host {
    const tapeout_descriptor& api;
    void* board;

    explicit Host(const tapeout_descriptor& desc, std::string_view params = "[]") : api(desc) {
        tapeout_error error{};
        board = api.create(params.data(), params.size(), &error);
        if (!board) {
            std::fprintf(stderr, "%s\n", error.message);
            std::abort();
        }
    }
    Host(const Host&) = delete;
    ~Host() { api.destroy(board); }

    tapeout_input input(std::string_view name) const {
        return api.input(board, find_name(api.inputs, api.input_count, name));
    }
    tapeout_view output(std::string_view name) const {
        return api.output(board, find_name(api.outputs, api.output_count, name));
    }
    const tapeout_group& group(std::string_view name) const {
        return api.groups[find_name(api.groups, api.group_count, name)];
    }
    void run(std::string_view name = "all") const {
        assert(group(name).run(board, nullptr));
    }
};

inline double value(tapeout_view view) {
    return *static_cast<const double*>(view.data);
}
