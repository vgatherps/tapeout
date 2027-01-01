#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace tapeout::abi {

struct Port {
    std::string_view name;
    std::string_view type;
    std::string_view cpp_type;
    std::size_t element_size;
    std::size_t element_alignment;
    std::size_t count;  // Zero for a scalar, otherwise the contiguous element count.
    bool is_event;
};

// Handles borrow a live instance. A failed lookup returns an empty handle.
struct Input {
    void* data;
    bool* flag;
    const std::int32_t* pending;
    void* board;
    void (*cleanup)(void*) noexcept;

    void finish_cleanup() const noexcept {
        if (*pending >= 0) cleanup(board);
    }

    void mark() const noexcept {
        finish_cleanup();
        *flag = true;
    }
};

struct View {
    const void* data;
    const bool* fired;  // Null for plain outputs.
};

struct Group {
    std::string_view name;
    void (*run)(void*);
};

struct Descriptor {
    std::string_view name;
    std::size_t board_bytes;
    std::size_t scratch_bytes;
    std::span<const Port> inputs;
    std::span<const Port> outputs;
    std::span<const Group> groups;
    void* (*create)(std::string_view params);
    void (*destroy)(void*) noexcept;
    Input (*input)(void*, std::size_t) noexcept;
    View (*output)(void*, std::size_t) noexcept;
    void (*cleanup)(void*) noexcept;
};

}  // namespace tapeout::abi

extern "C" {
extern const tapeout::abi::Descriptor tapeout_board_v3;
extern const std::span<const tapeout::abi::Descriptor* const> tapeout_boards;
}
