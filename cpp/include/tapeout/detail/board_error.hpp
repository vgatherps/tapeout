#pragma once

#include <cstdlib>
#include <cstring>
#include <exception>

namespace tapeout::detail {

inline char board_out_of_memory[] = "out of memory";

inline void free_board_error(char* message) noexcept {
    if (message != board_out_of_memory) std::free(message);
}

// Copy what() while the exception is alive, before returning to the host's C++ runtime.
[[gnu::cold]] inline char* board_error() noexcept {
    auto copy = [](const char* message) {
        const auto size = std::strlen(message) + 1;
        auto* buffer = static_cast<char*>(std::malloc(size));
        if (!buffer) return board_out_of_memory;
        std::memcpy(buffer, message, size);
        return buffer;
    };
    try {
        throw;
    } catch (const std::exception& error) {
        return copy(error.what());
    } catch (...) {
        return copy("unknown C++ exception");
    }
}

}  // namespace tapeout::detail
