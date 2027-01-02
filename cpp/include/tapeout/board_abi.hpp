#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

namespace tapeout::abi {

struct String {
    const char* data;
    std::size_t size;

    static constexpr String from(std::string_view text) noexcept { return {text.data(), text.size()}; }
    constexpr operator std::string_view() const noexcept { return {data, size}; }
    constexpr bool operator==(std::string_view other) const noexcept { return std::string_view(*this) == other; }
    constexpr bool operator==(String other) const noexcept { return *this == std::string_view(other); }
};

template <class T>
struct Array {
    const T* data;
    std::size_t size;

    constexpr const T* begin() const noexcept { return data; }
    constexpr const T* end() const noexcept { return data + size; }
    constexpr const T& operator[](std::size_t i) const noexcept { return data[i]; }
    constexpr operator std::span<const T>() const noexcept { return {data, size}; }
};

struct Port {
    String name;
    String type;
    String cpp_type;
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
    String name;
};

struct GroupHandle {
    void* target;
    // Returns null on success. Release an error message with the descriptor's free_error.
    char* (*run)(void* target) noexcept;
};

struct Descriptor {
    String name;
    std::size_t board_bytes;
    std::size_t scratch_bytes;
    Array<Port> inputs;
    Array<Port> outputs;
    Array<Group> groups;
    // On failure create returns null. If error isn't null, it receives the message.
    void* (*create)(const char* params, std::size_t size, char** error) noexcept;
    // Release messages from create and GroupHandle::run before unloading the board.
    void (*free_error)(char*) noexcept;
    void (*destroy)(void*) noexcept;
    Input (*input)(void*, std::size_t) noexcept;
    View (*output)(void*, std::size_t) noexcept;
    GroupHandle (*group)(void*, std::size_t) noexcept;
    void (*cleanup)(void*) noexcept;
};

// The returned instance owns its descriptor. Release both through Descriptor::destroy.
struct Interpreter {
    // Both output pointers must be non-null. Release creation errors before unloading the library.
    void* (*create)(String plan, String params, const Descriptor** descriptor, char** error) noexcept;
    void (*free_error)(char*) noexcept;
};

// These checks rule out owning strings and virtual functions. They don't prove
// that two standard libraries lay out a type such as std::string_view alike.
static_assert(std::is_standard_layout_v<Interpreter> && std::is_trivially_copyable_v<Interpreter>);
static_assert(std::is_standard_layout_v<Port> && std::is_trivially_copyable_v<Port>);
static_assert(std::is_standard_layout_v<Input> && std::is_trivially_copyable_v<Input>);
static_assert(std::is_standard_layout_v<View> && std::is_trivially_copyable_v<View>);
static_assert(std::is_standard_layout_v<Group> && std::is_trivially_copyable_v<Group>);
static_assert(std::is_standard_layout_v<GroupHandle> && std::is_trivially_copyable_v<GroupHandle>);
static_assert(std::is_standard_layout_v<Descriptor> && std::is_trivially_copyable_v<Descriptor>);
static_assert(std::is_standard_layout_v<Array<const Descriptor*>> &&
              std::is_trivially_copyable_v<Array<const Descriptor*>>);

}  // namespace tapeout::abi

// All three symbols expose Descriptor. Change their versions together.
extern "C" {
extern const tapeout::abi::Descriptor tapeout_board_v4;
extern const tapeout::abi::Interpreter tapeout_interpreter_v4;
extern const tapeout::abi::Array<const tapeout::abi::Descriptor*> tapeout_boards_v4;
}
