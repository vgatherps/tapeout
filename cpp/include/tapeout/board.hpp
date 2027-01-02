#pragma once

#include <tapeout/board_abi.hpp>
#include <tapeout/value.hpp>

#include <concepts>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <typeinfo>

namespace tapeout {

// Handles and spans borrow the instance. Port values must have the same layout on both sides;
// matching names, sizes and alignments do not guarantee identical layouts.
class Board {
public:
    static Board load(const std::filesystem::path& path, std::string_view params = "[]");
    static Board load(const char* path, std::string_view params = "[]") {
        return load(std::filesystem::path(path ? path : ""), params);
    }
    static Board load(std::nullptr_t, std::string_view = "[]") = delete;
    static Board interpret(const std::filesystem::path& library, std::string_view plan,
                           std::string_view params = "[]");

    // Only a caller of linked() needs the generated catalog symbols.
    static Board linked(std::string_view name, std::string_view params = "[]") {
        return from_catalog(tapeout_boards_v4, name, params);
    }

    std::string_view name() const noexcept { return api().name; }
    std::span<const abi::Port> inputs() const noexcept { return api().inputs; }
    std::span<const abi::Port> outputs() const noexcept { return api().outputs; }
    std::span<const abi::Group> groups() const noexcept { return api().groups; }

    template <ValueType T>
    class Input {
    public:
        void set(const T& value) const noexcept(std::is_nothrow_copy_assignable_v<T>)
            requires std::is_copy_assignable_v<T>
        {
            input_.finish_cleanup();
            *static_cast<T*>(input_.data) = value;
            *input_.flag = true;
        }
        void mark() const noexcept requires std::same_as<T, Unit> { input_.mark(); }

    private:
        friend class Board;
        explicit Input(abi::Input input) : input_(input) {}
        abi::Input input_;
    };

    template <ValueType T>
    class Output {
    public:
        const T* valid_ref() const noexcept { return Value<T>::is_valid(*value_) ? value_ : nullptr; }
        const T& operator*() const noexcept requires Value<T>::always_loadable { return *value_; }

    private:
        friend class Board;
        explicit Output(const void* data) : value_(static_cast<const T*>(data)) {}
        const T* value_;
    };

    template <ValueType T>
    class InputBuffer {
    public:
        std::span<T> values() const noexcept {
            input_.finish_cleanup();
            return {static_cast<T*>(input_.data), count_};
        }
        void mark() const noexcept { input_.mark(); }

    private:
        friend class Board;
        InputBuffer(abi::Input input, std::size_t count) : input_(input), count_(count) {}
        abi::Input input_;
        std::size_t count_;
    };

    template <ValueType T>
    class OutputBuffer {
    public:
        std::span<const T> values() const noexcept { return values_; }

    private:
        friend class Board;
        OutputBuffer(const void* data, std::size_t count) : values_(static_cast<const T*>(data), count) {}
        std::span<const T> values_;
    };

    template <class View>
    class EventView : public View {
    public:
        bool fired() const noexcept { return *fired_; }

    private:
        friend class Board;
        EventView(View value, const bool* fired) : View(value), fired_(fired) {}
        const bool* fired_;
    };

    template <ValueType T>
    Input<T> input(std::string_view name) {
        auto i = port_index<T>(inputs(), name, false);
        return Input<T>(api().input(board_.get(), i));
    }
    template <ValueType T>
    Output<T> output(std::string_view name) const {
        auto i = port_index<T>(outputs(), name, false);
        return Output<T>(bind_output(i, false).data);
    }
    template <ValueType T>
    EventView<Output<T>> event(std::string_view name) const {
        auto i = port_index<T>(outputs(), name, false);
        auto view = bind_output(i, true);
        return {Output<T>(view.data), view.fired};
    }
    template <ValueType T>
    InputBuffer<T> input_buffer(std::string_view name) {
        auto i = port_index<T>(inputs(), name, true);
        return {api().input(board_.get(), i), inputs()[i].count};
    }
    template <ValueType T>
    OutputBuffer<T> output_buffer(std::string_view name) const {
        auto i = port_index<T>(outputs(), name, true);
        return {bind_output(i, false).data, outputs()[i].count};
    }
    template <ValueType T>
    EventView<OutputBuffer<T>> event_buffer(std::string_view name) const {
        auto i = port_index<T>(outputs(), name, true);
        auto view = bind_output(i, true);
        return {OutputBuffer<T>(view.data, outputs()[i].count), view.fired};
    }

    class Group {
    public:
        void operator()() const {
            if (char* error = handle_.run(handle_.target)) throw_error(error, free_error_);
        }

    private:
        friend class Board;
        Group(const Board& board, std::size_t index)
            : handle_(board.api().group(board.board_.get(), index)),
              free_error_(board.api().free_error) {}
        abi::GroupHandle handle_;
        decltype(abi::Descriptor::free_error) free_error_;
    };

    Group group(std::string_view name);
    void cleanup() noexcept { api().cleanup(board_.get()); }

private:
    using Descriptor = std::shared_ptr<const abi::Descriptor>;
    struct Destroy {
        Descriptor api;
        void operator()(void* board) const noexcept { api->destroy(board); }
    };
    std::unique_ptr<void, Destroy> board_;

    const abi::Descriptor& api() const noexcept { return *board_.get_deleter().api; }
    abi::View bind_output(std::size_t index, bool event) const;
    Board(Descriptor descriptor, std::string_view params);
    Board(Descriptor descriptor, void* instance);
    [[noreturn]] static void throw_error(char* message, decltype(abi::Descriptor::free_error) free_error);
    static Board from_catalog(std::span<const abi::Descriptor* const> catalog,
                              std::string_view name, std::string_view params);
    template <ValueType T>
    static std::size_t port_index(std::span<const abi::Port> ports, std::string_view name, bool buffer) {
        return port_index(ports, name, typeid(T).name(), sizeof(T), alignof(T), buffer);
    }
    static std::size_t port_index(std::span<const abi::Port> ports, std::string_view name,
                                  std::string_view type, std::size_t size, std::size_t alignment, bool buffer);
};

}  // namespace tapeout
