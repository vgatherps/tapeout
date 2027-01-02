#include <tapeout/board.hpp>

#include <dlfcn.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace tapeout {

void Board::throw_error(char* message, decltype(abi::Descriptor::free_error) free_error) {
    std::unique_ptr<char, decltype(free_error)> error(message, free_error);
    throw std::runtime_error(error.get());
}

Board::Board(Descriptor descriptor, void* instance)
    : board_(instance, Destroy{std::move(descriptor)}) {}

Board::Board(Descriptor descriptor, std::string_view params)
    : Board(std::move(descriptor), nullptr) {
    char* error = nullptr;
    board_.reset(api().create(params.data(), params.size(), &error));
    if (!board_) throw_error(error, api().free_error);
}

template <class T>
static std::shared_ptr<const T> load_symbol(const std::filesystem::path& path, const char* symbol) {
    if (path.empty()) throw std::invalid_argument("empty board path");
    // A bare filename is relative to the caller's directory, not the loader's search path.
    auto* handle = dlopen(std::filesystem::absolute(path).c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* error = dlerror();
        throw std::runtime_error(path.string() + ": " + (error ? error : "dlopen failed"));
    }
    std::shared_ptr<void> library(handle, dlclose);

    dlerror();
    auto* descriptor = static_cast<const T*>(dlsym(handle, symbol));
    if (const char* error = dlerror()) throw std::runtime_error(path.string() + ": " + error);
    if (!descriptor) throw std::runtime_error(path.string() + ": null board descriptor");
    return {std::move(library), descriptor};
}

Board Board::load(const std::filesystem::path& path, std::string_view params) {
    return Board(load_symbol<abi::Descriptor>(path, "tapeout_board_v4"), params);
}

Board Board::interpret(const std::filesystem::path& path, std::string_view plan, std::string_view params) {
    auto library = load_symbol<abi::Interpreter>(path, "tapeout_interpreter_v4");
    const abi::Descriptor* descriptor;
    char* error = nullptr;
    auto* board = library->create(abi::String::from(plan), abi::String::from(params), &descriptor, &error);
    if (!board) throw_error(error, library->free_error);
    return Board(Descriptor(std::move(library), descriptor), board);
}

Board Board::from_catalog(std::span<const abi::Descriptor* const> catalog,
                          std::string_view name, std::string_view params) {
    for (auto* entry : catalog) {
        // Catalog entries have static storage; the alias needs no control block.
        if (entry->name == name) return Board(Descriptor(Descriptor{}, entry), params);
    }
    throw std::invalid_argument("unknown board: " + std::string(name));
}

std::size_t Board::port_index(std::span<const abi::Port> ports, std::string_view name,
                              std::string_view type, std::size_t size, std::size_t alignment, bool buffer) {
    for (std::size_t i = 0; i < ports.size(); ++i) {
        const auto& port = ports[i];
        if (port.name != name) continue;
        if (port.cpp_type != type) {
            throw std::invalid_argument("port " + std::string(name) + " has type " + std::string(port.type) +
                                        ", incompatible with requested C++ type " + std::string(type));
        }
        if (port.element_size != size || port.element_alignment != alignment) {
            throw std::invalid_argument("port " + std::string(name) + " has type " + std::string(port.type) +
                                        ": board size " + std::to_string(port.element_size) +
                                        ", alignment " + std::to_string(port.element_alignment) +
                                        "; host size " + std::to_string(size) +
                                        ", alignment " + std::to_string(alignment));
        }
        if ((port.count != 0) != buffer) {
            throw std::invalid_argument("port " + std::string(name) + (buffer ? " is a scalar" : " is a buffer"));
        }
        return i;
    }
    throw std::invalid_argument("unknown port: " + std::string(name));
}

abi::View Board::bind_output(std::size_t index, bool event) const {
    const auto& port = outputs()[index];
    if (port.is_event != event) {
        throw std::invalid_argument("output " + std::string(port.name) +
                                    (event ? " is not an event" : " is an event"));
    }
    return api().output(board_.get(), index);
}

Board::Group Board::group(std::string_view name) {
    auto table = groups();
    for (std::size_t i = 0; i < table.size(); ++i) {
        if (table[i].name == name) return {*this, i};
    }
    throw std::invalid_argument("unknown group: " + std::string(name));
}

}  // namespace tapeout
