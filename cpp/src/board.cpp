#include <tapeout/board.hpp>

#ifndef BOOST_DLL_USE_STD_FS
#define BOOST_DLL_USE_STD_FS
#endif
#include <boost/dll/import.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace tapeout {

Board::Board(Descriptor descriptor, std::string_view params)
    : board_(nullptr, Destroy{std::move(descriptor)}) {
    board_.reset(api().create(params));
}

Board Board::load(const std::filesystem::path& path, std::string_view params) {
    if (path.empty()) throw std::invalid_argument("empty board path");
    namespace dll = boost::dll;
    return Board(dll::import_symbol<const abi::Descriptor>(
                     path, "tapeout_board_v3", dll::load_mode::rtld_now | dll::load_mode::rtld_local),
                 params);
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
    for (const auto& group : groups()) {
        if (group.name == name) return {board_.get(), group};
    }
    throw std::invalid_argument("unknown group: " + std::string(name));
}

}  // namespace tapeout
