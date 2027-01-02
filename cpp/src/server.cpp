#include <tapeout/testing/server.hpp>

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace tapeout::testing::detail {
namespace {

struct Port {
    const Adapter& adapter;
    std::size_t count;
};

Port resolve(std::span<const abi::Port> ports, std::string_view name, std::span<const Adapter> adapters) {
    for (const auto& port : ports) {
        if (port.name != name) continue;
        for (const auto& adapter : adapters) {
            if (adapter.type == port.cpp_type) return {adapter, port.count};
        }
        throw std::invalid_argument("unsupported port type: " + std::string(port.type));
    }
    throw std::invalid_argument("unknown port: " + std::string(name));
}

Json execute(Board& board, std::span<const Adapter> adapters, const json_dom::Value& request) {
    if (!request.is_object()) throw std::invalid_argument("expected a command object");
    const auto& command = std::get<json_dom::Object>(request.data);
    const auto& cmd = request_string(request_field(command, "cmd"));
    auto command_name = [&]() -> const std::string& { return request_string(request_field(command, "name")); };
    auto require_fields = [&](std::size_t count) {
        if (command.size() != count) throw std::invalid_argument("unexpected fields for " + cmd);
    };
    Json response{{"status", "ok"}};
    if (cmd == "set_external") {
        require_fields(3);
        const auto& name = command_name();
        const auto [adapter, count] = resolve(board.inputs(), name, adapters);
        if (!adapter.set) throw std::invalid_argument("cannot set input: " + name);
        adapter.set(board, name, count, request_field(command, "value"));
    } else if (cmd == "get_output" || cmd == "get_event") {
        require_fields(2);
        const auto& name = command_name();
        const auto [adapter, count] = resolve(board.outputs(), name, adapters);
        adapter.get(board, name, count, cmd == "get_event", response);
    } else if (cmd == "call" || cmd == "call_main_only") {
        require_fields(1);
        board.group("all")();
        if (cmd == "call") board.cleanup();
    } else if (cmd == "call_group" || cmd == "call_group_main_only") {
        require_fields(2);
        board.group(command_name())();
        if (cmd == "call_group") board.cleanup();
    } else if (cmd == "call_cleanup") {
        require_fields(1);
        board.cleanup();
    } else {
        throw std::invalid_argument("unknown command: " + cmd);
    }
    return response;
}

std::string read_file(const char* path, const std::string& kind) {
    std::ifstream file(path, std::ios::binary);
    if (!file || std::filesystem::is_directory(path))
        throw std::runtime_error("cannot open " + kind + " file: " + path);
    std::string params;
    char buffer[8192];
    do {
        file.read(buffer, sizeof buffer);
        params.append(buffer, file.gcount());
    } while (file);
    if (file.bad()) throw std::runtime_error("cannot read " + kind + " file: " + path);
    return params;
}

}  // namespace

int serve(int argc, char** argv, std::span<const Adapter> adapters) {
    try {
        const bool interpret = argc > 1 && std::string_view(argv[1]) == "--interpret";
        const int required = interpret ? 4 : 2;
        if (argc != required && argc != required + 1)
            throw std::invalid_argument("usage: tapeout_server BOARD [PARAMS_FILE] | "
                                        "tapeout_server --interpret LIBRARY PLAN [PARAMS_FILE]");
        auto params = argc == required ? "[]" : read_file(argv[required], "parameter");
        auto board = interpret ? Board::interpret(argv[2], read_file(argv[3], "plan"), params)
                               : Board::load(argv[1], params);
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                const auto request = json_dom::parse(line.data(), line.size(), "request");
                std::cout << execute(board, adapters, request).dump() << std::endl;
            } catch (const std::exception& error) {
                const Json response{{"status", "error"}, {"message", error.what()}};
                std::cout << response.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl;
            }
            if (!std::cout) throw std::runtime_error("failed to write reply");
        }
        if (!std::cin.eof()) throw std::runtime_error("failed to read command");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

}  // namespace tapeout::testing::detail
