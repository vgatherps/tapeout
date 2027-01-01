#include <tapeout/board.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

using nlohmann::json;
using tapeout::Board;

static void check(Board& board, Board::Group run, const json& steps) {
    std::size_t step = 0;
    for (const auto& item : steps) {
        ++step;
        for (const auto& [name, value] : item.at("inputs").items()) {
            if (value.is_array()) {
                auto input = board.input_buffer<double>(name);
                auto data = input.values();
                if (value.size() != data.size()) throw std::runtime_error(name + ": wrong input size");
                for (std::size_t k = 0; k < data.size(); ++k) data[k] = value[k].get<double>();
                input.mark();
            } else {
                board.input<double>(name).set(value.get<double>());
            }
        }
        run();
        for (const auto& [name, expected] : item.at("outputs").items()) {
            auto data = expected.is_array() ? board.output_buffer<double>(name).values()
                                           : std::span(&*board.output<double>(name), 1);
            if (expected.size() != data.size()) {
                std::cerr << "step " << step << ", output " << name << ", element count: actual "
                          << data.size() << ", expected " << expected.size() << '\n';
                throw std::runtime_error("output size mismatch");
            }
            for (std::size_t k = 0; k < data.size(); ++k) {
                double want = (expected.is_array() ? expected[k] : expected).get<double>();
                if (data[k] == want) continue;
                std::cerr << std::setprecision(17) << "step " << step << ", output " << name
                          << ", element " << k << ": actual " << data[k] << ", expected " << want << '\n';
                throw std::runtime_error("output mismatch");
            }
        }
        board.cleanup();
    }
}

static json time_calls(Board& board, Board::Group run, const json& script) {
    std::vector<std::pair<Board::Input<double>, double>> scalars;
    std::vector<Board::InputBuffer<double>> buffers;
    const auto& steps = script.at("steps");
    for (const auto& name : script.at("mark").get<std::vector<std::string>>()) {
        auto it = steps.rbegin();
        while (it != steps.rend() && !it->at("inputs").contains(name)) ++it;
        if (it == steps.rend()) throw std::runtime_error("no value for " + name);
        const auto& value = it->at("inputs").at(name);
        if (value.is_array()) {
            buffers.push_back(board.input_buffer<double>(name));
        } else {
            // A scalar set marks the input. Repeat its last checked value.
            scalars.emplace_back(board.input<double>(name), value.get<double>());
        }
    }
    bool alternate = script.at("every") == 2;
    auto call = [&] {
        run();
        // Clear pending flags here, so the next mark or run has nothing to clean up.
        board.cleanup();
    };
    auto marked = [&] {
        for (const auto& [input, value] : scalars) input.set(value);
        for (const auto& input : buffers) input.mark();
        call();
    };
    auto pairs = [&](std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            marked();
            if (alternate) call();
            else marked();
        }
    };

    using clock = std::chrono::steady_clock;
    using milliseconds = std::chrono::duration<double, std::milli>;
    milliseconds target(script.at("time_ms").get<double>());
    auto start = clock::now();
    std::size_t warmup = 0;
    do {
        pairs(64);
        warmup += 64;
    } while (clock::now() - start < target / 2);
    auto count = static_cast<std::size_t>(target / (clock::now() - start) * warmup) + 1;

    std::array<double, 7> samples;
    for (double& sample : samples) {
        start = clock::now();
        pairs(count);
        std::chrono::duration<double, std::nano> elapsed = clock::now() - start;
        sample = elapsed.count() / (2 * count);
    }
    std::ranges::sort(samples);
    // The final values show whether the timed calls marked their inputs.
    json outputs;
    for (const auto& [name, value] : steps.back().at("outputs").items()) {
        if (!value.is_array()) outputs[name] = *board.output<double>(name);
    }
    return {{"median", samples[3]}, {"min", samples.front()}, {"max", samples.back()},
            {"calls", 2 * (warmup + samples.size() * count)}, {"outputs", outputs}};
}

int main(int argc, char** argv) try {
#ifdef __APPLE__
    int translated = 0;
    std::size_t size = sizeof(translated);
    if (sysctlbyname("sysctl.proc_translated", &translated, &size, nullptr, 0) == 0 && translated == 1) {
        throw std::runtime_error("time_board is running under Rosetta. Rebuild in a new directory "
                                 "with CMAKE_OSX_ARCHITECTURES=arm64.");
    }
#endif
    if (argc != 3) throw std::runtime_error("usage: time_board LIBRARY STEPS.json");
    auto script = json::parse(std::ifstream(argv[2]));
    auto board = Board::load(argv[1], script.at("params").dump());
    auto run = board.group("all");
    check(board, run, script.at("steps"));
    std::cout << time_calls(board, run, script) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
