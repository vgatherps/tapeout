#include <tapeout/node.hpp>

#include <string_view>
#include <type_traits>

using Output = tapeout::EphemeralOut<double, "output">;
using Input = tapeout::In<double, "input">;

struct Writer {
    static void step(Input input, Output output);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Writer, step)>;
};

#ifdef TAPEOUT_PROBE_WRITER
// Writes 0 never, a negative input twice and any other input once.
void Writer::step(Input input, Output output) {
    if (*input != 0) {
        output.set(*input);
    }
    if (*input < 0) {
        output.emplace();
    }
}
#else
int main(int argc, char** argv) {
    static_assert(!std::is_copy_constructible_v<Output> && !std::is_move_constructible_v<Output>);
    static_assert(sizeof(Output) == sizeof(double*));
#ifdef NDEBUG
    static_assert(std::is_trivially_destructible_v<Output>);
    static_assert(std::is_trivially_copyable_v<Output>);
#endif
    std::string_view mode = argc > 1 ? argv[1] : "";
    double input = mode == "omit" ? 0.0 : mode == "twice" ? -1.0 : 7.0;
    double value = 1.0;
    Writer::tapeout_methods::pointer<0>(Input{input}, Output{value});
    return value == 7.0 ? 0 : 1;
}
#endif
