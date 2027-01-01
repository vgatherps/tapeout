#include <tapeout/node.hpp>

#include <type_traits>

using Output = tapeout::EphemeralOut<double, "output">;
using Input = tapeout::In<double, "input">;

struct Writer {
    static void step(Input input, Output output);
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Writer, step)>;
};

#ifdef TAPEOUT_PROBE_WRITER
void Writer::step(Input input, Output output) {
    output.set(*input);
    if (*input < 0) {
        output.emplace();
    }
}
#else
int main(int argc, char**) {
    static_assert(!std::is_copy_constructible_v<Output> && !std::is_move_constructible_v<Output>);
    static_assert(sizeof(Output) == sizeof(double*));
    static_assert(std::is_trivially_destructible_v<Output>);
    static_assert(std::is_trivially_copyable_v<Output>);
    double input = argc > 1 ? -1.0 : 7.0;
    double value = 1.0;
    Writer::tapeout_methods::pointer<0>(Input{input}, Output{value});
    return value == 7.0 ? 0 : 1;
}
#endif
