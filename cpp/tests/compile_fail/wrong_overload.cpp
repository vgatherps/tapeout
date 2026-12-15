#include <tapeout/node.hpp>

struct Node {
    using Output = tapeout::Out<double, "value">;
    static void step(Output);
    static void step(tapeout::In<double, "input">, Output);
#ifdef TAPEOUT_CF_CONTROL
    using Signature = void (*)(Output);
#else
    using Signature = void (*)(Output&);
#endif
    using tapeout_methods = tapeout::methods<TAPEOUT_OVERLOAD(compute, Node, step, Signature)>;
};
