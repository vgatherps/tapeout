#include <tapeout/describe.hpp>

#include <limits>

template <double Factor>
struct Scale {
    static void compute(tapeout::In<double, "x"> x, tapeout::Out<double, "y"> y) {
        y.set(*x * Factor);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Scale, compute)>;
};

#ifdef TAPEOUT_CF_CONTROL
constexpr auto example = std::numeric_limits<double>::max();
#else
constexpr auto example = std::numeric_limits<double>::infinity();
#endif

TAPEOUT_TEMPLATE(Scale, "fixture.hpp", tapeout::Nttp<double, "factor", 1.0, example>);

const auto scale = tapeout::describe_family<Scale>();
