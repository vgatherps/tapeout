#include <tapeout/value.hpp>

bool valid(double v) {
    return tapeout::Value<double>::is_valid(v);
}
