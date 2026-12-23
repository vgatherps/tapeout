#include "lists.hpp"

namespace tapeout_test {

void ListSum::compute(ListIn<double, "values"> values, Out<double, "out"> out) {
    double sum = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values.is_valid(i)) sum += values[i];
    }
    out.set(sum);
}

}  // namespace tapeout_test
