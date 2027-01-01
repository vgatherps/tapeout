#pragma once

#include <tapeout/tensor.hpp>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace tapeout {

template <class T>
class ParamMatrix {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>,
                  "tapeout: ParamMatrix holds double or float");

public:
    using value_type = T;

    ParamMatrix() = default;
    ParamMatrix(std::size_t rows, std::size_t cols, std::vector<T> column_major)
        : rows_(rows), cols_(cols), values_(std::move(column_major)) {
        if (!detail::tensor_size_fits<T>(rows, cols) || rows * cols != values_.size())
            throw std::invalid_argument("ParamMatrix dimensions do not match the number of values");
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    Matrix<const T> view() const noexcept { return {values_.data(), rows_, cols_}; }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<T> values_;
};

}  // namespace tapeout
