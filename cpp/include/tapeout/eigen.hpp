#pragma once

#include <tapeout/port.hpp>

#include <Eigen/Core>

#include <cstddef>
#include <span>
#include <type_traits>

namespace tapeout {
namespace detail {

template <std::size_t N>
inline constexpr int eigen_extent{N};

template <>
inline constexpr int eigen_extent<std::dynamic_extent> = Eigen::Dynamic;

template <std::size_t R, std::size_t C, class T, class Stride = Eigen::Stride<0, 0>>
auto eigen_map(T* data, std::size_t rows, std::size_t cols, Stride stride = {}) {
    // Eigen requires its row-vector type for a single row, even in column-major storage.
    constexpr int order = R == 1 && C != 1 ? Eigen::RowMajor : Eigen::ColMajor;
    using Plain = Eigen::Matrix<std::remove_const_t<T>, eigen_extent<R>, eigen_extent<C>, order>;
    using Object = std::conditional_t<std::is_const_v<T>, const Plain, Plain>;
    return Eigen::Map<Object, Eigen::Unaligned, Stride>{
        data, static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols), stride};
}

template <class T, std::size_t C, std::size_t R>
auto as_eigen(SteppedRow<T, C, R> row) {
    using Stride = Eigen::InnerStride<eigen_extent<R>>;
    return eigen_map<1, C>(row.data(), 1, row.size(), Stride(static_cast<Eigen::Index>(row.stride())));
}

}  // namespace detail

using detail::as_eigen;

template <class T, std::size_t N>
auto as_eigen(Vector<T, N> v) {
    return detail::eigen_map<N, 1>(v.data(), v.size(), 1);
}

template <class T, std::size_t R, std::size_t C>
auto as_eigen(Matrix<T, R, C> m) {
    return detail::eigen_map<R, C>(m.data(), m.rows(), m.cols());
}

template <class T, std::size_t N, bool Read>
    requires (!Read || Value<T>::always_loadable)
auto as_eigen(const detail::TensorPort<Vector<T, N>, Read>& v) {
    return detail::eigen_map<N, 1>(v.data(), v.size(), 1);
}

template <class T, std::size_t R, std::size_t C, bool Read>
    requires (!Read || Value<T>::always_loadable)
auto as_eigen(const detail::TensorPort<Matrix<T, R, C>, Read>& m) {
    return detail::eigen_map<R, C>(m.data(), m.rows(), m.cols());
}

}  // namespace tapeout
