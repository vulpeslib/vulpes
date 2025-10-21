// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASE_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASE_HPP_

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/utils/macros.hpp"

namespace vulpes {
namespace fe {

// forward declaration
template <std::size_t Dim>
using CellType = geometry::Cell<Dim, double, int32_t>;

template <std::size_t Dim>
using CellsType = std::vector<std::unique_ptr<CellType<Dim>>>;

template <std::size_t Dim, typename FeExpression>
class FeExpressionUnaryMinus;

/// @brief Enumeration for the type of integration form (presence of test/trial
/// functions)
enum IntegrationForm : uint8_t {
  IsNothing = 0,
  IsLinearTest = 1,
  IsLinearTrial = 2,
  IsBilinear = IsLinearTest | IsLinearTrial
};

namespace internal {

/**
 * @brief Horizontally concatenate two matrices that have the same number of
 * rows
 *
 * @param u First matrix
 * @param v Second matrix
 * @return Concatenated matrix
 */
static inline VULPES_ALWAYS_INLINE auto hcat(const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyTypeU = typename TypeU::Scalar;
  using TypeV = std::decay_t<decltype(v)>;
  using PolyTypeV = typename TypeV::Scalar;
  static_assert(std::is_same_v<PolyTypeU, PolyTypeV>);
  assert(u.rows() == v.rows());
  return Eigen::Matrix<PolyTypeU, -1, -1>{
      (Eigen::Matrix<PolyTypeU, -1, -1>(u.rows(), u.cols() + v.cols()) << u, v)
          .finished()};
}

/**
 * @brief Convert a matrix of scalars into a matrix of polynomials (constant
 * polynomials)
 *
 * @tparam FromMat Input matrix type
 * @tparam ToPoly Output polynomial type
 * @param m Input matrix of scalars
 * @return Matrix of polynomials
 */
template <typename FromMat, typename ToPoly>
auto liftConstant(const FromMat& m) {
  constexpr Eigen::Index Rows = FromMat::RowsAtCompileTime;
  constexpr Eigen::Index Cols = FromMat::ColsAtCompileTime;
  using Lifted = Eigen::Matrix<ToPoly, Rows, Cols>;

  Lifted out;
  // build the "1" polynomial
  const typename ToPoly::ScalarType one_scalar(1);
  const ToPoly one_poly(one_scalar);

  for (Eigen::Index i = 0; i < m.rows(); ++i) {
    for (Eigen::Index j = 0; j < m.cols(); ++j) {
      assert(m(i, j) == 1.0);
      out(i, j) = one_poly;
    }
  }
  return out;
}

/**
 * @brief Convert a matrix of polynomials of lower dimension into a matrix of
 * polynomials of higher dimension (by lifting them)
 *
 * @tparam FromMat Input matrix type
 * @tparam ToPoly Output polynomial type
 * @param m Input matrix of polynomials
 * @return Matrix of lifted polynomials
 */
template <typename FromMat, typename ToPoly>
auto liftDimension(const FromMat& m) {
  constexpr Eigen::Index Rows = FromMat::RowsAtCompileTime;
  constexpr Eigen::Index Cols = FromMat::ColsAtCompileTime;
  using Lifted = Eigen::Matrix<ToPoly, Rows, Cols>;

  Lifted out;
  for (Eigen::Index i = 0; i < m.rows(); ++i) {
    for (Eigen::Index j = 0; j < m.cols(); ++j) {
      out(i, j) = m(i, j).template liftDimension<0, 2 * FromMat::Scalar::dim>();
    }
  }
  return out;
}

/**
 * @brief Given two matrices of polynomials u and v, lift the one with lower
 * dimension to the higher dimension, so that both have the same polynomial type
 *
 * @param u First matrix
 * @param v Second matrix
 * @return Pair of matrices with lifted polynomials
 */
static inline VULPES_ALWAYS_INLINE auto lift_to_same_space(
    const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyU = typename TypeU::Scalar;
  using TypeV = std::decay_t<decltype(v)>;
  using PolyV = typename TypeV::Scalar;

  if constexpr (std::is_same_v<PolyU, PolyV>) {
    return std::pair<TypeU, TypeV>{u, v};
  } else if constexpr (std::is_same_v<PolyU, double>) {
    // lift constant to polynomial, the actual coef should be
    // handled by the evaluatePolyCoef method
    return std::pair{liftConstant<TypeU, PolyV>(u), v};
  } else if constexpr (std::is_same_v<PolyV, double>) {
    // lift constant to polynomial, the actual coef should be
    // handled by the evaluatePolyCoef method
    return std::pair{u, liftConstant<TypeV, PolyU>(v)};
  } else if constexpr (PolyU::dim < PolyV::dim) {
    return std::pair{liftDimension<TypeU, PolyV>(u), v};
  } else if constexpr (PolyU::dim > PolyV::dim) {
    return std::pair{u, liftDimension<TypeV, PolyU>(v)};
  } else {
    // this shouldn't happen if dims are non-equal & caught above
    assert(false);
    return std::pair<TypeU, TypeV>{};
  }
}

/**
 * @brief Horizontal concatenation of the cartesian product of the columns of
 * two matrices
 *
 * @details Given two matrices u and v with the same number of rows, create a
 * new matrix where each column is formed by multiplying a column from u with a
 * column from v (element-wise). The resulting matrix contains all possible
 * combinations of columns
 *
 * @param u First matrix
 * @param v Second matrix
 * @return Concatenated matrix
 */
static inline VULPES_ALWAYS_INLINE auto cartesian_hcat(
    const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyTypeU = typename TypeU::Scalar;
  using TypeV = std::decay_t<decltype(v)>;
  using PolyTypeV = typename TypeV::Scalar;
  // assume that polynomials are already lifted to the correct space
  static_assert(std::is_same_v<PolyTypeU, PolyTypeV>);
  assert(u.rows() == v.rows());
  Eigen::Matrix<PolyTypeU, -1, -1> result(u.rows(), u.cols() * v.cols());
  Eigen::Index idx = 0;
  for (Eigen::Index i = 0; i < u.cols(); ++i) {
    for (Eigen::Index j = 0; j < v.cols(); ++j) {
      for (Eigen::Index k = 0; k < u.rows(); ++k) {
        result(k, idx) = u(k, i) * v(k, j);
      }
      idx++;
    }
  }
  return result;
}
}  // namespace internal

/**
 * @brief Base class for Finite Element Expressions
 *
 * @tparam Dim Spatial dimension
 * @tparam FeExpression Derived FE Expression type
 */
template <std::size_t Dim, typename FeExpression>
class FeExpressionBase {
 public:
  /// @brief Indicates if the expression is a leaf node in the expression tree
  inline static constexpr bool is_leaf = false;
  /// @brief Indicates the appearance of trial/test functions in the expression
  inline static constexpr uint8_t is_bilinear = IsNothing;
  /// @brief Index the block of the expression starts from (for vectorial
  /// problems)
  inline static constexpr std::size_t k_index_begin = -1;
  /// @brief Index the block of the expression ends to (for vectorial problems)
  inline static constexpr std::size_t k_index_end = 0;

  /// @brief Type of the associated Finite Element Space
  using FeSpaceType = void;
  /// @brief Get the associated Finite Element Space
  constexpr const auto& feSpace() const { return self().feSpace(); }

  /**
   * @brief Evaluate the finite element expression evaluated at function basis i
   * and j and at quadrature point q
   *
   * @tparam I Block index of the trial function
   * @tparam J Block index of the test function
   * @param fe_values Finite element values at quadrature points
   * @param i Index of the trial function basis
   * @param j Index of the test function basis
   * @param q Index of the quadrature point
   * @return Evaluation result (double or Eigen type)
   */
  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    return self().evaluate(fe_values, i, j, q);
  }

  /**
   * @brief Compute the polynomial associated to the expression for basis i and
   * j and block bi and bj
   *
   * @param fe_values Finite element values at quadrature points
   * @param i Index of the trial function basis
   * @param j Index of the test function basis
   * @param bi Block index of the trial function
   * @param bj Block index of the test function
   * @return Matrix of polynomials associated to the expression
   *
   * @details We use the convention that in the result, each row corresponds to
   * a spatial direction (this extends also to tensors, by unrolling them),
   * while each column corresponds to a addendum of the expression requiring a
   * particular pullback/pushforward transformation. These coefficients are
   * computed by the `evaluatePolyCoef` method.
   */
  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    return self().evaluatePoly(fe_values, i, j, bi, bj);
  }

  /**
   * @brief Compute the coefficients of the polynomial associated to the
   * expression for basis i and j and block bi and bj
   *
   * @param mapping The mapping used for the FE
   * @param fe_values Finite element values at quadrature points
   * @param bi Block index of the trial function
   * @param bj Block index of the test function
   * @return Matrix of coefficients associated to the polynomial expression
   *
   * @details The coefficients are the pullback/pushforward needed by each of
   * the polynomial returned by `evaluatePoly`. Each column corresponds to an
   * addendum of the expression requiring a particular pullback/pushforward
   * transformation. Each row corresponds to a spatial direction (this extends
   * also to tensors, by unrolling them).
   */
  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return self().evaluatePolyCoef(mapping, fe_values, bi, bj);
  }

  /**
   * @brief Compute the update flags required by the expression for the update
   * in the FeValues
   *
   * @return Update flags
   */
  constexpr UpdateFlagsType computeUpdateFlags() const {
    return self().computeUpdateFlags();
  }

  /**
   * @brief Compute the polynomial order required by the expression
   *
   * @return Polynomial order
   */
  constexpr std::size_t computeOrder() const { return self().computeOrder(); }

  /**
   * @brief Precompute any necessary data for the expression based on the FE
   * values and the cells
   *
   * @param fe_values Finite element values at quadrature points
   * @param cells Cells associated to the FE values
   * @return true if precomputation was successful, false otherwise
   */
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return self().precompute(fe_values, cells);
  }

  /**
   * @brief Unary minus operator for the FE expression
   *
   * @return New FE expression representing the negation of the current one
   */
  constexpr FeExpressionUnaryMinus<Dim, FeExpression> operator-() const {
    return FeExpressionUnaryMinus<Dim, FeExpression>(self());
  }

 protected:
  const FeExpression& self() const {
    return static_cast<FeExpression const&>(*this);
  }
};

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASE_HPP_
