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
#include <vector>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/utils/macros.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim>
using CellType = geometry::Cell<Dim, double, int32_t>;
template <std::size_t Dim>
using CellsType = std::vector<std::unique_ptr<CellType<Dim>>>;

template <std::size_t Dim, typename FeExpression>
class FeExpressionUnaryMinus;

enum IntegrationForm : uint8_t {
  IsNothing = 0,
  IsLinearTest = 1,
  IsLinearTrial = 2,
  IsBilinear = IsLinearTest | IsLinearTrial
};

namespace internal {
static inline VULPES_ALWAYS_INLINE auto hcat(const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyTypeU = typename TypeU::Scalar;
  constexpr int RowsU = TypeU::RowsAtCompileTime;
  constexpr int ColsU = TypeU::ColsAtCompileTime;
  static_assert(RowsU > 0);
  static_assert(ColsU > 0);
  using TypeV = std::decay_t<decltype(v)>;
  using PolyTypeV = typename TypeV::Scalar;
  constexpr int RowsV = TypeV::RowsAtCompileTime;
  constexpr int ColsV = TypeV::ColsAtCompileTime;
  static_assert(RowsV > 0);
  static_assert(ColsV > 0);
  static_assert(std::is_same_v<PolyTypeU, PolyTypeV>);
  static_assert(RowsU == RowsV);
  return Eigen::Matrix<PolyTypeU, RowsU, ColsU + ColsV>{
      (Eigen::Matrix<PolyTypeU, RowsU, ColsU + ColsV>() << u, v).finished()};
}

// Helper 1: lift a matrix of plain scalars (double) into polynomials
template <typename FromMat, typename ToPoly>
auto liftConstant(const FromMat& m) {
  constexpr int Rows = FromMat::RowsAtCompileTime;
  constexpr int Cols = FromMat::ColsAtCompileTime;
  using Lifted = Eigen::Matrix<ToPoly, Rows, Cols>;

  Lifted out;
  // build the “1” polynomial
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

// Helper 2: lift a lower‐dim polynomial into a higher‐dim one
template <typename FromMat, typename ToPoly>
auto liftDimension(const FromMat& m) {
  constexpr int Rows = FromMat::RowsAtCompileTime;
  constexpr int Cols = FromMat::ColsAtCompileTime;
  using Lifted = Eigen::Matrix<ToPoly, Rows, Cols>;

  Lifted out;
  for (Eigen::Index i = 0; i < m.rows(); ++i) {
    for (Eigen::Index j = 0; j < m.cols(); ++j) {
      out(i, j) = m(i, j).template liftDimension<0, 2 * FromMat::Scalar::dim>();
    }
  }
  return out;
}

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
    // this shouldn’t happen if dims are non‐equal & caught above
    assert(false);
    return std::pair<TypeU, TypeV>{};
  }
}

static inline VULPES_ALWAYS_INLINE auto cartesian_hcat(
    const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyTypeU = typename TypeU::Scalar;
  constexpr int RowsU = TypeU::RowsAtCompileTime;
  constexpr int ColsU = TypeU::ColsAtCompileTime;
  static_assert(RowsU > 0);
  static_assert(ColsU > 0);

  using TypeV = std::decay_t<decltype(v)>;
  using PolyTypeV = typename TypeV::Scalar;
  constexpr int RowsV = TypeV::RowsAtCompileTime;
  constexpr int ColsV = TypeV::ColsAtCompileTime;
  static_assert(RowsV > 0);
  static_assert(ColsV > 0);
  static_assert(RowsU == RowsV);

  // assume that polynomials are already lifted to the correct space
  static_assert(std::is_same_v<PolyTypeU, PolyTypeV>);
  Eigen::Matrix<PolyTypeU, RowsU, ColsU * ColsV> result;
  Eigen::Index idx = 0;
  for (Eigen::Index i = 0; i < ColsU; ++i) {
    for (Eigen::Index j = 0; j < ColsV; ++j) {
      for (Eigen::Index k = 0; k < RowsU; ++k) {
        result(k, idx) = u(k, i) * v(k, j);
      }
      idx++;
    }
  }
  return Eigen::Matrix<PolyTypeU, RowsU, ColsU * ColsV>{result};
}
}  // namespace internal

template <std::size_t Dim, typename FeExpression>
class FeExpressionBase {
 public:
  inline static constexpr bool is_leaf = false;
  inline static constexpr uint8_t is_bilinear = IsNothing;
  inline static constexpr std::size_t k_index_begin = -1;
  inline static constexpr std::size_t k_index_end = 0;

  using FeSpaceType = void;
  constexpr const auto& feSpace() const { return self().feSpace(); }

  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    return self().evaluate(fe_values, i, j, q);
  }
  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    return self().evaluatePoly(fe_values, i, j, bi, bj);
  }
  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return self().evaluatePolyCoef(mapping, fe_values, bi, bj);
  }
  constexpr UpdateFlagsType computeUpdateFlags() const {
    return self().computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return self().computeOrder(); }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return self().precompute(fe_values, cells);
  }

  FeExpressionUnaryMinus<Dim, FeExpression> operator-() const {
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
