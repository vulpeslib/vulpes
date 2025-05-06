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

  // one polynomial may be in higher dimension than the other
  // due to the cartesian mapping
  if constexpr (std::is_same_v<PolyTypeU, PolyTypeV>) {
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
  } else {
    using PolyTypeFinal = std::conditional_t<
        (PolyTypeU::dim >= PolyTypeV::dim), PolyTypeU, PolyTypeV>;
    Eigen::Matrix<PolyTypeFinal, RowsU, ColsU * ColsV> result;

    Eigen::Index idx = 0;
    for (Eigen::Index i = 0; i < ColsU; ++i) {
      for (Eigen::Index j = 0; j < ColsV; ++j) {
        for (Eigen::Index k = 0; k < RowsU; ++k) {
          if constexpr (PolyTypeU::dim == PolyTypeV::dim) {
            result(k, idx) = u(k, i) * v(k, j);
          } else if constexpr (PolyTypeU::dim > PolyTypeV::dim) {
            result(k, idx) =
                u(k, i) *
                v(k, j).template liftDimension<0, 2 * PolyTypeV::dim>();
          } else {
            result(k, idx) =
                u(k, i).template liftDimension<0, 2 * PolyTypeU::dim>() *
                v(k, j);
          }
        }
        idx++;
      }
    }

    return Eigen::Matrix<PolyTypeFinal, RowsU, ColsU * ColsV>{result};
  }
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
  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return self().evaluatePolyCoef(mapping);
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

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E>
class FeExpressionUnaryMinus
    : public FeExpressionBase<Dim, FeExpressionUnaryMinus<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;

  explicit constexpr FeExpressionUnaryMinus(const E& expr) : m_expr(expr) {};

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    return -m_expr.template evaluate<I, J>(fe_values, i, j, q);
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    return m_expr.evaluatePoly(fe_values, i, j, bi, bj);
  }
  decltype(auto) evaluatePolyCoef(
      const auto& mapping, std::size_t bi, std::size_t bj) const {
    using MatType =
        std::decay_t<decltype(m_expr.evaluatePolyCoef(mapping, bi, bj))>;
    return MatType{-m_expr.evaluatePolyCoef(mapping, bi, bj)};
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASE_HPP_
