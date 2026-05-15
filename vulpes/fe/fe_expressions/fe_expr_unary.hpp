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

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_UNARY_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_UNARY_HPP_

#include "vulpes/fe/fe_expressions/fe_expr_base.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim, typename E>
class FeExpressionUnaryMinus
    : public FeExpressionBase<Dim, FeExpressionUnaryMinus<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;

  explicit constexpr FeExpressionUnaryMinus(const E& expr) : m_expr(expr) {};

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using TypeEval =
        decltype(m_expr.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (std::is_same_v<TypeEval, void>) {
      return void();
    } else {
      return -m_expr.template evaluate<J, I>(fe_values, j, i, q);
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    return m_expr.evaluatePoly(fe_values, j, i, bi, bj);
  }
  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    using MatType = std::decay_t<decltype(m_expr.evaluatePolyCoef(
        mapping, fe_values, bi, bj))>;
    return MatType{-m_expr.evaluatePolyCoef(mapping, fe_values, bi, bj)};
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

/////////////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E>
class FeExpressionComponentDth
    : public FeExpressionBase<Dim, FeExpressionComponentDth<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;

  explicit constexpr FeExpressionComponentDth(const E& expr) : m_expr(expr) {};

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    if constexpr (is_bilinear == IsBilinear) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)(J, I);
    } else if constexpr (is_bilinear == IsLinearTest) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)[I];
    } else if constexpr (is_bilinear == IsLinearTrial) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)[J];
    } else {
      static_assert(
          Dim * 0 &&
          "Cannot extract d-th component on IntegrationForm::IsNothing");
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    // TODO
  }
  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    // TODO
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

template <std::size_t Dim, typename E>
class FeExpressionDiagOnly
    : public FeExpressionBase<Dim, FeExpressionDiagOnly<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;
  using FeSpaceType = typename E::FeSpaceType;
  using PolynomialType = E::PolynomialType;
  static constexpr std::size_t k_index_begin = E::k_index_begin;
  static constexpr std::size_t k_index_end = E::k_index_end;

  explicit constexpr FeExpressionDiagOnly(const E& expr) : m_expr(expr) {};

  constexpr const auto& feSpace() const { return m_expr.feSpace(); }

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    if constexpr (I == J) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q);
    } else {
      return 0.0;
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    return m_expr.evaluatePoly(fe_values, j, i, bi, bj);
  }
  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return m_expr.evaluatePolyCoef(mapping, fe_values, bi, bj);
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

template <std::size_t Dim, typename E>
FeExpressionDiagOnly<Dim, E> ondiag(const E& w) {
  return FeExpressionDiagOnly<Dim, E>{w};
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_UNARY_HPP_
