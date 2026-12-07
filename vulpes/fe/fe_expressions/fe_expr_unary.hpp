// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_UNARY_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_UNARY_HPP_

#include <type_traits>
#include <utility>
#include <vector>

#include "vulpes/fe/fe_expressions/fe_expr_base.hpp"
#include "vulpes/utils/pcout.hpp"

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

/**
 * @class FeExpressionFieldComponent
 * @brief Extract the field (block) component of a multi-component test/trial
 * expression driven by the integration loop's DOF index.
 *
 * For a multi-field test function whose evaluate<J,I>() returns a vector of
 * field values, this class extracts entry [I] (test), [J] (trial), or (J,I)
 * (bilinear). The extraction index is NOT a compile-time constant -- it is
 * the DOF block index supplied by the integrator at each test/trial DOF, so
 * the result is automatically diagonal across fields.
 *
 * This is distinct from FeExpressionSpatialComponent, which extracts a fixed
 * compile-time spatial direction (x, y, z) from a vector-output expression.
 *
 * Typical use: assemble a scalar coefficient against a single field of a
 * multi-component test function without writing separate forms per field:
 * @code
 *   // phi is a 2-component test function (field 0 = u, field 1 = v).
 *   // fe::field_component(phi) at DOF I=0 returns phi_u, at I=1 returns phi_v.
 *   // The assembled form is block-diagonal: p couples only to its own field.
 *   TestFunction<FS, 0, 2> phi(fe_space);
 *   auto wf = p_proj * fe::field_component(phi);
 * @endcode
 *
 * Originally implemented by Matteo Caldana as FeExpressionComponentDth
 * (commit ae371479, 2025-06-12); renamed 2026-06-10 and wired up for direct
 * assembly 2026-06-11 by mirroring FeExpressionSpatialComponent: conditional
 * FeSpaceType alias, feSpace() forwarding, and k_index_begin/end propagation
 * from E.  The block range is forwarded unchanged, so a vector
 * TestFunction<FS, 0, N> keeps nblocks = N and the rhs integrator loop reaches
 * every field block (each block I selects its own field via [I]).
 *
 * @tparam Dim Spatial dimension.
 * @tparam E   Wrapped expression type (IsLinearTest, IsLinearTrial, or
 *             IsBilinear); IsNothing is not supported.
 */
template <std::size_t Dim, typename E>
class FeExpressionFieldComponent
    : public FeExpressionBase<Dim, FeExpressionFieldComponent<Dim, E>> {
 private:
  template <typename T, typename = void>
  struct FsTypeOf {
    using type = void;
  };
  template <typename T>
  struct FsTypeOf<T, std::void_t<typename T::FeSpaceType>> {
    using type = typename T::FeSpaceType;
  };

 public:
  using OutputType = double;
  using FeSpaceType = typename FsTypeOf<E>::type;
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;
  // Forward the block range of E unchanged: selecting a field block does not
  // change which test/trial fields the expression spans, so nblocks (the
  // number of rhs integrator iterations) stays equal to E's.
  static constexpr std::size_t k_index_begin = E::k_index_begin;
  static constexpr std::size_t k_index_end = E::k_index_end;

  explicit constexpr FeExpressionFieldComponent(const E& expr)
      : m_expr(expr) {};

  // Forward feSpace() when E is a test/trial expression (has feSpace()).
  // SFINAE excludes this for IsNothing expressions (no feSpace() on E).
  template <
      typename U = E,
      typename = std::void_t<decltype(std::declval<const U&>().feSpace())>>
  constexpr decltype(auto) feSpace() const {
    return m_expr.feSpace();
  }

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    // Two-index Eigen access (row, col): the test/trial value is an
    // EigenVulpes::OneComponentVector with a compile-time active index and no
    // LinearAccessBit, so single-index operator[] is ill-formed. (row, 0) also
    // works for plain Eigen column vectors, so this stays general over E.
    if constexpr (is_bilinear == IsBilinear) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)(J, I);
    } else if constexpr (is_bilinear == IsLinearTest) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)(I, 0);
    } else if constexpr (is_bilinear == IsLinearTrial) {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)(J, 0);
    } else {
      static_assert(
          Dim * 0 &&
          "fe::field_component requires a test/trial expression (IsLinearTest, "
          "IsLinearTrial, or IsBilinear). For spatial component extraction "
          "from "
          "a coefficient use fe::spatial_component<K>.");
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

/////////////////////////////////////////////////////////////////////////////////////

/**
 * @class FeExpressionSpatialComponent
 * @brief Extract a single scalar spatial component at compile-time index K
 * from a vector-output FE expression.
 *
 * Works for all expression types (IsNothing, IsLinearTest, IsLinearTrial,
 * IsBilinear) whose evaluate() returns a type supporting operator[K].
 * Returns the K-th spatial component as a double at every quadrature point.
 *
 * Typical uses:
 * @code
 *   auto d_x_p  = fe::spatial_component<0>(fe::grad_proj(p_vec, fe_space,
 * doh)); auto d_x_ph = fe::spatial_component<0>(fe::grad(phi));  // d/dx of
 * test fn auto d_y_ph = fe::spatial_component<1>(fe::grad(phi));  // d/dy of
 * test fn auto nx     = fe::spatial_component<0>(fe::normal(fe_space));  // x
 * normal
 * @endcode
 *
 * For block-diagonal field extraction from a multi-component test/trial
 * expression use fe::field_component instead.
 *
 * Renamed from FeExpressionComponentK (2026-06-10); factory was
 * fe::component<K>.
 *
 * @tparam K   Compile-time spatial component index to extract (zero-based).
 * @tparam Dim Spatial dimension.
 * @tparam E   Wrapped expression type; evaluate() must return a type
 *             supporting operator[].
 */
template <std::size_t K, std::size_t Dim, typename E>
class FeExpressionSpatialComponent
    : public FeExpressionBase<Dim, FeExpressionSpatialComponent<K, Dim, E>> {
 private:
  template <typename T, typename = void>
  struct FsTypeOf {
    using type = void;
  };
  template <typename T>
  struct FsTypeOf<T, std::void_t<typename T::FeSpaceType>> {
    using type = typename T::FeSpaceType;
  };

 public:
  using OutputType = double;
  using FeSpaceType = typename FsTypeOf<E>::type;
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;
  // Forward the block range of E unchanged: extracting a spatial direction
  // does not move the expression to a different test/trial field block.
  static constexpr std::size_t k_index_begin = E::k_index_begin;
  static constexpr std::size_t k_index_end = E::k_index_end;

  explicit constexpr FeExpressionSpatialComponent(const E& expr)
      : m_expr(expr) {}

  // Forward feSpace() when E is a test/trial expression (has feSpace()).
  // SFINAE excludes this for IsNothing expressions (no feSpace() on E).
  template <
      typename U = E,
      typename = std::void_t<decltype(std::declval<const U&>().feSpace())>>
  constexpr decltype(auto) feSpace() const {
    return m_expr.feSpace();
  }

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using EvalType =
        decltype(m_expr.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (std::is_same_v<EvalType, void>) {
      return void();
    } else {
      return m_expr.template evaluate<J, I>(fe_values, j, i, q)[K];
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

/**
 * @brief Extract the K-th scalar spatial component of a vector-output
 * FE expression at every quadrature point.
 *
 * @tparam K   Compile-time spatial component index (zero-based).
 * @tparam Dim Spatial dimension.
 * @tparam E   Expression type whose evaluate() returns a type supporting
 *             operator[].
 * @param e Vector-output FE expression.
 * @return FeExpressionSpatialComponent wrapping e, evaluating to e(q)[K].
 */
template <std::size_t K, std::size_t Dim, typename E>
FeExpressionSpatialComponent<K, Dim, E> spatial_component(
    const FeExpressionBase<Dim, E>& e) {
  return FeExpressionSpatialComponent<K, Dim, E>(*static_cast<const E*>(&e));
}

/**
 * @brief Extract the block field component of a multi-component test/trial
 * expression, driven by the integration loop's DOF index.
 *
 * The extracted index is the test DOF block index I (for IsLinearTest),
 * trial index J (for IsLinearTrial), or (J,I) pair (for IsBilinear).
 * The result is block-diagonal across fields.
 *
 * @tparam Dim Spatial dimension.
 * @tparam E   Expression type (IsLinearTest, IsLinearTrial, or IsBilinear).
 * @param e Multi-component test/trial FE expression.
 * @return FeExpressionFieldComponent wrapping e.
 */
template <std::size_t Dim, typename E>
FeExpressionFieldComponent<Dim, E> field_component(
    const FeExpressionBase<Dim, E>& e) {
  return FeExpressionFieldComponent<Dim, E>(*static_cast<const E*>(&e));
}

/////////////////////////////////////////////////////////////////////////////////////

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

template <std::size_t Dim, typename E>
class FeExpressionAbs : public FeExpressionBase<Dim, FeExpressionAbs<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsNothing;

  explicit FeExpressionAbs(E const& e) : m_e(e) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using RetType = decltype(m_e.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (std::is_same_v<RetType, void>) {
      return void();
    } else {
      return std::abs(m_e.template evaluate<J, I>(fe_values, j, i, q));
    }
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    return m_e.evaluatePoly(fe_values, j, i, bi, bj);
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    // |p| is not a polynomial: abs is applied only at the quadrature points
    static const bool warned = [] {
      pcout << "Warning: abs is ignored by the qfree integrators, it is "
               "applied only at the quadrature points"
            << std::endl;
      return true;
    }();
    (void)warned;
    return m_e.evaluatePolyCoef(mapping, fe_values, bi, bj);
  }

  constexpr std::size_t computeOrder() const { return m_e.computeOrder(); }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_e.computeUpdateFlags();
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_e.precompute(fe_values, cells);
  }

 private:
  std::conditional_t<E::is_leaf, const E&, const E> m_e;
};

// Free function, same style as inner(u, v)
template <std::size_t Dim, typename E>
FeExpressionAbs<Dim, E> abs(const FeExpressionBase<Dim, E>& e) {
  return FeExpressionAbs<Dim, E>(*static_cast<const E*>(&e));
}

/////////////////////////////////////////////////////////////////////////////////////

/**
 * @class FeExpressionQptsCache
 * @brief Values of a coefficient expression (no test or trial function)
 * stored at the quadrature points by precompute(), so that a form evaluates
 * the coefficient once per point instead of once per (basis, point) pair.
 * The stored values are those evaluate() of the wrapped expression returns.
 *
 * @tparam Dim Spatial dimension.
 * @tparam E   Wrapped expression type (IsNothing).
 */
template <std::size_t Dim, typename E>
class FeExpressionQptsCache
    : public FeExpressionBase<Dim, FeExpressionQptsCache<Dim, E>> {
  static_assert(
      E::is_bilinear == IsNothing,
      "fe::cached requires a coefficient expression (no test or trial "
      "function)");

 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsNothing;
  using EvalType = std::decay_t<decltype(std::declval<const E&>().evaluate(
      std::declval<const FeValues<Dim>&>(), 0, 0, 0))>;
  // plain storage type of the value (evaluated Eigen expression, or scalar)
  using OutputType = typename decltype([] {
    if constexpr (std::is_arithmetic_v<EvalType>) {
      return std::type_identity<EvalType>{};
    } else {
      return std::type_identity<
          std::decay_t<decltype(std::declval<EvalType>().eval())>>{};
    }
  }())::type;

  explicit FeExpressionQptsCache(const E& expr) : m_expr(expr) {}

  template <std::size_t J = 0, std::size_t I = 0>
  const OutputType& evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t q) const {
    return m_values[q];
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
  bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    if (!m_expr.precompute(fe_values, cells)) {
      return false;
    }
    const std::size_t nq = fe_values.weights().size();
    m_values.resize(nq);
    for (std::size_t q = 0; q < nq; ++q) {
      m_values[q] = m_expr.evaluate(fe_values, 0, 0, q);
    }
    return true;
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
  mutable std::vector<OutputType> m_values;
};

/**
 * @brief Coefficient expression evaluated once per quadrature point (see
 * FeExpressionQptsCache).
 */
template <std::size_t Dim, typename E>
FeExpressionQptsCache<Dim, E> cached(const FeExpressionBase<Dim, E>& e) {
  return FeExpressionQptsCache<Dim, E>(*static_cast<const E*>(&e));
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_UNARY_HPP_
