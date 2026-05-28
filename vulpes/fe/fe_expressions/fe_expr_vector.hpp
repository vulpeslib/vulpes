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

// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_VECTOR_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_VECTOR_HPP_

#include "vulpes/fe/fe_expressions/fe_expr_base.hpp"
#include "vulpes/fe/fe_expressions/fe_expr_basis.hpp"

/**
 * @file fe_expr_vector.hpp
 * @brief Bilinear/linear expressions for vector-valued FE spaces.
 *
 * Provides composable weak-form building blocks used to assemble systems whose
 * trial and test functions are vector-valued (multi-component) FE
 * functions:
 *
 *  - @ref vulpes::fe::FeExpressionGradContr "FeExpressionGradContr" /
 *    @ref vulpes::fe::grad_contr "grad_contr": diagonal sum
 *    @f$ \sum_k \int_K F \cdot \nabla v_k \, u_k \, dK @f$.
 *  - @ref vulpes::fe::FeExpressionGradContrBlock "FeExpressionGradContrBlock" /
 *    @ref vulpes::fe::grad_contr_block "grad_contr_block": single off-diagonal
 *    @f$ \int_K F \cdot \nabla v_k \, u_l \, dK @f$ for one
 *    @c (TestComp,TrialComp) pair (volume term).
 *  - @ref vulpes::fe::FeExpressionInnerBlock "FeExpressionInnerBlock" /
 *    @ref vulpes::fe::inner_block "inner_block": single off-diagonal
 *    @f$ \int c \, v_k \, u_l \, dS @f$ for one @c (TestComp,TrialComp) pair.
 *    Used for matrix-valued face fluxes in linearised hyperbolic systems.
 *
 * All block expressions integrate over the @c (TestComp,TrialComp) pair only;
 * other @c (I,J) blocks return @c void() and are skipped by the integrator.
 * Mirrors the existing iteration pattern in
 * @c WeakFormIntegratorSimplexify so no integrator changes are required to
 * support matrix-valued couplings between components.
 */

namespace vulpes {
namespace fe {

/**
 * @class FeExpressionGradContr
 * @brief General bilinear expression: F . grad(v_I) * u_I, summed over
 * diagonal component blocks (I == J only).
 *
 * Computes the volume contraction:
 *   sum_I int_K F(x) . grad(v_I) * u_I dK
 *
 * where F is a Dim-vector expression (e.g., an advection velocity, a flux
 * direction, or any spatially-varying Dim-vector field), v_I is the I-th
 * component of the vector test function, and u_I is the I-th component of
 * the vector trial function.
 *
 * Only diagonal component blocks (trial component J == test component I)
 * are nonzero. Off-diagonal blocks return void and are skipped by the
 * integrator, producing a block-diagonal structure in the local matrix.
 *
 * Typical use (advection volume term, adjoint form, gradient on test):
 *   auto wf = fe::grad_contr(c_expr, fe::grad(v), u);
 *
 *
 * Note: evaluatePoly / evaluatePolyCoef are not implemented. This
 * expression supports the simplexify (quadrature-based) integrator only,
 * not the qfree (quadrature-free) integrator.
 *
 * @tparam IndexBegin  First component index of the function space range.
 * @tparam IndexEnd    One past the last component index.
 * @tparam Dim         Spatial dimension.
 * @tparam FeSpace     FE space type.
 * @tparam FuncExpr    Expression type for F; must return an
 *                     Eigen::Vector<double, Dim> from evaluate<J, I>().
 */
template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    typename FuncExpr>
class FeExpressionGradContr
    : public FeExpressionBase<
          Dim,
          FeExpressionGradContr<IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsBilinear;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  /**
   * @brief Construct from a Dim-vector flux expression, the test gradient,
   * and the trial function.
   *
   * The grad_v argument is accepted only for template parameter deduction:
   * it enforces that the test gradient, trial function, and flux all share
   * the same component range [IndexBegin, IndexEnd) and FE space. It is
   * not stored because gradient values are read directly from fe_values at
   * integration time.
   *
   * @param func   Dim-vector expression F(x).
   * @param grad_v Gradient of the vector test function (provides type info).
   * @param u      Vector trial function.
   */
  FeExpressionGradContr(
      const FuncExpr& func,
      const FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>&,
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u)
      : m_func(func), m_u(u) {}

  constexpr const auto& feSpace() const { return m_u.feSpace(); }

  /**
   * @brief Evaluate the (J, I) block contribution at quadrature point q.
   *
   * Returns F(x_q) . grad(phi_i) * phi_j when J == I and I is in the
   * component range [IndexBegin, IndexEnd). Returns void for J != I
   * (off-diagonal blocks, skipped by the integrator) and for components
   * outside the declared range.
   *
   * The result is a scalar (double), consistent with the integrator
   * accumulation: m_integrals(j*nblocks+J, i*nblocks+I, id) += result*Jdx.
   *
   * @tparam J  Trial component index (compile-time constant).
   * @tparam I  Test  component index (compile-time constant).
   */
  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    if constexpr (J != I) {
      // Off-diagonal block: test component I != trial component J.
      // No coupling between distinct components in this expression.
      return void();
    } else if constexpr (IndexBegin <= I && I < IndexEnd) {
      // Diagonal block: F(q) . grad(phi_i) * phi_j.
      using TypeEvalFunc =
          decltype(m_func.template evaluate<J, I>(fe_values, j, i, q));
      if constexpr (std::is_same_v<TypeEvalFunc, void>) {
        return void();
      } else {
        return m_func.template evaluate<J, I>(fe_values, j, i, q)
                   .dot(fe_values.getGradEval()(i, q)) *
               fe_values.getShapeEval()(j, q);
      }
    } else {
      // Component I outside [IndexBegin, IndexEnd): not active.
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    // Requires shape values (for u), gradients (for grad v), and whatever
    // flags F needs (typically quadrature point coordinates).
    return UpdateGradients | UpdateValues | m_func.computeUpdateFlags();
  }

  constexpr std::size_t computeOrder() const {
    // The integrand contains F(x) . grad(v_I) * u_I, so the quadrature-order
    // estimate must include the function expression, the trial basis, and the
    // test-gradient contribution. For a p-th order basis, grad(v_I) has order
    // p - 1; clamp at 0 to avoid unsigned underflow for constant spaces.
    const std::size_t u_order = m_u.computeOrder();
    const std::size_t grad_v_order = (u_order > 0) ? (u_order - 1) : 0;
    return m_func.computeOrder() + u_order + grad_v_order;
  }

  // evaluatePoly and evaluatePolyCoef are not implemented for the qfree
  // integrator. If quadrature-free integration is needed, these must be
  // provided separately.
  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    return void();
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_func.precompute(fe_values, cells);
  }

 protected:
  // Store leaf expressions by reference (their copy constructors are deleted),
  // and non-leaf expressions by value (copy propagates the internal
  // references).
  typename std::
      conditional_t<FuncExpr::is_leaf, const FuncExpr&, const FuncExpr>
          m_func;
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& m_u;
};

/**
 * @brief Factory function for FeExpressionGradContr.
 *
 * Builds the bilinear expression F . grad(v_I) * u_I for each diagonal
 * component block I, where F is a Dim-vector expression, v is the vector
 * test function, and u is the vector trial function.
 *
 * Template parameters IndexBegin, IndexEnd, Dim, and FeSpace are deduced
 * from the grad_v and u arguments, which must share the same component
 * range and FE space.
 *
 * Typical use:
 *   auto wf = fe::grad_contr(c_expr, fe::grad(v), u);
 *
 * @param func    Dim-vector expression for F(x).
 * @param grad_v  Gradient of the vector test function. Provides type info.
 * @param u       Vector trial function. Must match grad_v's component range.
 * @return        FeExpressionGradContr instance ready for integration.
 */
template <
    std::size_t Dim,
    typename FuncExpr,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    typename FeSpace>
auto grad_contr(
    const FeExpressionBase<Dim, FuncExpr>& func,
    const FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>&
        grad_v,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u) {
  return FeExpressionGradContr<IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr>(
      *static_cast<const FuncExpr*>(&func), grad_v, u);
}

// ============================================================================
// FeExpressionGradContrBlock: single (test component k, trial component l)
// ============================================================================

/**
 * @class FeExpressionGradContrBlock
 * @brief Bilinear expression for a single (test, trial) component block:
 *   int_K F(x) . grad(v_k) * u_l dK
 *
 * Activates exactly one block of the local matrix identified by
 * (TestComp, TrialComp). All other (J, I) pairs return void and are skipped
 * by the integrator.
 *
 * When TestComp == TrialComp this is a diagonal block (same as one component
 * of FeExpressionGradContr). When TestComp != TrialComp this is an
 * off-diagonal block, expressing coupling between two distinct components.
 *
 * A common use case is a linearized hyperbolic system where the flux Jacobian
 * has off-diagonal entries A_{kl}(x) coupling test component k with trial
 * component l:
 *   wf_kl = fe::grad_contr_block<k, l>(A_kl_expr, fe::grad(v), u);
 *
 * Note: evaluatePoly / evaluatePolyCoef are not implemented. This expression
 * supports the simplexify (quadrature-based) integrator only.
 *
 * @tparam TestComp   Test  component index k (absolute, within [IndexBegin,
 *                    IndexEnd)).
 * @tparam TrialComp  Trial component index l (absolute, within [IndexBegin,
 *                    IndexEnd)).
 * @tparam IndexBegin First component index of the function space range.
 * @tparam IndexEnd   One past the last component index.
 * @tparam Dim        Spatial dimension.
 * @tparam FeSpace    FE space type.
 * @tparam FuncExpr   Expression type for F; must return an
 *                    Eigen::Vector<double, Dim> from evaluate().
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    typename FuncExpr>
class FeExpressionGradContrBlock : public FeExpressionBase<
                                       Dim,
                                       FeExpressionGradContrBlock<
                                           TestComp,
                                           TrialComp,
                                           IndexBegin,
                                           IndexEnd,
                                           Dim,
                                           FeSpace,
                                           FuncExpr>> {
  static_assert(
      IndexBegin <= TestComp && TestComp < IndexEnd,
      "TestComp must be within [IndexBegin, IndexEnd)");
  static_assert(
      IndexBegin <= TrialComp && TrialComp < IndexEnd,
      "TrialComp must be within [IndexBegin, IndexEnd)");

 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsBilinear;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  /**
   * @brief Construct from a Dim-vector flux expression, test gradient, and
   * trial function.
   *
   * The grad_v argument is accepted only for template parameter deduction and
   * is not stored. Gradient values are read directly from fe_values at
   * integration time.
   *
   * @param func   Dim-vector expression F(x).
   * @param grad_v Gradient of the vector test function (provides type info).
   * @param u      Vector trial function.
   */
  FeExpressionGradContrBlock(
      const FuncExpr& func,
      const FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>&,
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u)
      : m_func(func), m_u(u) {}

  constexpr const auto& feSpace() const { return m_u.feSpace(); }

  /**
   * @brief Evaluate the (J, I) block contribution at quadrature point q.
   *
   * J = D % nblocks is the trial component (col block index).
   * I = D / nblocks is the test  component (row block index).
   * The integrator accumulates:
   *   row = j_basis * nblocks + I
   *   col = i_basis * nblocks + J
   * This expression fires only when J == TrialComp and I == TestComp.
   * All other (J, I) pairs return void.
   *
   * Returns F(x_q) . grad(phi_i) * phi_j for the active (J, I) pair.
   *
   * @tparam J  Trial component index (compile-time constant).
   * @tparam I  Test  component index (compile-time constant).
   */
  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    if constexpr (J == TrialComp && I == TestComp) {
      using TypeEvalFunc =
          decltype(m_func.template evaluate<J, I>(fe_values, j, i, q));
      if constexpr (std::is_same_v<TypeEvalFunc, void>) {
        return void();
      } else {
        return m_func.template evaluate<J, I>(fe_values, j, i, q)
                   .dot(fe_values.getGradEval()(i, q)) *
               fe_values.getShapeEval()(j, q);
      }
    } else {
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateGradients | UpdateValues | m_func.computeUpdateFlags();
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_func.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    return void();
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_func.precompute(fe_values, cells);
  }

 protected:
  typename std::
      conditional_t<FuncExpr::is_leaf, const FuncExpr&, const FuncExpr>
          m_func;
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& m_u;
};

/**
 * @brief Factory function for FeExpressionGradContrBlock.
 *
 * Builds the bilinear expression F . grad(v_k) * u_l for the single
 * (TestComp, TrialComp) component block. TestComp and TrialComp must be
 * specified explicitly; all other template parameters are deduced from
 * grad_v and u.
 *
 * Typical use (off-diagonal block k=0, l=1):
 *   auto wf = fe::grad_contr_block<0, 1>(A_expr, fe::grad(v), u);
 *
 * @param func    Dim-vector expression for F(x).
 * @param grad_v  Gradient of the vector test function. Provides type info.
 * @param u       Vector trial function. Must match grad_v's component range.
 * @return        FeExpressionGradContrBlock instance ready for integration.
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t Dim,
    typename FuncExpr,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    typename FeSpace>
auto grad_contr_block(
    const FeExpressionBase<Dim, FuncExpr>& func,
    const FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>&
        grad_v,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u) {
  return FeExpressionGradContrBlock<
      TestComp, TrialComp, IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr>(
      *static_cast<const FuncExpr*>(&func), grad_v, u);
}

//////////////////////////////////////////////////////////////////////////////
// FeExpressionInnerBlock: single (test component k, trial component l)
// block bilinear expression of the form c(x) * u_l * v_k. Designed for
// matrix-valued face fluxes in linearised hyperbolic systems.
//////////////////////////////////////////////////////////////////////////////

/**
 * @class FeExpressionInnerBlock
 * @brief Single-block bilinear expression
 *        @f$ c(x) \, u_l \, v_k @f$, where @f$ k @f$ = @c TestComp and
 *        @f$ l @f$ = @c TrialComp.
 *
 * Face-side analogue of @ref FeExpressionGradContrBlock for matrix-valued
 * couplings between two components of a vector FE function. Selects exactly
 * one @c (TestComp, TrialComp) entry of a coefficient matrix at integration
 * time; every other @c (I,J) block returns @c void() and is skipped by the
 * integrator.
 *
 * Typical use case --- a numerical flux split for a hyperbolic system with
 * flux Jacobian @f$ A(n) @f$:
 * @code
 *   // Assemble entry (k, l) of (1/2) * |A(n)| * (U^- - U^+) on a face.
 *   auto coeff_kl = (0.5 * c) * n_x * n_x;     // scalar coefficient expr
 *   auto wf_diss_kl_diag  = -coeff_kl * fe::inner_block<k, l>(U, V);
 *   auto wf_diss_kl_neigh =  coeff_kl * fe::inner_block<k, l>(U, fe::neigh(V));
 * @endcode
 *
 * Sum 9 such block expressions to obtain the full @f$ A^{\pm}(n) @f$ flux,
 * or 4 + 5 to obtain a central + dissipation form.
 *
 * @note @c evaluatePoly / @c evaluatePolyCoef return @c void(); this
 *       expression supports the simplexify (quadrature-based) integrator
 *       only. Same restriction as @ref FeExpressionGradContrBlock.
 *
 * @tparam TestComp   Test  component index @f$ k @f$
 *                    (absolute, within [@p IndexBegin, @p IndexEnd)).
 * @tparam TrialComp  Trial component index @f$ l @f$
 *                    (absolute, within [@p IndexBegin, @p IndexEnd)).
 * @tparam IndexBegin First component index of the function-space range.
 * @tparam IndexEnd   One past the last component index.
 * @tparam Dim        Spatial dimension.
 * @tparam FeSpace    FE space type.
 * @tparam CoeffExpr  Expression type for the scalar coefficient @f$ c(x) @f$.
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    typename CoeffExpr>
class FeExpressionInnerBlock : public FeExpressionBase<
                                   Dim,
                                   FeExpressionInnerBlock<
                                       TestComp,
                                       TrialComp,
                                       IndexBegin,
                                       IndexEnd,
                                       Dim,
                                       FeSpace,
                                       CoeffExpr>> {
  static_assert(
      IndexBegin <= TestComp && TestComp < IndexEnd,
      "TestComp must be within [IndexBegin, IndexEnd)");
  static_assert(
      IndexBegin <= TrialComp && TrialComp < IndexEnd,
      "TrialComp must be within [IndexBegin, IndexEnd)");

 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsBilinear;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  /**
   * @brief Construct from a scalar coefficient expression and a vector
   *        trial / test pair.
   *
   * @param coeff Scalar coefficient expression @f$ c(x) @f$.
   * @param u     Vector trial function.
   * @param v     Vector test  function.  Stored only for type deduction
   *              (component range); basis values are read from
   *              @c fe_values at integration time.
   */
  FeExpressionInnerBlock(
      const CoeffExpr& coeff,
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u,
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>& /*v*/)
      : m_coeff(coeff), m_u(u) {}

  constexpr const auto& feSpace() const { return m_u.feSpace(); }

  /**
   * @brief Evaluate the @c (J, I) block contribution at quadrature point
   *        @p q.
   *
   * @c J is the trial component (col block) and @c I is the test  component
   * (row block) selected by the integrator's outer loop. The integrator
   * accumulates
   * @code
   *   row = i_basis * nblocks + I
   *   col = j_basis * nblocks + J
   * @endcode
   * This expression fires only when @c (J, I) @c == @c (TrialComp,
   * TestComp). All other pairs return @c void().
   *
   * Returns @f$ c(x_q) \cdot \phi_i(q) \cdot \phi_j(q) @f$ for the active
   * pair, which the integrator then multiplies by the quadrature weight to
   * accumulate the local matrix entry.
   *
   * @tparam J  Trial component index (compile-time constant).
   * @tparam I  Test  component index (compile-time constant).
   */
  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    if constexpr (J == TrialComp && I == TestComp) {
      using TypeEvalCoeff =
          decltype(m_coeff.template evaluate<J, I>(fe_values, j, i, q));
      if constexpr (std::is_same_v<TypeEvalCoeff, void>) {
        return void();
      } else {
        return m_coeff.template evaluate<J, I>(fe_values, j, i, q) *
               fe_values.getShapeEval()(i, q) *
               fe_values.getShapeEval()(j, q);
      }
    } else {
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateValues | m_coeff.computeUpdateFlags();
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_coeff.computeOrder();
  }

  /// @brief Not implemented: simplexify integrator only. Returns void().
  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }

  /// @brief Not implemented: simplexify integrator only. Returns void().
  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    return void();
  }

  /// @brief Forward precompute to the coefficient expression.
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_coeff.precompute(fe_values, cells);
  }

 protected:
  typename std::
      conditional_t<CoeffExpr::is_leaf, const CoeffExpr&, const CoeffExpr>
          m_coeff;
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& m_u;
};

/**
 * @brief Factory function for @ref FeExpressionInnerBlock.
 *
 * Builds the bilinear expression
 * @f$ c(x) \, u_l \, v_k @f$ for the single (@c TestComp, @c TrialComp)
 * block. @c TestComp and @c TrialComp must be specified explicitly; the
 * remaining template parameters are deduced from @p u and @p v.
 *
 * Typical use (off-diagonal block @c k=0, @c l=1, e.g. one entry of an
 * SWE Godunov flux Jacobian split):
 * @code
 *   auto wf = fe::inner_block<0, 1>(coeff_expr, u, v);
 * @endcode
 *
 * @param coeff Scalar coefficient expression @f$ c(x) @f$.
 * @param u     Vector trial function.
 * @param v     Vector test  function. Must share the component range of
 *              @p u.
 * @return      @ref FeExpressionInnerBlock instance ready for integration.
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t Dim,
    typename CoeffExpr,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    typename FeSpace>
auto inner_block(
    const FeExpressionBase<Dim, CoeffExpr>& coeff,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>& v) {
  return FeExpressionInnerBlock<
      TestComp, TrialComp, IndexBegin, IndexEnd, Dim, FeSpace, CoeffExpr>(
      *static_cast<const CoeffExpr*>(&coeff), u, v);
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_VECTOR_HPP_
