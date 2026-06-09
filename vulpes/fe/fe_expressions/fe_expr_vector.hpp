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
#include "vulpes/utils/eigen.hpp"

/**
 * @file fe_expr_vector.hpp
 * @brief Bilinear/linear expressions for vector-valued FE spaces.
 *
 * Provides composable weak-form building blocks used to assemble systems whose
 * trial and test functions are vector-valued (multi-component) FE
 * functions:
 *
 *  - @ref vulpes::fe::FeExpressionGradContr "FeExpressionGradContr" /
 *    @ref vulpes::fe::grad_contr "grad_contr": diagonal sum.
 *    Two overloads controlled by the @c GradOnTest template parameter:
 *      - @c GradOnTest=true  (default):
 *        @f$ \sum_k \int_K F \cdot \nabla v_k \, u_k \, dK @f$
 *        -- gradient on TEST.  Usage: @c grad_contr(F, grad(v), u)
 *      - @c GradOnTest=false (adjoint):
 *        @f$ \sum_k \int_K v_k \, F \cdot \nabla u_k \, dK @f$
 *        -- gradient on TRIAL. Usage: @c grad_contr(F, v, grad(u))
 *
 *  - @ref vulpes::fe::FeExpressionGradContrBlock "FeExpressionGradContrBlock" /
 *    @ref vulpes::fe::grad_contr_block "grad_contr_block": single off-diagonal
 *    @f$ (k,l) @f$ block.  Same two overloads:
 *      - @c GradOnTest=true  (default):
 *        @f$ \int_K F \cdot \nabla v_k \, u_l \, dK @f$.
 *        Usage: @c grad_contr_block<k,l>(F, grad(v), u)
 *      - @c GradOnTest=false (adjoint):
 *        @f$ \int_K v_k \, F \cdot \nabla u_l \, dK @f$.
 *        Usage: @c grad_contr_block<k,l>(F, v, grad(u))
 *    The trial-gradient form assembles @f$ T_{ij} = \int_K \phi_i \, F \cdot
 *    \nabla \phi_j \, dK @f$ directly -- no IBP, no face terms.  This is the
 *    transpose of the test-gradient stiffness and is needed for the L2
 *    projection of the curl of a vector field, or the adjoint stiffness
 *    in a coupled multi-component system.
 *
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
 * @brief General bilinear expression: diagonal sum over component blocks
 * (I == J only).  Two forms selected by @c GradOnTest:
 *
 *   @c GradOnTest=true  (default):  sum_I int_K F(x) . grad(v_I) * u_I dK
 *   @c GradOnTest=false (adjoint):  sum_I int_K v_I * F(x) . grad(u_I) dK
 *
 * where F is a Dim-vector expression, v_I / u_I are the I-th components of
 * the vector test / trial function.
 *
 * Only diagonal component blocks (trial component J == test component I)
 * are nonzero. Off-diagonal blocks return void and are skipped by the
 * integrator, producing a block-diagonal structure in the local matrix.
 *
 * Typical use (advection volume term, gradient on test):
 *   auto wf = fe::grad_contr(c_expr, fe::grad(v), u);
 *
 * Typical use (adjoint advection, gradient on trial):
 *   auto wf = fe::grad_contr(c_expr, v, fe::grad(u));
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
 * @tparam GradOnTest  true = gradient on test function (default);
 *                     false = gradient on trial function (adjoint form).
 */
template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    typename FuncExpr,
    bool GradOnTest = true>
class FeExpressionGradContr : public FeExpressionBase<
                                  Dim,
                                  FeExpressionGradContr<
                                      IndexBegin,
                                      IndexEnd,
                                      Dim,
                                      FeSpace,
                                      FuncExpr,
                                      GradOnTest>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsBilinear;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  /**
   * @brief Construct from a Dim-vector flux expression and the FE space.
   *
   * The factory functions extract the FE space from the non-gradient argument
   * (u for GradOnTest=true, v for GradOnTest=false) and pass it here. The
   * gradient wrapper is used only for factory overload resolution and is not
   * stored; gradient values are read directly from fe_values at integration
   * time.
   *
   * @param func     Dim-vector expression F(x).
   * @param fe_space FE space (same for both test and trial in DG).
   */
  FeExpressionGradContr(const FuncExpr& func, const FeSpace& fe_space)
      : m_func(func), m_fe_space(fe_space) {}

  constexpr const auto& feSpace() const { return m_fe_space; }

  /**
   * @brief Evaluate the (J, I) block contribution at quadrature point q.
   *
   * J = D % nblocks is the trial component (col block index).
   * I = D / nblocks is the test  component (row block index).
   * The integrator accumulates:
   *   row = i_basis * nblocks + I
   *   col = j_basis * nblocks + J
   *
   * Returns void for J != I (off-diagonal blocks, skipped by the integrator)
   * and for components outside [IndexBegin, IndexEnd).
   *
   * GradOnTest=true:   F(x_q) . grad(phi_i) * phi_j   (gradient on test  i)
   * GradOnTest=false:  phi_i * F(x_q) . grad(phi_j)   (gradient on trial j)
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
      using TypeEvalFunc =
          decltype(m_func.template evaluate<J, I>(fe_values, j, i, q));
      if constexpr (std::is_same_v<TypeEvalFunc, void>) {
        return void();
      } else {
        if constexpr (GradOnTest) {
          // F(q) . grad(phi_i) * phi_j  --  gradient on test index i
          return m_func.template evaluate<J, I>(fe_values, j, i, q)
                     .dot(fe_values.getGradEval()(i, q)) *
                 fe_values.getShapeEval()(j, q);
        } else {
          // phi_i * F(q) . grad(phi_j)  --  gradient on trial index j
          return fe_values.getShapeEval()(i, q) *
                 m_func.template evaluate<J, I>(fe_values, j, i, q)
                     .dot(fe_values.getGradEval()(j, q));
        }
      }
    } else {
      // Component I outside [IndexBegin, IndexEnd): not active.
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    // Requires shape values (for u/v), gradients (for grad v or grad u), and
    // whatever flags F needs (typically quadrature point coordinates).
    return UpdateGradients | UpdateValues | m_func.computeUpdateFlags();
  }

  constexpr std::size_t computeOrder() const {
    // Integrand: F(x) . grad(basis_p) * basis_q  where one carries a gradient
    // (order p-1) and the other the full basis (order p).
    const std::size_t basis_order = m_fe_space.order();
    const std::size_t grad_order = (basis_order > 0) ? (basis_order - 1) : 0;
    return m_func.computeOrder() + basis_order + grad_order;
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
  const FeSpace& m_fe_space;
};

/**
 * @brief Factory function for FeExpressionGradContr with gradient on TEST
 * (default, GradOnTest=true).
 *
 * Builds: sum_I int_K F . grad(v_I) * u_I dK
 *
 * Template parameters IndexBegin, IndexEnd, Dim, and FeSpace are deduced
 * from the grad_v and u arguments, which must share the same component
 * range and FE space.
 *
 * Typical use:
 *   auto wf = fe::grad_contr(c_expr, fe::grad(v), u);
 *
 * @param func    Dim-vector expression for F(x).
 * @param grad_v  Gradient of the vector test function. Provides type info
 *                for overload resolution; not stored.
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
    /*grad_v*/,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u) {
  return FeExpressionGradContr<
      IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr, true>(
      *static_cast<const FuncExpr*>(&func), u.feSpace());
}

/**
 * @brief Factory function for FeExpressionGradContr with gradient on TRIAL
 * (adjoint form, GradOnTest=false).
 *
 * Builds: sum_I int_K v_I * F . grad(u_I) dK
 *
 * Assembles the adjoint stiffness T_{ij} = int_K phi_i * F . grad(phi_j) dK
 * directly -- no integration-by-parts, no face terms.
 *
 * Typical use:
 *   auto wf = fe::grad_contr(c_expr, v, fe::grad(u));
 *
 * @param func    Dim-vector expression for F(x).
 * @param v       Vector test function. Must match grad_u's component range.
 * @param grad_u  Gradient of the vector trial function. Provides type info
 *                for overload resolution; not stored.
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
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>& v,
    const FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>&
    /*grad_u*/) {
  return FeExpressionGradContr<
      IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr, false>(
      *static_cast<const FuncExpr*>(&func), v.feSpace());
}

// ============================================================================
// FeExpressionGradTest: physical gradient of a scalar/vector test function
// ============================================================================

/**
 * @class FeExpressionGradTest
 * @brief Linear expression returning the physical gradient of the test basis
 * function as a Dim-vector at each quadrature point.
 *
 * This is a general primitive: it exposes grad(phi_i)(q) as an IsLinearTest
 * coefficient vector so that any IsNothing coefficient expression F can be
 * contracted with it via the existing fe::inner:
 *
 * @code
 *   auto wf = fe::inner(F, fe::grad_test(phi));
 *   // F: IsNothing Dim-vector coefficient
 *   // phi: scalar TestFunction<FeSpace, IndexBegin, IndexEnd>
 *   // inner(IsNothing, IsLinearTest) -> IsLinearTest scalar
 * @endcode
 *
 * Examples:
 *   divergence form:           inner(make_vec(a*p, a*q), grad_test(phi))
 *   scalar potential (x-comp): inner(make_vec(-B, 0),    grad_test(phi_x))
 *   scalar potential (y-comp): inner(make_vec(0,  -B),   grad_test(phi_y))
 *
 * Uses fe_values.getGradEval()(i, q) -- the same physical-gradient accessor
 * used by FeGradProjectionExpr. Requires UpdateGradients.
 *
 * @tparam IndexBegin First field component index (inclusive).
 * @tparam IndexEnd   One-past-last field component index.
 * @tparam Dim        Spatial dimension.
 * @tparam FeSpace    FE space type.
 */
template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace>
class FeExpressionGradTest
    : public FeExpressionBase<
          Dim,
          FeExpressionGradTest<IndexBegin, IndexEnd, Dim, FeSpace>> {
 public:
  using OutputType = Eigen::Vector<double, Dim>;
  using FeSpaceType = FeSpace;
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsLinearTest;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  explicit FeExpressionGradTest(const FeSpace& fe_space)
      : m_fe_space(fe_space) {}

  constexpr const auto& feSpace() const { return m_fe_space; }

  /**
   * @brief Return the physical gradient of test basis i at quadrature point q.
   *
   * Returns void() for component I outside [IndexBegin, IndexEnd) so the
   * integrator skips inactive blocks.
   *
   * @tparam J Trial component index (unused; kept for uniform interface).
   * @tparam I Test  component index (compile-time constant).
   */
  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t /*j*/,
      std::size_t i,
      std::size_t q) const {
    if constexpr (IndexBegin <= I && I < IndexEnd) {
      return OutputType{fe_values.getGradEval()(i, q)};
    } else {
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateGradients;
  }

  constexpr std::size_t computeOrder() const {
    return m_fe_space.order() > 0 ? m_fe_space.order() - 1 : 0;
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
  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const FeSpace& m_fe_space;
};

/**
 * @brief Factory for FeExpressionGradTest: physical gradient of a test
 * function, returned as an IsLinearTest Dim-vector expression.
 *
 * Template parameters are deduced from the test function argument.
 *
 * @param phi Test function (scalar or vector) from which the FE space and
 *            component range are deduced.
 * @return FeExpressionGradTest wrapping the same FE space as @p phi.
 */
template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace>
FeExpressionGradTest<IndexBegin, IndexEnd, Dim, FeSpace> grad_test(
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>& phi) {
  return FeExpressionGradTest<IndexBegin, IndexEnd, Dim, FeSpace>(
      phi.feSpace());
}

// ============================================================================
// FeExpressionGradContrBlock: single (test component k, trial component l)
// ============================================================================

/**
 * @class FeExpressionGradContrBlock
 * @brief Bilinear expression for a single (test, trial) component block.
 * Two forms selected by @c GradOnTest:
 *
 *   @c GradOnTest=true  (default): int_K F(x) . grad(v_k) * u_l dK
 *   @c GradOnTest=false (adjoint): int_K v_k * F(x) . grad(u_l) dK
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
 * The trial-gradient form (GradOnTest=false) assembles the adjoint stiffness:
 *   T_{ij} = int_K phi_i * F . grad(phi_j) dK
 * which equals the transpose of the test-gradient form -- no IBP, no face
 * terms. Needed when the adjoint stiffness
 *   T_{ij} = int_K phi_i * F . grad(phi_j) dK
 * is required directly:
 *   wf_kl = fe::grad_contr_block<k, l>(F_expr, v, fe::grad(u));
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
 * @tparam GradOnTest true = gradient on test function (default);
 *                    false = gradient on trial function (adjoint form).
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    typename FuncExpr,
    bool GradOnTest = true>
class FeExpressionGradContrBlock : public FeExpressionBase<
                                       Dim,
                                       FeExpressionGradContrBlock<
                                           TestComp,
                                           TrialComp,
                                           IndexBegin,
                                           IndexEnd,
                                           Dim,
                                           FeSpace,
                                           FuncExpr,
                                           GradOnTest>> {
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
   * @brief Construct from a Dim-vector flux expression and the FE space.
   *
   * The factory functions extract the FE space from the non-gradient argument
   * (u for GradOnTest=true, v for GradOnTest=false) and pass it here. The
   * gradient wrapper is used only for factory overload resolution and is not
   * stored; gradient values are read directly from fe_values at integration
   * time.
   *
   * @param func     Dim-vector expression F(x).
   * @param fe_space FE space (same for both test and trial in DG).
   */
  FeExpressionGradContrBlock(const FuncExpr& func, const FeSpace& fe_space)
      : m_func(func), m_fe_space(fe_space) {}

  constexpr const auto& feSpace() const { return m_fe_space; }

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
   * GradOnTest=true:   F(x_q) . grad(phi_i) * phi_j   (gradient on test  i)
   * GradOnTest=false:  phi_i * F(x_q) . grad(phi_j)   (gradient on trial j)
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
        if constexpr (GradOnTest) {
          // F(q) . grad(phi_i) * phi_j  --  gradient on test index i
          return m_func.template evaluate<J, I>(fe_values, j, i, q)
                     .dot(fe_values.getGradEval()(i, q)) *
                 fe_values.getShapeEval()(j, q);
        } else {
          // phi_i * F(q) . grad(phi_j)  --  gradient on trial index j
          return fe_values.getShapeEval()(i, q) *
                 m_func.template evaluate<J, I>(fe_values, j, i, q)
                     .dot(fe_values.getGradEval()(j, q));
        }
      }
    } else {
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateGradients | UpdateValues | m_func.computeUpdateFlags();
  }

  constexpr std::size_t computeOrder() const {
    return m_fe_space.order() + m_func.computeOrder();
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
  // Store leaf expressions by reference (their copy constructors are deleted),
  // and non-leaf expressions by value (copy propagates the internal
  // references).
  typename std::
      conditional_t<FuncExpr::is_leaf, const FuncExpr&, const FuncExpr>
          m_func;
  const FeSpace& m_fe_space;
};

/**
 * @brief Factory function for FeExpressionGradContrBlock with gradient on
 * TEST (default, GradOnTest=true).
 *
 * Builds the bilinear expression F . grad(v_k) * u_l for the single
 * (TestComp, TrialComp) component block. TestComp and TrialComp must be
 * specified explicitly; all other template parameters are deduced from
 * grad_v and u.
 *
 * Assembles: S_{ij} = int_K F . grad(phi_i) * phi_j dK
 *
 * Typical use (off-diagonal block k=0, l=1):
 *   auto wf = fe::grad_contr_block<0, 1>(A_expr, fe::grad(v), u);
 *
 * @param func    Dim-vector expression for F(x).
 * @param grad_v  Gradient of the vector test function. Provides type info
 *                for overload resolution; not stored.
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
    /*grad_v*/,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u) {
  return FeExpressionGradContrBlock<
      TestComp, TrialComp, IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr, true>(
      *static_cast<const FuncExpr*>(&func), u.feSpace());
}

/**
 * @brief Factory function for FeExpressionGradContrBlock with gradient on
 * TRIAL (adjoint form, GradOnTest=false).
 *
 * Builds the bilinear expression v_k * F . grad(u_l) for the single
 * (TestComp, TrialComp) component block. TestComp and TrialComp must be
 * specified explicitly; all other template parameters are deduced from
 * v and grad_u.
 *
 * Assembles: T_{ij} = int_K phi_i * F . grad(phi_j) dK
 * This is the transpose of the test-gradient stiffness -- no IBP, no face
 * terms.
 *
 * Typical use (off-diagonal block k=0, l=1):
 *   auto wf = fe::grad_contr_block<0, 1>(A_expr, v, fe::grad(u));
 *
 * @param func    Dim-vector expression for F(x).
 * @param v       Vector test function. Must match grad_u's component range.
 * @param grad_u  Gradient of the vector trial function. Provides type info
 *                for overload resolution; not stored.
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
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, true>& v,
    const FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>&
    /*grad_u*/) {
  return FeExpressionGradContrBlock<
      TestComp, TrialComp, IndexBegin, IndexEnd, Dim, FeSpace, FuncExpr, false>(
      *static_cast<const FuncExpr*>(&func), v.feSpace());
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
 * The test argument @p v may be either an own-cell @c FeExpressionFunc or
 * a neighbour-cell @c FeExpressionNeighborFunc (obtained via
 * @c fe::neigh). When the latter is supplied the basis values are read
 * from @c fe_values.neighValues() automatically --- the implementation
 * delegates to the sub-expression's @c evaluate, reusing the same routing
 * that @c FeExpressionInner already relies on for face neighbour terms.
 *
 * Typical use case --- a numerical flux split for a hyperbolic system with
 * flux Jacobian @f$ A(n) @f$:
 * @code
 *   // Diagonal and neighbour parts of entry (k, l) of A(n) on a face.
 *   auto coeff_kl       = (0.5 * c) * n_x * n_x;
 *   auto wf_diag_kl     = -fe::inner_block<k, l>(coeff_kl, U, V);
 *   auto wf_neigh_kl    =  fe::inner_block<k, l>(coeff_kl, U, fe::neigh(V));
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
 * @tparam VExpr      Expression type for the test side; typically either a
 *                    @c FeExpressionFunc<...,true> (own test) or a
 *                    @c FeExpressionNeighborFunc<...,true> (neighbour test).
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    typename CoeffExpr,
    typename VExpr>
class FeExpressionInnerBlock : public FeExpressionBase<
                                   Dim,
                                   FeExpressionInnerBlock<
                                       TestComp,
                                       TrialComp,
                                       IndexBegin,
                                       IndexEnd,
                                       Dim,
                                       FeSpace,
                                       CoeffExpr,
                                       VExpr>> {
  static_assert(
      IndexBegin <= TestComp && TestComp < IndexEnd,
      "TestComp must be within [IndexBegin, IndexEnd)");
  static_assert(
      IndexBegin <= TrialComp && TrialComp < IndexEnd,
      "TrialComp must be within [IndexBegin, IndexEnd)");
  static_assert(
      VExpr::k_index_begin == IndexBegin && VExpr::k_index_end == IndexEnd,
      "V test expression must share the component range of U");

 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsBilinear;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  /**
   * @brief Construct from a scalar coefficient expression, vector trial,
   *        and vector test.
   *
   * @param coeff Scalar coefficient expression @f$ c(x) @f$.
   * @param u     Vector trial function (own cell).
   * @param v     Vector test  function. May be own (FeExpressionFunc) or
   *              neighbour (FeExpressionNeighborFunc).
   */
  FeExpressionInnerBlock(
      const CoeffExpr& coeff,
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u,
      const VExpr& v)
      : m_coeff(coeff), m_u(u), m_v(v) {}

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
   * pair, where @f$ \phi_i @f$ is taken from @p v (own or neighbour cell
   * depending on @c VExpr) and @f$ \phi_j @f$ from @p u (own cell). Basis
   * values are obtained by delegating to the sub-expressions' own
   * @c evaluate so that neighbour routing is preserved.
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
        const auto coeff_val =
            m_coeff.template evaluate<J, I>(fe_values, j, i, q);
        const auto u_eval = m_u.template evaluate<J, I>(fe_values, j, i, q);
        const auto v_eval = m_v.template evaluate<J, I>(fe_values, j, i, q);
        return coeff_val * scalarFromBasis(u_eval) * scalarFromBasis(v_eval);
      }
    } else {
      return void();
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_coeff.computeUpdateFlags() | m_u.computeUpdateFlags() |
           m_v.computeUpdateFlags();
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder() + m_coeff.computeOrder();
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

  /// @brief Forward precompute to all sub-expressions (coeff, u, v).
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_coeff.precompute(fe_values, cells) &&
           m_u.precompute(fe_values, cells) && m_v.precompute(fe_values, cells);
  }

 private:
  /// @brief Extract the scalar shape value from the result of a basis
  /// expression's @c evaluate.
  ///
  /// For scalar FE spaces ( @c k_n_comp == 1 ) the result is already a
  /// @c double. For vector FE spaces evaluate returns
  /// @c EigenVulpes::OneComponentVector<D> whose @c value() carries the
  /// underlying @f$ \phi(q) @f$.
  static constexpr double scalarFromBasis(double x) { return x; }
  template <Eigen::Index Idx, typename Scalar, Eigen::Index Size>
  static constexpr double scalarFromBasis(
      const EigenVulpes::OneComponentVector<Idx, Scalar, Size>& v) {
    return static_cast<double>(v.value());
  }

 protected:
  typename std::
      conditional_t<CoeffExpr::is_leaf, const CoeffExpr&, const CoeffExpr>
          m_coeff;
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& m_u;
  typename std::conditional_t<VExpr::is_leaf, const VExpr&, const VExpr> m_v;
};

/**
 * @brief Factory function for @ref FeExpressionInnerBlock.
 *
 * Builds the bilinear expression
 * @f$ c(x) \, u_l \, v_k @f$ for the single (@c TestComp, @c TrialComp)
 * block. @c TestComp and @c TrialComp must be specified explicitly; the
 * remaining template parameters are deduced from @p u and @p v.
 *
 * The test argument @p v may be either a regular vector test function
 * ( @c FeExpressionFunc<...,true> ) or its neighbour-side wrapper
 * ( @c FeExpressionNeighborFunc<...,true> obtained via @c fe::neigh ).
 *
 * Typical use (off-diagonal coupling between two field components,
 * e.g. one entry of a flux Jacobian split):
 * @code
 *   auto wf_diag  = fe::inner_block<0, 1>(coeff_expr, u, v);
 *   auto wf_neigh = fe::inner_block<0, 1>(coeff_expr, u, fe::neigh(v));
 * @endcode
 *
 * @param coeff Scalar coefficient expression @f$ c(x) @f$.
 * @param u     Vector trial function (own cell).
 * @param v     Vector test  function. Own or neighbour; must share the
 *              component range of @p u.
 * @return      @ref FeExpressionInnerBlock instance ready for integration.
 */
template <
    std::size_t TestComp,
    std::size_t TrialComp,
    std::size_t Dim,
    typename CoeffExpr,
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    typename FeSpace,
    typename VExpr>
auto inner_block(
    const FeExpressionBase<Dim, CoeffExpr>& coeff,
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, false>& u,
    const FeExpressionBase<Dim, VExpr>& v) {
  return FeExpressionInnerBlock<
      TestComp, TrialComp, IndexBegin, IndexEnd, Dim, FeSpace, CoeffExpr,
      VExpr>(
      *static_cast<const CoeffExpr*>(&coeff), u,
      *static_cast<const VExpr*>(&v));
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_VECTOR_HPP_
