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

// Author: Emanuele Caruso <emanuele1.caruso@mail.polimi.it>
// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#ifndef VULPES_ASSEMBLE_DG_UTILS_HPP_
#define VULPES_ASSEMBLE_DG_UTILS_HPP_

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/pcout.hpp"

namespace vulpes {
namespace assemble {
namespace dg {

/**
 * @brief Square root of a quantity that is non-negative in exact arithmetic
 * (squared norms, quadratic forms).
 * @param x The value whose square root is taken
 * @param tol Negative values above -tol are treated as roundoff and clamped to
 * zero; below -tol a warning is printed
 * @return sqrt(max(x, 0)), or NaN if x is NaN
 * @note NaN is propagated on purpose: std::max(0.0, NaN) would return 0 and
 * hide a diverged solution behind a zero error.
 */
inline double sqrtNonNegative(double x, double tol = 1e-12) {
  if (std::isnan(x)) {
    return x;
  }
  if (x < -tol) {
    pcout << "Warning: square root of negative value " << x << std::endl;
  }
  return std::sqrt(std::max(x, 0.0));
}

/**
 * @brief compute the total DG error by combining the H1 semi-norm error and the
 * jump error.
 * @param errH1int the H1 semi-norm error
 * @param errJump
 * @return
 */
inline double computeDGError(double errH1int, double errJump) {
  return sqrtNonNegative(errH1int * errH1int + errJump * errJump);
}

/**
 * @brief Integrate a scalar finite element expression over the entire domain
 * @tparam MeshType Type of the mesh
 * @tparam FeSpaceType Type of the finite element space
 * @tparam ExprType Type of the FE expression to integrate
 * @param mesh The computational mesh
 * @param cell_manager The cell manager containing mesh and FE space information
 * @param expression The scalar FE expression to integrate (e.g., f(x), (u_h -
 * u_exact)^2)
 * @param quad_degree Polynomial degree integrated exactly by the simplex rule;
 * defaults to 1 + expression.computeOrder(). Warns above the tabled rules,
 * where Grundmann-Moeller rules amplify roundoff.
 * @return The integral of the expression over the domain
 * @note Uses ScalarExpressionIntegrator which mirrors
 * WeakFormIntegratorSimplexify's simplification and quadrature infrastructure
 * but evaluates expressions directly as scalars.
 */
template <typename MeshType, typename FeSpaceType, typename ExprType>
double integrateFeExpression(
    const MeshType& mesh,
    assemble::CellManager<MeshType, FeSpaceType>& cell_manager,
    const ExprType& expression,
    std::optional<uint32_t> quad_degree = std::nullopt) {
  constexpr std::size_t Dim = MeshType::self_dim;
  constexpr std::size_t max_tabled = Dim == 3
                                         ? qrule::num_tetrahedron_tabled_rules
                                         : qrule::num_triangle_tabled_rules;
  const uint32_t degree = quad_degree.value_or(
      static_cast<uint32_t>(1 + expression.computeOrder()));
  if (Dim > 1 && degree > max_tabled) {
    pcout << "Warning: quadrature degree " << degree
          << " is above the tabled simplex rules" << std::endl;
  }
  assemble::ScalarExpressionIntegrator<MeshType, FeSpaceType, ExprType>
      integrator(mesh, cell_manager, expression, degree);
  double result = integrator.integrate();
  if constexpr (MeshType::parallel()) {
    MPI_Allreduce(
        MPI_IN_PLACE, &result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
  return result;
}

/**
 * @brief Compute the L2 error integral between a numerical solution and an
 * exact expression
 * @tparam MeshType Type of the mesh
 * @tparam FeSpaceType Type of the finite element space
 * @tparam DofHandlerType Type of the DOF handler
 * @tparam ExprType Type of the FE expression (exact solution)
 * @param mesh The computational mesh
 * @param cell_manager The cell manager
 * @param dof_handler The DOF handler for the numerical solution
 * @param u_h The numerical solution vector (DOF coefficients)
 * @param u_exact_expr The exact solution as an FE expression
 * @param quad_degree Polynomial degree integrated exactly by the simplex rule;
 * defaults to 1 + the order of the integrand, at least 2p + 7 (exact solution
 * declared of order p + 3)
 * @return The L2 error: sqrt(integral_Omega (u_h - u_exact)^2 dx)
 * @note This integrates the squared difference between the numerical solution
 *       and the exact expression, then returns the square root to get the L2
 * norm.
 */
template <
    typename MeshType,
    typename FeSpaceType,
    typename DofHandlerType,
    typename ExprType>
double computeL2Error(
    const MeshType& mesh,
    assemble::CellManager<MeshType, FeSpaceType>& cell_manager,
    const DofHandlerType& dof_handler,
    const la::Vector& u_h,
    const ExprType& u_exact_expr,
    std::optional<uint32_t> quad_degree = std::nullopt) {
  constexpr std::size_t Dim = MeshType::self_dim;
  // Create the numerical solution as an FE expression
  fe::FeExactExpressionFeProjection<Dim, FeSpaceType, DofHandlerType> u_h_expr(
      u_h, cell_manager.getFeSpace(), dof_handler);

  // Form the difference expression: (u_h - u_exact)
  auto diff_expr = u_h_expr - u_exact_expr;

  // Form the squared difference: (u_h - u_exact)^2
  auto diff_squared = diff_expr * diff_expr;

  // Integrate the squared difference over the domain
  const std::size_t p = cell_manager.getFeSpace().order();
  double l2_error_squared = integrateFeExpression(
      mesh, cell_manager, diff_squared,
      quad_degree.value_or(
          std::max(1 + diff_squared.computeOrder(), 2 * p + 7)));

  // Return the L2 error (square root of the integral)
  return sqrtNonNegative(l2_error_squared);
}

/**
 * @brief Compute the H1 semi-norm error integral between a numerical solution
 * and an exact gradient
 * @tparam MeshType Type of the mesh
 * @tparam FeSpaceType Type of the finite element space
 * @tparam DofHandlerType Type of the DOF handler
 * @tparam ExprType Type of the FE expression (exact gradient solution)
 * @param mesh The computational mesh
 * @param cell_manager The cell manager
 * @param dof_handler The DOF handler for the numerical solution
 * @param u_h The numerical solution vector (DOF coefficients)
 * @param grad_u_exact_expr The exact solution gradient as an FE expression
 * @param quad_degree Polynomial degree integrated exactly by the simplex rule;
 * defaults to 1 + the order of the integrand, at least 2p + 7 (exact solution
 * declared of order p + 3)
 * @return The H1 semi-norm error: sqrt(integral_Omega |grad(u_h) -
 * grad(u_exact)|^2 dx)
 */
template <
    typename MeshType,
    typename FeSpaceType,
    typename DofHandlerType,
    typename ExprType>
double computeH1SemiError(
    const MeshType& mesh,
    assemble::CellManager<MeshType, FeSpaceType>& cell_manager,
    const DofHandlerType& dof_handler,
    const la::Vector& u_h,
    const ExprType& grad_u_exact_expr,
    std::optional<uint32_t> quad_degree = std::nullopt) {
  constexpr std::size_t Dim = MeshType::self_dim;

  fe::FeGradProjectionExpr<Dim, FeSpaceType, DofHandlerType> grad_uh_expr(
      u_h, cell_manager.getFeSpace(), dof_handler);

  auto diff_expr = grad_uh_expr - grad_u_exact_expr;
  auto diff_squared = fe::inner(diff_expr, diff_expr);

  const std::size_t p = cell_manager.getFeSpace().order();
  double h1_semi_error_squared = integrateFeExpression(
      mesh, cell_manager, diff_squared,
      quad_degree.value_or(
          std::max(1 + diff_squared.computeOrder(), 2 * p + 7)));

  return sqrtNonNegative(h1_semi_error_squared);
}

/**
 * @brief Compute the total Jump error that is: sqrt(u_h^T matrix u_h).
          This is used only when the provided problem has homogeneous
          Dirichlet boundary conditions.
 * @tparam MeshType Type of the mesh
 * @param dof_handler The dof handler associated to the discrete solution
 * @param u_h The discrete solution vector
 * @param matrix The matrix used to compute the error norm
 * @return The jump error
 */
template <typename MeshType>
double computeJumpError(
    const dofs::DofHandler<MeshType>& dof_handler,
    const la::Vector& u_h,
    const la::SparseMatrix& matrix) {
  la::Vector temp(dof_handler, u_h.getBlockSize());
  matrix.vmult(u_h, temp);  // temp = matrix * u_h
  return sqrtNonNegative(la::dot(u_h, temp));
}

/**
 * @brief Create a penalty expression for DG methods
 * @tparam Dim Dimension of the problem
 * @param order Order of the polynomial basis
 * @param gamma Penalty parameter
 * @return Finite element expression containing the penalty value
 * @note The penalty is computed as gamma * order^2 / h, where h is the cell
 * diameter
 */
template <std::size_t Dim>
auto createPenaltyExpression(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const double penalty = gamma * order * order;
        const double p_this = penalty / cell.diameter();
        if (fe_values.hasFaceNeigh()) {
          assert(&fe_values.neighValues());
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const double p_neigh = penalty / neigh_cell.diameter();
          return std::max(p_this, p_neigh);
        } else {
          return p_this;
        }
      });
}

/**
 * @brief Measure |F| of a face of a cell, as used by the Kb penalties: the
 * face diameter in 2D (equal to its length) and the face area in 3D.
 */
template <std::size_t Dim, typename CellType>
double faceMeasureForPenalty(const CellType& cell, std::size_t face_id) {
  if constexpr (Dim == 3) {
    assert(cell.faceMeasures().size() > 0);
    return cell.faceMeasures()[face_id];
  } else {
    return cell.faceDiam()[face_id];
  }
}

/**
 * @brief Create a penalty expression for DG methods using the face's Kb
 * @tparam Dim Dimension of the problem
 * @param order Order of the polynomial basis
 * @param gamma Penalty parameter
 * @return Finite element expression containing the penalty value
 * @note The penalty is computed as gamma * order^2 * Cinv * (|F| / |K|),
 * where Cinv = |K| / Kb, |F| is the face measure (length in 2D, area in 3D),
 * |K| is the cell measure and Kb is the K flat introduced in Cangiani, Dong,
 * H. Georgoulis, Houston (2017).
 */
template <std::size_t Dim>
auto createPenaltyExpressionKb(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const double penalty = gamma * order * order;
        const double Cinv = cell.measure() / cell.faceKb()[face_id];
        const double facet_measure = faceMeasureForPenalty<Dim>(cell, face_id);
        const double p_this = penalty * Cinv * (facet_measure / cell.measure());
        if (fe_values.hasFaceNeigh()) {
          assert(&fe_values.neighValues());
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const auto neigh_face_id = fe_values.neighValues().getFaceId();
          const double Cinv_neigh =
              neigh_cell.measure() / neigh_cell.faceKb()[neigh_face_id];
          const double p_neigh =
              penalty * Cinv_neigh * (facet_measure / neigh_cell.measure());
          return std::max(p_this, p_neigh);
        } else {
          return p_this;
        }
      });
}

/**
 * @brief Create a penalty expression for DG methods using the harmonic mean
 * between the two cells
 * @tparam Dim Dimension of the problem
 * @param order Order of the polynomial basis
 * @param gamma Penalty parameter
 * @return Finite element expression containing the penalty value
 * @note The penalty is computed as gamma * order^2 * Cinv * (|F| / |K|),
 * where Cinv = |K| / Kb, |F| is the face measure (length in 2D, area in 3D),
 * |K| is the cell measure and Kb is the K flat introduced in Cangiani, Dong,
 * H. Georgoulis, Houston (2017).
 * The final penalty is the harmonic mean between the two cells sharing the
 * face.
 */
template <std::size_t Dim>
auto createPenaltyExpressionHarmonic(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const double facet_measure = faceMeasureForPenalty<Dim>(cell, face_id);
        const double penalty = gamma * order * order;
        const double Cinv = cell.measure() / cell.faceKb()[face_id];
        const double p_this = penalty * Cinv * (facet_measure / cell.measure());

        if (fe_values.hasFaceNeigh()) {
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const auto neigh_face_id = fe_values.neighValues().getFaceId();
          const double Cinv_neigh =
              neigh_cell.measure() / neigh_cell.faceKb()[neigh_face_id];
          const double p_neigh =
              penalty * Cinv_neigh * (facet_measure / neigh_cell.measure());
          // Media armonica tra p_this e p_neigh
          return 2.0 * p_this * p_neigh / (p_this + p_neigh);
        } else {
          return p_this;
        }
      });
}

/**
 * @brief Q-point based upwind flux expression built from a velocity callable.
 *
 * This expression evaluates velocity at face quadrature points (physical space)
 * and computes 0.5 * (|v.n| + v.n) pointwise.
 */
template <std::size_t Dim, typename VelocityFunc>
class FeExpressionUpwindFromFunctionWrapper
    : public fe::FeExpressionBase<
          Dim,
          FeExpressionUpwindFromFunctionWrapper<Dim, VelocityFunc>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = fe::IsNothing;

  explicit constexpr FeExpressionUpwindFromFunctionWrapper(
      const VelocityFunc& velocity_func)
      : m_velocity_func(velocity_func) {}
  FeExpressionUpwindFromFunctionWrapper(
      const FeExpressionUpwindFromFunctionWrapper&) = delete;
  FeExpressionUpwindFromFunctionWrapper& operator=(
      const FeExpressionUpwindFromFunctionWrapper&) = delete;
  FeExpressionUpwindFromFunctionWrapper(
      FeExpressionUpwindFromFunctionWrapper&&) = delete;
  FeExpressionUpwindFromFunctionWrapper& operator=(
      FeExpressionUpwindFromFunctionWrapper&&) = delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const fe::FeValues<Dim>&, std::size_t, std::size_t, std::size_t q) const {
    return m_evals[q];
  }

  constexpr fe::UpdateFlagsType computeUpdateFlags() const {
    return fe::UpdateQuadraturePts | fe::UpdateNormals;
  }
  constexpr std::size_t computeOrder() const { return 0; }

  constexpr bool precompute(
      const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>&) const {
    const Eigen::Index nqpts = fe_values.weights().size();
    assert(fe_values.qpts().cols() == nqpts);
    m_evals.resize(nqpts);
    const auto& normal = fe_values.getFaceNormal();
    for (Eigen::Index q = 0; q < nqpts; ++q) {
      const auto vel = m_velocity_func(fe_values.qpts().col(q));
      const double vel_dot_n = vel.dot(normal);
      m_evals[q] = 0.5 * (std::abs(vel_dot_n) + vel_dot_n);
    }
    return true;
  }

 protected:
  const VelocityFunc m_velocity_func;
  mutable std::vector<double> m_evals;
};

/**
 * @brief Create an upwind flux expression from a velocity callable.
 * @tparam Dim Dimension of the problem
 * @tparam VelocityFunc Callable returning Eigen::Vector<double,Dim> given a
 * physical point Eigen::Vector<double,Dim>.
 * @param velocity_func Callable that takes a physical point and returns
 * velocity vector.
 * @return Finite element expression containing the upwind flux coefficient
 */
template <std::size_t Dim, typename VelocityFunc>
auto createUpwindFlux(VelocityFunc velocity_func) {
  return FeExpressionUpwindFromFunctionWrapper<Dim, VelocityFunc>(
      velocity_func);
}

/**
 * @brief Legacy constant-velocity upwind helper.
 * @tparam Dim Dimension of the problem
 * @param vx X-component of velocity
 * @param vy Y-component of velocity (only for 2D)
 * @param vz Z-component of velocity (only for 3D)
 * @return Finite element expression containing the upwind flux coefficient
 * @note The upwind flux is computed as 0.5 * (|velocity.n| + velocity.n),
 * which evaluates to velocity . n when velocity . n > 0 (outflow) and 0 when
 * velocity . n < 0 (inflow). This implements the standard upwind flux for
 * first-order hyperbolic problems following Brezzi, Marini, Suli (2004).
 *
 * @note Prefer createUpwindFlux<Dim>(velocity_func) for the unified q-point
 * based path used across advection assembly and tests.
 */
template <std::size_t Dim>
auto createUpwindFluxConstant(double vx, double vy = 0.0, double vz = 0.0) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [vx, vy, vz](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const auto& normal = cell.normals().col(face_id);

        // Compute velocity . n
        double vel_dot_n = vx * normal(0);
        if constexpr (Dim >= 2) {
          vel_dot_n += vy * normal(1);
        }
        if constexpr (Dim >= 3) {
          vel_dot_n += vz * normal(2);
        }

        // Upwind flux: 0.5 * (|velocity . n| + velocity . n)
        return 0.5 * (std::abs(vel_dot_n) + vel_dot_n);
      });
}

/**
 * @brief Create an upwind flux coefficient expression for VARIABLE
 * (spatially-varying) advection velocity. The velocity is evaluated at the face
 * centroid.
 *
 * @tparam Dim Dimension of the problem
 * @tparam VelocityFunc Callable returning Eigen::Vector<double,Dim> given a
 * physical point Eigen::Vector<double,Dim>.
 * @param velocity_func Callable that takes a point and returns velocity vector.
 * @return Finite element expression containing the upwind flux coefficient
 * @note Legacy variable-velocity helper. Prefer
 * createUpwindFlux<Dim>(velocity_func) for q-point based physical-space
 * evaluation.
 *
 */
template <std::size_t Dim, typename VelocityFunc>
auto createUpwindFluxVariable(VelocityFunc velocity_func) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [velocity_func](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const auto& normal = cell.normals().col(face_id);

        // Face centroid: average of the two edge vertices for 2D polygons.
        const Eigen::Index nvtxs = cell.vtxs().cols();
        const Eigen::Vector<double, Dim> face_center =
            0.5 *
            (cell.vtxs().col(face_id) + cell.vtxs().col((face_id + 1) % nvtxs));

        // Evaluate velocity at face center and compute vel . n
        const auto vel = velocity_func(face_center);
        const double vel_dot_n = vel.dot(normal);

        // Upwind flux: 0.5 * (|velocity . n| + velocity . n)
        return 0.5 * (std::abs(vel_dot_n) + vel_dot_n);
      });
}

/**
 * @brief Compute the error between a discrete solution and an exact one
 * @tparam MeshType Type of the mesh
 * @param dof_handler The dof handler associated to the discrete solution
 * @param u_h The discrete solution vector
 * @param u_exact The exact solution vector
 * @param matrix The matrix used to compute the error norm, if the provided
 * matrix is the mass matrix the computed error is the L2 error, if it is the
 * stiffness matrix the computed error is the H1 error
 * @return The error norm
 */
template <typename MeshType>
double computeError(
    const dofs::DofHandler<MeshType>& dof_handler,
    const la::Vector& u_h,
    const la::Vector& u_exact,
    const la::SparseMatrix& matrix) {
  // Compute the residual: error_u = u_exact - u_h
  la::Vector error_u(dof_handler, u_h.getBlockSize());
  error_u.add(-1.0, u_h);
  error_u.add(1.0, u_exact);
  error_u.compress();

  // Compute the error norm using the provided matrix
  la::Vector temp(dof_handler, u_h.getBlockSize());
  // std::cout << "Error Calc with matrix: " << std::endl;
  matrix.vmult(error_u, temp);  // temp = matrix * error_u

  if (la::dot(error_u, temp) < 0) {
    std::cout
        << "Warning: Negative value in error computation. Setting error to 0."
        << std::endl;
    return 0.0;
  } else {
    return std::sqrt(la::dot(error_u, temp));
  }
}

// ============================================================================
// Utilities for Handling Null Space in Periodic/Neumann Problems
// ============================================================================

/**
 * @brief Compute the spatial average of a function in modal/DG space
 * @param u The solution vector in modal coefficients
 * @param rhs_const The RHS vector from assembling constant*v dx
 * @param domain_measure The measure (volume/area) of the domain
 * @return The spatial average: (1/|Domain|) * integral of u over domain
 * @note This requires rhs_const assembled from integrating the constant
 *       function 1.0 with test functions: rhs_const_i = int_K 1 * v_i dx
 */
inline double computeAverage(
    const la::Vector& u, const la::Vector& rhs_const, double domain_measure) {
  double numerator = la::dot(u, rhs_const);
  return numerator / domain_measure;
}

/**
 * @brief Project a constant value onto modal DG space using L2 projection
 * @tparam MeshType Type of the mesh
 * @param dof_handler The DOF handler
 * @param constant_value The constant value to project
 * @param mass_matrix The L2 mass matrix
 * @param rhs_const The RHS from assembling constant*v dx
 * @return Modal coefficients representing the projected constant
 * @note Solves the linear system: M * c_proj = constant_value * rhs_const.
 *       This properly projects a constant function into finite element space.
 */
template <typename MeshType>
la::Vector projectConstantOntoModalSpace(
    const dofs::DofHandler<MeshType>& dof_handler,
    double constant_value,
    const la::SparseMatrix& mass_matrix,
    const la::Vector& rhs_const) {
  la::Vector scaled_rhs(rhs_const);
  scaled_rhs.scale(constant_value);

  la::Vector c_proj(dof_handler);
  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(mass_matrix);
  solver.solve(scaled_rhs, c_proj);

  return c_proj;
}

/**
 * @brief Adjust a solution to match the average of a reference solution
 * @tparam MeshType Type of the mesh
 * @param dof_handler The DOF handler
 * @param u The solution vector to modify (modified in place)
 * @param u_reference The reference solution
 * @param mass_matrix The L2 mass matrix
 * @param rhs_const The RHS from assembling constant*v dx
 * @param domain_measure The measure (volume/area) of the domain
 * @return The shift value applied in physical space
 * @note Use this to remove arbitrary constants from periodic/Neumann problems
 *       by forcing numerical solution to match reference solution's average.
 */
template <typename MeshType>
double forceEqualMean(
    const dofs::DofHandler<MeshType>& dof_handler,
    la::Vector& u,
    const la::Vector& u_reference,
    const la::SparseMatrix& mass_matrix,
    const la::Vector& rhs_const,
    double domain_measure) {
  double avg_u = computeAverage(u, rhs_const, domain_measure);
  double avg_reference = computeAverage(u_reference, rhs_const, domain_measure);

  double shift_physical = avg_reference - avg_u;

  la::Vector c_proj = projectConstantOntoModalSpace(
      dof_handler, shift_physical, mass_matrix, rhs_const);

  u.add(1.0, c_proj);
  u.compress();

  return shift_physical;
}

// ============================================================================
// L2 Projection Helpers
//
// These helpers assemble the projection RHS and solve the L2 projection system
// either for a scalar field, for a scalar component extracted from a blocked
// mass matrix, or for a blocked vector subset.
// ============================================================================

template <
    typename MeshType,
    typename CellManagerType,
    typename DofHandlerType,
    typename FeSpaceType,
    typename Expression>
/**
 * @brief L2-project a scalar expression using a precomputed scalar mass matrix.
 * @tparam MeshType Type of the mesh
 * @tparam CellManagerType Type of the cell manager
 * @tparam DofHandlerType Type of the DOF handler
 * @tparam FeSpaceType Type of the FE space
 * @tparam Expression Type of the scalar FE expression
 * @param mesh The computational mesh
 * @param cell_manager Cell manager used by the integrator
 * @param dof_handler DOF handler for assembly and output vector
 * @param fe_space FE space used to build test functions
 * @param expr Expression to project
 * @param mass_scalar Scalar mass matrix used in the L2 solve
 * @return Vector of modal coefficients of the projected scalar field
 */
la::Vector l2ProjectExpressionScalar(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space,
    const Expression& expr,
    const la::SparseMatrix& mass_scalar) {
  namespace fe = vulpes::fe;

  fe::TestFunction v(fe_space);
  auto wf_projection = expr * v;

  assemble::WeakFormIntegratorSimplexify int_smplx_projection(
      mesh, cell_manager, std::tuple(&wf_projection), std::tuple());

  la::Vector rhs(dof_handler);
  const std::size_t n_cells = static_cast<std::size_t>(mesh.numCells());
  for (std::size_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    int_smplx_projection.integrate(cell_id);
    rhs.insertValues(
        int_smplx_projection.getIntegral(&wf_projection),
        dof_handler.getCellToDof()[cell_id]);
  }
  rhs.compress();

  la::Vector projected(dof_handler);
  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(mass_scalar);
  solver.solve(rhs, projected);
  return projected;
}

template <
    typename MeshType,
    typename CellManagerType,
    typename DofHandlerType,
    typename FeSpaceType,
    typename Expression>
/**
 * @brief L2-project a scalar expression using one component extracted from a
 * blocked mass matrix.
 * @tparam MeshType Type of the mesh
 * @tparam CellManagerType Type of the cell manager
 * @tparam DofHandlerType Type of the DOF handler
 * @tparam FeSpaceType Type of the FE space
 * @tparam Expression Type of the scalar FE expression
 * @param mesh The computational mesh
 * @param cell_manager Cell manager used by the integrator
 * @param dof_handler DOF handler for assembly and output vector
 * @param fe_space FE space used to build test functions
 * @param expr Expression to project
 * @param mass_blocked Blocked mass matrix containing all components
 * @param component Component index to extract from the blocked mass matrix
 * @return Vector of modal coefficients of the projected scalar field
 * @note The component is extracted by la::extractDiagonalBlockComponent,
 * which aborts above la::kMaxDenseExtractSize scalar rows. For larger meshes
 * use l2ProjectExpressionBlockedSubset, or the overload above with a scalar
 * mass matrix.
 */
la::Vector l2ProjectExpressionScalar(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space,
    const Expression& expr,
    const la::SparseMatrix& mass_blocked,
    std::size_t component) {
  la::SparseMatrix mass_scalar(dof_handler, la::SparseMatrix::Plain, 1);
  la::extractDiagonalBlockComponent(mass_blocked, component, mass_scalar);
  return l2ProjectExpressionScalar(
      mesh, cell_manager, dof_handler, fe_space, expr, mass_scalar);
}

template <
    std::size_t VecSize,
    std::size_t NFields,
    typename MeshType,
    typename CellManagerType,
    typename DofHandlerType,
    typename FeSpaceType,
    typename Expression>
/**
 * @brief L2-project a vector expression into a subset of components of a
 * blocked vector.
 * @tparam VecSize Number of projected components in the expression
 * @tparam NFields Total number of fields in the blocked vector
 * @tparam MeshType Type of the mesh
 * @tparam CellManagerType Type of the cell manager
 * @tparam DofHandlerType Type of the DOF handler
 * @tparam FeSpaceType Type of the FE space
 * @tparam Expression Type of the vector FE expression
 * @param mesh The computational mesh
 * @param cell_manager Cell manager used by the integrator
 * @param dof_handler DOF handler for assembly and output vector
 * @param fe_space FE space used to build test functions
 * @param expr Vector expression to project
 * @param component_offset Start component in the blocked vector where projected
 * values are inserted
 * @param mass_blocked Blocked mass matrix used in the L2 solve
 * @return Blocked vector with projected components written in the selected
 * subset
 */
la::Vector l2ProjectExpressionBlockedSubset(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space,
    const Expression& expr,
    std::size_t component_offset,
    const la::SparseMatrix& mass_blocked) {
  namespace fe = vulpes::fe;

  assert(component_offset + VecSize <= NFields);

  fe::TestFunction<FeSpaceType, 0, VecSize> v(fe_space);
  auto wf_projection = fe::inner(expr, v);

  assemble::WeakFormIntegratorSimplexify int_smplx_projection(
      mesh, cell_manager, std::tuple(&wf_projection), std::tuple());

  la::Vector rhs(dof_handler, NFields);
  const auto& cell_to_dof = dof_handler.getCellToDof();
  const Eigen::Index ndof_comp = fe_space.getBasis().size();
  const std::size_t n_cells = static_cast<std::size_t>(mesh.numCells());

  std::array<PetscScalar, NFields> block_values{};
  for (std::size_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    int_smplx_projection.integrate(cell_id);
    const auto local = int_smplx_projection.getIntegral(&wf_projection);

    for (Eigen::Index i = 0; i < ndof_comp; ++i) {
      block_values.fill(0.0);
      for (std::size_t c = 0; c < VecSize; ++c) {
        block_values[component_offset + c] = local(
            i * static_cast<Eigen::Index>(VecSize) +
                static_cast<Eigen::Index>(c),
            0);
      }
      const PetscInt block_index = cell_to_dof[cell_id][i];
      rhs.insertValuesBlocked(block_values.data(), &block_index, 1, ADD_VALUES);
    }
  }
  rhs.compress();

  la::Vector projected(dof_handler, NFields);
  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(mass_blocked);
  solver.solve(rhs, projected);
  return projected;
}

}  // namespace dg
}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_DG_UTILS_HPP_
