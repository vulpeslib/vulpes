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

// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_TIMEINTEGRATION_CRANKNICOLSON_GENERALIZED_HPP_
#define VULPES_TIMEINTEGRATION_CRANKNICOLSON_GENERALIZED_HPP_

#include <functional>
#include <memory>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace timeintegration {

/**
 * @brief Crank-Nicolson solver for linear and nonlinear problems of the form
 *
 *   M du/dt + A u + N(u) u = g(u) + F(t)
 *
 * A is the static linear operator (any linear reaction must be added to it,
 * e.g. A - alpha M for Fisher-Kolmogorov), N(u) a solution dependent matrix
 * and g(u) a solution dependent vector. Every step solves
 *
 *   (M + h/2 (A + N*)) u_{n+1} = (M - h/2 (A + N*)) u_{n}
 *                                + h/2 (F_{n} + F_{n+1}) + h g*
 *
 * with N* = N(u*), g* = g(u*).
 * - linear problem: the LHS is factorized only once;
 * - Picard iterations disabled (default): u* is the Adams-Bashforth
 *   extrapolation 3/2 u_{n} - 1/2 u_{n-1}, one solve per step;
 * - Picard iterations enabled: after the first solve the step is repeated with
 *   u* = (u_{n} + u_{n+1}^k) / 2 until convergence (fully implicit CN).
 *
 * All the terms are assembled by the user through a single AssembleFunc,
 * called once per step (and once per Picard iteration) with the terms needed
 * in that call, so that F(t_{n+1}), N(u*) and g(u*) can be integrated in the
 * same loop on the cells. The requested terms are zeroed before the call and
 * compressed afterwards by the solver. The matrix has the sparsity pattern of
 * M + A, entries outside that pattern are not allowed.
 * Alternatively, a ForceFunc and an optional LinearizeFunc can be passed: they
 * are called one after the other (two loops on the cells).
 *
 * Algebraic multigrid (e.g. GAMG):
 *   stepper.setSolverType(la::LinearSolver::GMRES, la::LinearSolver::GAMG);
 *   stepper.getSolver().setOptionsGAMG(data);
 *   stepper.setNearNullSpace(v);  // e.g. the constant function for DG
 * The LHS matrices are created inside the solver, so the near null space must
 * be set here and not on M or A. They inherit the block size of M (see the
 * aij_block_size of la::SparseMatrix, needed by the point-block smoother).
 * For nonlinear problems the multigrid hierarchy is rebuilt at every solve:
 * DataGAMG::reuse_interpolation keeps the prolongators, while
 * setLinearPreconditioner(true) builds it only once on M + h A / 2.
 */
class CrankNicolsonGeneralized {
 public:
  using real_t = PetscScalar;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;
  using LinearizeFunc = std::function<void(
      real_t t_half,
      const la::Vector& u_star,
      la::SparseMatrix& nl_matrix,
      la::Vector& nl_vector)>;

  /// Terms requested to the AssembleFunc, nullptr if not needed in the call
  struct Terms {
    la::Vector* force = nullptr;
    la::SparseMatrix* nl_matrix = nullptr;
    la::Vector* nl_vector = nullptr;
  };
  /// Assemble the requested terms: force at t_force, nl_matrix and nl_vector
  /// at t_half and u_star
  using AssembleFunc = std::function<void(
      real_t t_force,
      real_t t_half,
      const la::Vector& u_star,
      const Terms& terms)>;

  /**
   * @param time_step step size h
   * @param initial_time initial time
   * @param final_time final time
   * @param lin_op static linear operator A
   * @param mass mass matrix M
   * @param u0 initial condition
   * @param assemble_func assembles F, N and g (see AssembleFunc)
   * @param nonlinear false if the AssembleFunc never fills N and g
   */
  CrankNicolsonGeneralized(
      real_t time_step,
      real_t initial_time,
      real_t final_time,
      const la::SparseMatrix& lin_op,
      const la::SparseMatrix& mass,
      const la::Vector& u0,
      const AssembleFunc& assemble_func,
      bool nonlinear);

  CrankNicolsonGeneralized(
      real_t time_step,
      real_t initial_time,
      real_t final_time,
      const la::SparseMatrix& lin_op,
      const la::SparseMatrix& mass,
      const la::Vector& u0,
      const ForceFunc& force_func,
      const LinearizeFunc& linearize_func = {});

  void step();

  /// Linear solver used at every step (default: MUMPS direct solve). Other
  /// options (tolerances, ...) can be set on getSolver().
  void setSolverType(
      la::LinearSolver::Type solver_type,
      la::LinearSolver::PrecondType pc_type) {
    m_solver_type = solver_type;
    m_pc_type = pc_type;
    m_solver_ready = false;
  }
  /// Near null space of the LHS matrices, used by the algebraic multigrid
  /// preconditioners (see la::SparseMatrix::setNearNullSpace())
  void setNearNullSpace(const la::Vector& v);
  /// Nonlinear problems only: precondition M + h (A + N*) / 2 with the static
  /// M + h A / 2, so that the preconditioner is set up once instead of at
  /// every solve. Effective when N* is small compared to M + h A / 2 (e.g. a
  /// reaction term).
  void setLinearPreconditioner(bool linear_preconditioner) {
    m_linear_preconditioner = linear_preconditioner;
    m_solver_ready = false;
  }
  /// Picard iterations per step (0 = semi-implicit scheme) and relative
  /// tolerance on the increment ||u^{k+1} - u^k|| / ||u^{k+1}||.
  void setPicard(PetscInt max_iterations, real_t tolerance) {
    m_max_picard_iterations = max_iterations;
    m_picard_tolerance = tolerance;
  }
  PetscInt lastPicardIterations() const { return m_picard_iterations; }

  auto& getSolver() { return m_solver; }
  const la::Vector& getSolution() const { return m_u; };
  const la::Vector& getUstar() const { return m_u_star; };
  real_t time() const { return m_time; }
  real_t finalTime() const { return m_final_time; }

 private:
  void assembleStaticSystem();
  void setupSolver(const la::SparseMatrix& lhs);
  void assembleTerms(real_t t_force, real_t t_half, const Terms& terms);
  void computeForcing();
  void solveLinearized();

  real_t m_time_step;
  real_t m_initial_time;
  real_t m_time;
  real_t m_final_time;
  PetscInt m_iter = 0;

  const la::SparseMatrix& m_mass;
  const la::SparseMatrix& m_lin_op;

  // M + h A / 2 and M - h A / 2
  la::SparseMatrix m_LHS0;
  la::SparseMatrix m_RHS0;
  // created with the pattern of m_LHS0 only for nonlinear problems
  std::unique_ptr<la::SparseMatrix> m_LHS;
  std::unique_ptr<la::SparseMatrix> m_nl_matrix;

  la::Vector m_u;
  la::Vector m_u_old;
  la::Vector m_u_oold;
  la::Vector m_u_star;
  la::Vector m_u_prev;
  la::Vector* m_f_old = nullptr;
  la::Vector* m_f_new = nullptr;
  la::Vector m_f_1;
  la::Vector m_f_2;
  la::Vector m_forcing;
  la::Vector m_nl_vector;
  la::Vector m_tmp;
  la::Vector m_rhs;

  la::LinearSolver m_solver;
  la::LinearSolver::Type m_solver_type = la::LinearSolver::PrecondOnly;
  la::LinearSolver::PrecondType m_pc_type = la::LinearSolver::MUMPS;
  bool m_solver_ready = false;
  bool m_linear_preconditioner = false;

  PetscInt m_max_picard_iterations = 0;
  real_t m_picard_tolerance = 1e-10;
  PetscInt m_picard_iterations = 0;

  const AssembleFunc m_assemble_func;
  const bool m_nonlinear;
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_TIMEINTEGRATION_CRANKNICOLSON_GENERALIZED_HPP_
