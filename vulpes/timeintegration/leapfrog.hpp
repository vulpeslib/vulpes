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

// Author: Andrea Cassarà <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

#ifndef VULPES_TIMEINTEGRATION_LEAPFROG_HPP_
#define VULPES_TIMEINTEGRATION_LEAPFROG_HPP_

#include <functional>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace timeintegration {

/**
 * @brief Leapfrog solver, in velocity Verlet form, for linear second order
 * problems of the form
 *
 *   M d^2u/dt^2 + A u = F(t)
 *
 * With w = M du/dt, every step computes
 *
 *   M u_{n+1} = (M - h^2/2 A) u_{n} + h w_{n} + h^2/2 F_{n}
 *   w_{n+1} = w_{n} - h/2 A (u_{n} + u_{n+1}) + h/2 (F_{n} + F_{n+1})
 *
 * The scheme is explicit and second order: the only system to solve has the
 * matrix M, factorized once. For A symmetric positive definite it is stable for
 * h sqrt(lambda_max) < 2, with lambda_max the largest eigenvalue of M^{-1} A,
 * and without forcing the energy (w^T M^{-1} w + u^T A u) / 2 oscillates with
 * an amplitude of order h^2, without drifting.
 */
class LeapfrogSolver {
 public:
  using real_t = PetscScalar;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;

  /**
   * @param time_step step size h
   * @param initial_time initial time
   * @param final_time final time
   * @param lin_op static linear operator A
   * @param mass mass matrix M
   * @param u0 initial condition
   * @param v0 initial velocity
   * @param force_func assembles F at the given time
   */
  LeapfrogSolver(
      real_t time_step,
      real_t initial_time,
      real_t final_time,
      const la::SparseMatrix& lin_op,
      const la::SparseMatrix& mass,
      const la::Vector& u0,
      const la::Vector& v0,
      const ForceFunc& force_func);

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

  auto& getSolver() { return m_solver; }
  const la::Vector& getSolution() const { return m_u; };
  /// Velocity du/dt, obtained solving a system with M
  la::Vector getVelocity();
  real_t time() const { return m_time; }
  real_t finalTime() const { return m_final_time; }

 private:
  void setupSolver();

  real_t m_time_step;
  real_t m_initial_time;
  real_t m_time;
  real_t m_final_time;
  PetscInt m_iter = 0;

  const la::SparseMatrix& m_mass;
  const la::SparseMatrix& m_lin_op;

  // M - h^2 A / 2
  la::SparseMatrix m_RHS;

  la::Vector m_u;
  la::Vector m_u_old;
  // w = M du/dt
  la::Vector m_w;
  la::Vector* m_f_old = nullptr;
  la::Vector* m_f_new = nullptr;
  la::Vector m_f_1;
  la::Vector m_f_2;
  la::Vector m_tmp;
  la::Vector m_rhs;

  la::LinearSolver m_solver;
  la::LinearSolver::Type m_solver_type = la::LinearSolver::PrecondOnly;
  la::LinearSolver::PrecondType m_pc_type = la::LinearSolver::MUMPS;
  bool m_solver_ready = false;

  const ForceFunc m_force_func;
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_TIMEINTEGRATION_LEAPFROG_HPP_
