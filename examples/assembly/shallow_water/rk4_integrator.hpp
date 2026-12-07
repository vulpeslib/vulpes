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

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RK4_INTEGRATOR_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RK4_INTEGRATOR_HPP_

// ============================================================================
// EXPLICIT RK4 INTEGRATOR FOR SEMIDISCRETE SYSTEMS  M dU/dt = F(U, t)
// ============================================================================
//
// Solves the general semidiscrete system in method-of-lines form:
//
//   M dU/dt + L_imp * U  =  L_exp * U  +  R(U, t)  +  f(t)
//
//   M       -- mass matrix (e.g. L2 mass for DG/FEM)
//   L_exp   -- explicit linear spatial operator (e.g. wave, advection)
//   L_imp   -- linear operator on the LHS (for IMEX splitting; currently
//              treated explicitly: subtracted from the RHS.  Reserved for
//              future implicit/IMEX treatment without interface change.)
//   R(U, t) -- general nonlinear / state-dependent RHS callable
//   f(t)    -- time-only forcing (independent of U)
//
// All components except M are optional (default to zero).
// For the purely linear case M dU/dt = A*u + f(t) use the legacy constructor.
//
// CONVENTION: RHSFunc must SET its output vector (not accumulate into it).
//   void rhs(const Vector& u, real_t t, Vector& out);  // out = R(u,t)
//
// USAGE EXAMPLES:
//
// 1. Nonlinear callable only (e.g. nonlinear DG residual):
//    auto rhs = [&](const Vector& u, real_t t, Vector& r) {
//        assembly.evalRHS(u, t, r);
//    };
//    RK4Integrator rk4(t0, tf, dt, u0, M, rhs);
//
// 2. All components (future IMEX use -- L_imp currently treated explicitly):
//    RK4Integrator rk4(t0, tf, dt, u0, M, rhs, &L_exp, &L_imp, force);
//
// 3. Legacy (backward compat): M dU/dt = A*u + F(t):
//    RK4Integrator rk4(t0, tf, dt, u0, M, A, force);
//
// ============================================================================

#include <cmath>
#include <functional>
#include <utility>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

class RK4Integrator {
 public:
  using real_t = double;

  // f(t) -> output: time-only forcing term.
  using ForceFunc = std::function<void(real_t, vulpes::la::Vector&)>;

  // R(u, t) -> output: general state- and time-dependent RHS.
  // Convention: must SET (not accumulate into) the output vector.
  using RHSFunc = std::function<void(
      const vulpes::la::Vector&, real_t, vulpes::la::Vector&)>;

  // -----------------------------------------------------------------------
  // General constructor
  //   M dU/dt = L_exp*U - L_imp*U + R(U,t) + f(t)
  //
  // Any component not provided (nullptr / default-constructed function) is
  // treated as zero.  L_imp is currently subtracted from the explicit RHS;
  // the interface is reserved for a future IMEX switch without signature
  // change.
  // -----------------------------------------------------------------------
  // preconditioner: applied before setOperators() below triggers PETSc's
  // synchronous KSPSetUp(), so it must be passed in here rather than set via
  // getSolver().setPreconditioner(...) after construction -- by then
  // KSPSetUp() has already run (and, for a preconditioner that can't
  // factorize the matrix as given, already aborted the process).
  RK4Integrator(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const vulpes::la::Vector& initial_condition,
      const vulpes::la::SparseMatrix& mass_matrix,
      RHSFunc nonlinear_rhs,
      const vulpes::la::SparseMatrix* L_exp = nullptr,
      const vulpes::la::SparseMatrix* L_imp = nullptr,
      ForceFunc force_func = {},
      vulpes::la::LinearSolver::PrecondType preconditioner =
          vulpes::la::LinearSolver::LU)
      : m_initial_time(initial_time),
        m_final_time(final_time),
        m_step_size(step_size),
        m_time(initial_time),
        m_solution(initial_condition),
        m_mass_matrix(mass_matrix),
        m_nonlinear_rhs(std::move(nonlinear_rhs)),
        m_L_exp(L_exp),
        m_L_imp(L_imp),
        m_force_func(std::move(force_func)),
        // Copy-construct scratch vectors from the initial condition so they
        // inherit its block size (VecDuplicate preserves it); the size-only
        // constructor does not, which breaks strided component extract/add
        // in the nonlinear residual path. Initial values are overwritten
        // before use.
        m_force_eval(initial_condition),
        m_rhs(initial_condition),
        m_scratch(initial_condition),
        m_stage_state(initial_condition),
        m_k1(initial_condition),
        m_k2(initial_condition),
        m_k3(initial_condition),
        m_k4(initial_condition) {
    m_solver.setType(vulpes::la::LinearSolver::PrecondOnly);
    m_solver.setPreconditioner(preconditioner);
    m_solver.setOperators(m_mass_matrix);
  }

  // -----------------------------------------------------------------------
  // Legacy constructor (backward compatibility): M dU/dt = A*u + F(t)
  // Delegates to the general constructor with L_exp = &A, R = 0.
  // -----------------------------------------------------------------------
  RK4Integrator(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const vulpes::la::Vector& initial_condition,
      const vulpes::la::SparseMatrix& mass_matrix,
      const vulpes::la::SparseMatrix& linear_op,
      ForceFunc force_func)
      : RK4Integrator(
            initial_time,
            final_time,
            step_size,
            initial_condition,
            mass_matrix,
            RHSFunc{},
            &linear_op,
            nullptr,
            std::move(force_func)) {}

  bool use_euler = false;  // Set to true to use forward Euler (1 stage, debug)

  // One step of the fixed step size.
  void step() {
    advance(m_step_size);
    ++m_step;
    m_time = m_initial_time + m_step * m_step_size;
  }

  // One step ending exactly at t_next; later step() calls count from t_next.
  void stepTo(real_t t_next) {
    advance(t_next - m_time);
    m_initial_time = t_next;
    m_step = 0;
    m_time = t_next;
  }

  real_t getTime() const { return m_time; }
  real_t getFinalTime() const { return m_final_time; }
  const vulpes::la::Vector& getSolution() const { return m_solution; }
  vulpes::la::LinearSolver& getSolver() { return m_solver; }
  const vulpes::la::LinearSolver& getSolver() const { return m_solver; }

 private:
  void advance(real_t h) {
    evaluateStage(m_solution, m_time, m_k1);

    if (use_euler) {
      std::cout << "\n=== RK DEBUG ===" << std::endl;
      std::cout << "\ndt =" << h << "   time = " << m_time << std::endl;
      std::cout << "Current solution" << std::endl;
      m_solution.print();
      std::cout << "k1 (du/dt estimate)" << std::endl;
      m_k1.print();
      std::cout << "Solution after 1 step" << std::endl;
      m_solution.add(h, m_k1);
      m_solution.print();
      std::cout << "=== End RK DEBUG ===\n" << std::endl;
    } else {
      // Classical RK4
      m_stage_state.copy(m_solution);
      m_stage_state.add(0.5 * h, m_k1);
      evaluateStage(m_stage_state, m_time + 0.5 * h, m_k2);

      m_stage_state.copy(m_solution);
      m_stage_state.add(0.5 * h, m_k2);
      evaluateStage(m_stage_state, m_time + 0.5 * h, m_k3);

      m_stage_state.copy(m_solution);
      m_stage_state.add(h, m_k3);
      evaluateStage(m_stage_state, m_time + h, m_k4);

      m_solution.add(h / 6.0, m_k1);
      m_solution.add(h / 3.0, m_k2);
      m_solution.add(h / 3.0, m_k3);
      m_solution.add(h / 6.0, m_k4);
    }
  }

  // Evaluate one RK stage: out_k = M^{-1} (L_exp*u - L_imp*u + R(u,t) + f(t))
  void evaluateStage(
      const vulpes::la::Vector& state,
      real_t stage_time,
      vulpes::la::Vector& out_k) {
    m_rhs.zero();

    // L_exp * u: m_rhs += L_exp * state
    if (m_L_exp) {
      m_L_exp->vmultAdd(state, m_rhs, m_rhs);
    }

    // -L_imp * u: m_rhs -= L_imp * state  (currently explicit; reserved for
    // IMEX)
    if (m_L_imp) {
      m_L_imp->vmult(state, m_scratch);
      m_rhs.addScaled(-1.0, m_scratch);
    }

    // R(u, t): m_rhs += R(u, t)
    if (m_nonlinear_rhs) {
      m_nonlinear_rhs(state, stage_time, m_scratch);
      m_rhs.add(m_scratch);
    }

    // f(t): m_rhs += f(t)
    if (m_force_func) {
      m_force_func(stage_time, m_force_eval);
      m_rhs.add(m_force_eval);
    }

    // M * k = rhs  =>  k = M^{-1} rhs; the solver is preconditioner-only
    m_solver.applyPreconditioner(m_rhs, out_k);
  }

  real_t m_initial_time = 0.0;
  real_t m_final_time = 0.0;
  real_t m_step_size = 0.0;
  real_t m_time = 0.0;
  std::size_t m_step = 0;

  vulpes::la::Vector m_solution;
  const vulpes::la::SparseMatrix& m_mass_matrix;

  RHSFunc m_nonlinear_rhs;  // R(U, t)
  const vulpes::la::SparseMatrix*
      m_L_exp;  // explicit linear part (may be null)
  const vulpes::la::SparseMatrix*
      m_L_imp;             // implicit linear part (may be null)
  ForceFunc m_force_func;  // f(t)

  vulpes::la::LinearSolver m_solver;
  vulpes::la::Vector m_force_eval;  // scratch for f(t)
  vulpes::la::Vector m_rhs;         // combined right-hand side
  vulpes::la::Vector m_scratch;     // scratch for L_imp*u and R(u,t)
  vulpes::la::Vector m_stage_state;
  vulpes::la::Vector m_k1;
  vulpes::la::Vector m_k2;
  vulpes::la::Vector m_k3;
  vulpes::la::Vector m_k4;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RK4_INTEGRATOR_HPP_
