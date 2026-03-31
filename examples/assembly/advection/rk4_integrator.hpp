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

#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_RK4_INTEGRATOR_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_RK4_INTEGRATOR_HPP_

// ============================================================================
// EXPLICIT RK4 INTEGRATOR FOR SEMIDISCRETE SYSTEMS
// ============================================================================
//
// **REUSABILITY NOTE**: This integrator is general-purpose and can be copied
// to other physics directories. Simply:
//   1. Copy this file to your project directory
//   2. Update the header guards and namespace as needed
//   3. Use with any semidiscrete system of the form M du/dt = A*u + F(t)
//
// ============================================================================
//
// Solves the general semidiscrete system:
//
//   M du/dt = A*u + F(t)
//
// where:
//   - M is a mass matrix (typically L2 mass for DG/FEM)
//   - A is a linear spatial operator (e.g., advection, diffusion, stiffness)
//   - F(t) is an optional time-dependent forcing term
//   - u(t) is the solution vector
//
// This integrator uses the classical 4-stage Runge-Kutta method (RK4) with
// Butcher tableau:
//     0   |
//     1/2 | 1/2
//     1/2 | 0   1/2
//     1   | 0   0   1
//     ----|------------------
//         | 1/6 1/3 1/3 1/6
//
// USAGE EXAMPLES:
//
// 1. Pure advection (F = 0):
//    RK4Integrator rk4(t0, tf, dt, u0, M, A_advection, [](t, f){ f.zero(); });
//
// 2. Diffusion with source (du/dt = -K*u + f(t)):
//    RK4Integrator rk4(t0, tf, dt, u0, M, K, [&](t, f){ f = source(t); });
//
// 3. Reaction-diffusion:
//    RK4Integrator rk4(t0, tf, dt, u0, M, K, [&](t, f){ f = reaction(u, t); });
//
// FEATURES:
//   - Automatic snapshot management for visualization/diagnostics
//   - Configurable number of snapshots captured during integration
//   - Final snapshot guaranteed at t_final
//
// ============================================================================

#include <functional>
#include <utility>
#include <vector>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

class RK4Integrator {
 public:
  using real_t = double;
  using ForceFunc = std::function<void(real_t, vulpes::la::Vector&)>;
  using Snapshot = std::pair<real_t, vulpes::la::Vector>;

  // Construct RK4 integrator for M du/dt = A*u - F(t)
  RK4Integrator(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const vulpes::la::Vector& initial_condition,
      const vulpes::la::SparseMatrix& mass_matrix,
      const vulpes::la::SparseMatrix& linear_op,
      ForceFunc force_func)
      : m_initial_time(initial_time),
        m_final_time(final_time),
        m_step_size(step_size),
        m_time(initial_time),
        m_solution(initial_condition),
        m_mass_matrix(mass_matrix),
        m_linear_op(linear_op),
        m_force_func(std::move(force_func)),
        m_force_eval(initial_condition.getLocAndGlobSize()),
        m_rhs(initial_condition.getLocAndGlobSize()),
        m_stage_state(initial_condition.getLocAndGlobSize()),
        m_k1(initial_condition.getLocAndGlobSize()),
        m_k2(initial_condition.getLocAndGlobSize()),
        m_k3(initial_condition.getLocAndGlobSize()),
        m_k4(initial_condition.getLocAndGlobSize()) {
    m_solver.setType(vulpes::la::LinearSolver::PrecondOnly);
    m_solver.setPreconditioner(vulpes::la::LinearSolver::LU);
    m_solver.setOperators(m_mass_matrix);

    // Store initial condition as first snapshot
    vulpes::la::Vector u0(initial_condition.getLocAndGlobSize());
    u0.copy(initial_condition);
    m_snapshots.push_back({m_initial_time, std::move(u0)});
  }

  void enableSnapshots(std::size_t num_snapshots) {
    m_snapshot_enabled = true;
    m_target_snapshot_count = num_snapshots;
  }

  bool use_euler = false;  // Set to false to use classical RK4 //
  // for debugging, set to true to use forward Euler (1 stage)

  void step() {
    evaluateStage(m_solution, m_time, m_k1);

    if (use_euler) {
      // Forward Euler: u_{n+1} = u_n + dt * k1
      std::cout << "\n=== RK DEBUG ===" << std::endl;
      std::cout << "\ndt =" << m_step_size << "   time = " << m_time
                << std::endl;
      std::cout << "Current solution" << std::endl;
      m_solution.print();
      std::cout << "k1 (du/dt estimate)" << std::endl;
      m_k1.print();
      std::cout << "Solution after 1 step" << std::endl;
      m_solution.add(m_step_size, m_k1);
      m_solution.print();
      std::cout << "=== End RK DEBUG ===\n" << std::endl;

    } else {
      // Classical RK4
      m_stage_state.copy(m_solution);
      m_stage_state.add(0.5 * m_step_size, m_k1);
      evaluateStage(m_stage_state, m_time + 0.5 * m_step_size, m_k2);

      m_stage_state.copy(m_solution);
      m_stage_state.add(0.5 * m_step_size, m_k2);
      evaluateStage(m_stage_state, m_time + 0.5 * m_step_size, m_k3);

      m_stage_state.copy(m_solution);
      m_stage_state.add(m_step_size, m_k3);
      evaluateStage(m_stage_state, m_time + m_step_size, m_k4);

      m_solution.add(m_step_size / 6.0, m_k1);
      m_solution.add(m_step_size / 3.0, m_k2);
      m_solution.add(m_step_size / 3.0, m_k3);
      m_solution.add(m_step_size / 6.0, m_k4);
    }

    ++m_step;
    m_time = m_initial_time + m_step * m_step_size;

    // Capture snapshot if enabled and at appropriate interval
    if (m_snapshot_enabled && shouldCaptureSnapshot()) {
      captureSnapshot();
    }
  }

  void finalize() {
    // Ensure final snapshot at T_final if not already captured
    if (m_snapshot_enabled && m_snapshots.back().first < m_final_time - 1e-10) {
      captureSnapshot();
    }
  }

  real_t getTime() const { return m_time; }
  real_t getFinalTime() const { return m_final_time; }
  const vulpes::la::Vector& getSolution() const { return m_solution; }
  vulpes::la::LinearSolver& getSolver() { return m_solver; }
  const vulpes::la::LinearSolver& getSolver() const { return m_solver; }

  const std::vector<Snapshot>& getSnapshots() const { return m_snapshots; }

  // Result of CFL-based timestep calculation
  struct TimestepInfo {
    real_t dt;
    int32_t n_steps;
  };

  // Utility: Calculate adaptive time step based on CFL condition
  // Computes dt = CFL * h / |velocity|, then adjusts to partition final_time
  // evenly Returns both the timestep and number of steps
  static TimestepInfo calculateTimestepByCFL(
      real_t CFL,
      real_t mesh_diameter,
      real_t velocity_magnitude,
      real_t final_time,
      std::size_t polynomial_order = 0) {
    const real_t dg_cfl_factor = static_cast<real_t>(2 * polynomial_order + 1);
    // Handle degenerate case (zero or near-zero velocity)
    const real_t dt_target =
        (velocity_magnitude > 1e-14)
            ? CFL * mesh_diameter / (velocity_magnitude * dg_cfl_factor)
            : CFL * mesh_diameter / dg_cfl_factor;

    // Compute number of steps needed
    auto n_steps = static_cast<int32_t>(std::ceil(final_time / dt_target));
    n_steps += n_steps % 2;  // Make it even

    // Recalculate to ensure n_steps * dt = final_time exactly
    const real_t dt = final_time / n_steps;

    return TimestepInfo{dt, n_steps};
  }

 private:
  void evaluateStage(
      const vulpes::la::Vector& state,
      real_t stage_time,
      vulpes::la::Vector& out_k) {
    m_force_func(stage_time, m_force_eval);
    // cout << "\n=== Evaluating stage at time " << stage_time << " ===" <<
    // std::endl; cout << "\n  Force " << " ===" << std::endl;
    // m_force_eval.print();
    // cout << "\n  A " << " ===" << std::endl;
    // m_linear_op.print();

    m_linear_op.vmult(state, m_rhs);  // rhs = A * u
    // cout << "\n  Au " << " ===" << std::endl;
    // m_rhs.print();
    m_rhs.addScaled(1.0, m_force_eval);  // rhs = A * u + F(t)
    // cout << "\n  Au+F(t) " << " ===" << std::endl;
    // m_rhs.print();

    m_solver.solve(m_rhs, out_k);  // M * k = rhs
    // cout << "\n  (M^-1)(Au+F(t)) " << " ===" << std::endl;
    // out_k.print();
  }

  bool shouldCaptureSnapshot() const {
    if (m_step == 1) {
      return true;  // Always capture first step
    }

    const std::size_t n_steps =
        static_cast<std::size_t>((m_final_time - m_initial_time) / m_step_size);
    const std::size_t interval =
        std::max<std::size_t>(1, n_steps / (m_target_snapshot_count - 1));

    return (m_step % interval == 0) &&
           (m_snapshots.size() < m_target_snapshot_count);
  }

  void captureSnapshot() {
    vulpes::la::Vector snapshot(m_solution.getLocAndGlobSize());
    snapshot.copy(m_solution);
    m_snapshots.push_back({m_time, std::move(snapshot)});
  }

  real_t m_initial_time = 0.0;
  real_t m_final_time = 0.0;
  real_t m_step_size = 0.0;
  real_t m_time = 0.0;
  std::size_t m_step = 0;

  vulpes::la::Vector m_solution;
  const vulpes::la::SparseMatrix& m_mass_matrix;
  const vulpes::la::SparseMatrix& m_linear_op;
  ForceFunc m_force_func;

  vulpes::la::LinearSolver m_solver;
  vulpes::la::Vector m_force_eval;
  vulpes::la::Vector m_rhs;
  vulpes::la::Vector m_stage_state;
  vulpes::la::Vector m_k1;
  vulpes::la::Vector m_k2;
  vulpes::la::Vector m_k3;
  vulpes::la::Vector m_k4;

  // Snapshot management
  bool m_snapshot_enabled = false;
  std::size_t m_target_snapshot_count = 5;
  std::vector<Snapshot> m_snapshots;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_RK4_INTEGRATOR_HPP_
