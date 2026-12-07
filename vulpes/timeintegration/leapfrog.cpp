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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

#include "vulpes/timeintegration/leapfrog.hpp"

#include <utility>

#include "vulpes/utils/pcout.hpp"

namespace vulpes {
namespace timeintegration {

LeapfrogSolver::LeapfrogSolver(
    real_t dt,
    real_t t0,
    real_t T,
    const la::SparseMatrix& lin_op,
    const la::SparseMatrix& mass,
    const la::Vector& u0,
    const la::Vector& v0,
    const ForceFunc& force_func)
    : m_time_step(dt),
      m_initial_time(t0),
      m_time(t0),
      m_final_time(T),
      m_mass(mass),
      m_lin_op(lin_op),
      m_RHS(mass, MAT_COPY_VALUES),
      m_u(u0),
      m_u_old(u0),
      m_w(u0.getLocAndGlobSize()),
      m_f_1(u0.getLocAndGlobSize()),
      m_f_2(u0.getLocAndGlobSize()),
      m_tmp(u0.getLocAndGlobSize()),
      m_rhs(u0.getLocAndGlobSize()),
      m_force_func(force_func) {
  m_RHS.addScaledMatrix(
      m_lin_op, -m_time_step * m_time_step * 0.5, DIFFERENT_NONZERO_PATTERN);
  m_RHS.compress();

  m_mass.vmult(v0, m_w);

  m_f_new = &m_f_1;
  m_f_old = &m_f_2;
  m_force_func(m_initial_time, *m_f_old);
}

void LeapfrogSolver::setupSolver() {
  m_solver.setType(m_solver_type);
  m_solver.setPreconditioner(m_pc_type);
  m_solver.setOperators(m_mass);
  m_solver_ready = true;
}

la::Vector LeapfrogSolver::getVelocity() {
  if (!m_solver_ready) {
    setupSolver();
  }
  la::Vector velocity(m_w);
  m_solver.solve(m_w, velocity);
  return velocity;
}

void LeapfrogSolver::step() {
  pcout << " - [LeapfrogSolver] Time: " << m_time << std::endl;
  m_iter++;
  const auto next_time = m_initial_time + m_iter * m_time_step;
  if (!m_solver_ready) {
    setupSolver();
  }

  // M u_{n+1} = (M - h^2 A / 2) u_{n} + h w_{n} + h^2 / 2 F_{n}
  m_RHS.vmult(m_u_old, m_rhs);
  m_rhs.add(m_time_step, m_w);
  m_rhs.add(m_time_step * m_time_step * 0.5, *m_f_old);
  m_solver.solve(m_rhs, m_u);

  // w_{n+1} = w_{n} - h / 2 A (u_{n} + u_{n+1}) + h / 2 (F_{n} + F_{n+1})
  m_u_old.add(1.0, m_u);
  m_lin_op.vmult(m_u_old, m_tmp);
  m_w.add(-m_time_step * 0.5, m_tmp);
  m_w.add(m_time_step * 0.5, *m_f_old);
  m_force_func(next_time, *m_f_new);
  m_w.add(m_time_step * 0.5, *m_f_new);

  // prepare the next step
  m_u_old.copy(m_u);
  std::swap(m_f_new, m_f_old);
  m_time = next_time;
}

}  // namespace timeintegration
}  // namespace vulpes
