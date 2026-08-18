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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

#include "vulpes/timeintegration/leapfrog.hpp"

#include <iostream>
#include <utility>

namespace vulpes {
namespace timeintegration {

// Constructor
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
      m_intial_time(t0),
      m_time(t0),
      m_final_time(T),
      m_mass(mass),
      m_lin_op(lin_op),
      m_u(u0),
      m_w(v0),
      m_u_old(u0),
      m_LHS(mass, MAT_COPY_VALUES),
      m_RHS(mass, MAT_COPY_VALUES),
      m_f_1(u0.getLocAndGlobSize()),
      m_f_2(u0.getLocAndGlobSize()),
      m_rhs_u(u0.getLocAndGlobSize()),
      m_force_func(force_func) {
  assembleStaticSystem();
}

void LeapfrogSolver::assembleStaticSystem() {
  constexpr MatStructure pattern = DIFFERENT_NONZERO_PATTERN;

  // Here we save matrices and objects used in the leapfrog scheme.

  // we assemble
  // step 1: M u_{n+1} = (M + 0.5 * h^2 L) u_{n} + h w{n} + (h^2 / 2) F_{n}
  // --> LHS u = RHS u_old + h w_old + forcing

  // step 2: w_{n+1} = w_{n} + 0.5 * h L (u_{n} + u_{n+1}) + 0.5 * h (F_{n} +
  // F_{n+1})
  // --> w = w_old + 0.5 * h L (u_old + u) + forcing

  // m_LHS.addScaledMatrix(m_lin_op, m_time_step * 0.5, pattern);
  m_RHS.addScaledMatrix(m_lin_op, m_time_step * m_time_step * 0.5, pattern);

  m_LHS.compress();
  m_RHS.compress();

  // default solver settings - maybe we can change this in the future
  m_solver.setType(la::LinearSolver::PrecondOnly);
  m_solver.setPreconditioner(la::LinearSolver::LU);
  m_solver.setOperators(m_LHS);

  // Initialize w0 from v0
  la::Vector tmp_w(m_w);
  m_LHS.vmult(m_w, tmp_w);
  m_w.copy(tmp_w);

  m_f_new = &m_f_1;
  m_f_old = &m_f_2;

  m_force_func(m_intial_time, *m_f_old);
}

void LeapfrogSolver::step() {
  pcout << " - [LeapfrogSolver] Time: " << m_time << std::endl;
  m_iter++;
  const auto next_time = m_intial_time + m_iter * m_time_step;

  // --- Step 1 --- //

  // Build rhs_u
  m_RHS.vmult(m_u_old, m_rhs_u);  // I = RHS u_old
  m_rhs_u.add(m_time_step, m_w);  // II = I + h w_old
  m_rhs_u.add(
      m_time_step * m_time_step * 0.5, *m_f_old);  // III = II + (h^2 / 2) F_{n}

  // Solve for u_{n+1}
  m_solver.solve(m_rhs_u, m_u);

  // --- Step 2 --- //

  // Build w_{n+1} - reuse as temporary storage old vectors
  m_u_old.add(1., m_u);
  la::Vector tmp(m_u_old);
  m_lin_op.vmult(m_u_old, tmp);  // tmp = L (u_old + u) -> don't use same vector
                                 // for input and output
  m_w.add(m_time_step * 0.5, tmp);

  m_w.add(m_time_step * 0.5, *m_f_old);  // II = I + 0.5 * h * F_old
  m_force_func(next_time, *m_f_new);     // F_new
  m_w.add(m_time_step * 0.5, *m_f_new);  // III = II + 0.5 * h * F_new = W_{n+1}

  // Prepare next iteration
  m_u_old.copy(m_u);
  std::swap(m_f_new, m_f_old);
  m_time = next_time;
}

}  // namespace timeintegration
}  // namespace vulpes
