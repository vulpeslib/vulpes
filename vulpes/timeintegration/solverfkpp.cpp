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
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#include "vulpes/timeintegration/solverfkpp.hpp"

#include <iostream>
#include <utility>

namespace vulpes {
namespace timeintegration {

CrankNicolsonSolverFK::CrankNicolsonSolverFK(
    real_t dt,
    real_t t0,
    real_t T,
    const la::SparseMatrix& lin_op,
    const la::SparseMatrix& mass,
    const la::SparseMatrix& reaction,
    const la::Vector& u0,
    const ForceFunc& force_func)
    : m_initial_time(t0),
      m_time_step(dt),
      m_final_time(T),
      m_time(t0),
      m_mass(mass),
      m_lin_op(lin_op),
      m_reaction(reaction),
      m_LHS(mass, MAT_COPY_VALUES),
      m_RHS(mass, MAT_COPY_VALUES),
      m_u_oold(u0),
      m_u_old(u0),
      m_u_star(u0),
      m_u(u0),
      m_f_1(u0.getLocAndGlobSize()),
      m_f_2(u0.getLocAndGlobSize()),
      m_rhs(u0.getLocAndGlobSize()),
      m_force_func(force_func) {
  assembleStaticSystem();
}

void CrankNicolsonSolverFK::assembleStaticSystem() {
  constexpr MatStructure pattern = DIFFERENT_NONZERO_PATTERN;

  // we assemble
  // (M + h L / 2) u_{n+1} = (M - h L / 2) u_{n} + (h / 2) (F_{n} + F_{n+1})
  // LHS u = RHS u_old + forcing
  m_LHS.addScaledMatrix(m_lin_op, m_time_step * 0.5, pattern);
  m_LHS.addScaledMatrix(m_reaction, -m_time_step * 0.5, pattern);
  m_RHS.addScaledMatrix(m_lin_op, -m_time_step * 0.5, pattern);
  m_RHS.addScaledMatrix(m_reaction, m_time_step * 0.5, pattern);

  m_f_new = &m_f_1;
  m_f_old = &m_f_2;

  m_force_func(m_initial_time, *m_f_old);
}

void CrankNicolsonSolverFK::step(const la::SparseMatrix& nl_quadratic) {
  constexpr MatStructure pattern = DIFFERENT_NONZERO_PATTERN;
  std::cout << " - [CrankNicolsonSolverFK] Time: " << m_time << std::endl;
  m_iter++;
  const auto next_time = m_initial_time + m_iter * m_time_step;

  // Assemble Non linear quadratic reaction
  la::SparseMatrix LHS(m_LHS, MAT_COPY_VALUES);
  la::SparseMatrix RHS(m_RHS, MAT_COPY_VALUES);
  RHS.addScaledMatrix(nl_quadratic, -m_time_step * 0.5, pattern);
  LHS.addScaledMatrix(nl_quadratic, m_time_step * 0.5, pattern);

  LHS.compress();
  RHS.compress();

  // default solver settings
  m_solver.setType(la::LinearSolver::PrecondOnly);
  m_solver.setPreconditioner(la::LinearSolver::LU);
  m_solver.setOperators(LHS);
  // compute rhs
  RHS.vmult(m_u_old, m_rhs);
  m_force_func(next_time, *m_f_new);
  m_rhs.add(m_time_step * 0.5, *m_f_new);
  m_rhs.add(m_time_step * 0.5, *m_f_old);

  m_solver.solve(m_rhs, m_u);

  m_u_oold.copy(m_u_old);
  m_u_old.copy(m_u);
  // Compute ustar for Adams-Bashforth
  m_u_star.copy(m_u_old);
  m_u_star.scale(1.5);
  m_u_star.add(-0.5, m_u_oold);

  std::swap(m_f_new, m_f_old);
  m_time = next_time;
}

}  // namespace timeintegration
}  // namespace vulpes
