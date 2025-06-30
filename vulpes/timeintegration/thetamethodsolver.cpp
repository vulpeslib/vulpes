// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>
// Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>

#include "vulpes/timeintegration/thetamethodsolver.hpp"

#include <petscmat.h>  // Include PETSc for MatAXPY

#include <iostream>

namespace vulpes {
namespace timeintegration {

template <typename real_t>
ThetaMethodSolver<real_t>::ThetaMethodSolver(
    real_t dt,
    real_t theta,
    real_t t0,
    real_t T,
    const la::SparseMatrix& M,
    const la::SparseMatrix& A,
    const la::SparseMatrix& Mprj,
    const la::Vector& u0,
    const la::Vector& F_old,
    const la::Vector& F_new)
    : m_dt(dt),
      m_theta(theta),
      m_T(T),
      m_time(t0),  // Initialize time with t0
      m_M(M),
      m_A(A),
      m_uh(u0),
      m_uold(u0),
      m_Fold(F_old),
      m_Fnew(F_new),
      m_LHS(Mprj, MAT_COPY_VALUES),
      m_RHS(Mprj, MAT_COPY_VALUES),
      m_solver(),
      m_rhs(F_old.getVectorSizes()) {
  assembleStaticSystem();
}

template <typename real_t>
void ThetaMethodSolver<real_t>::assembleStaticSystem() {
  // NOTE: reminder che nel caso di dt adattivo
  //       si puo` ri-utilizzare lo sparsity pattern della matrice
  //       e salvare qualcosina in termini di costo computazionale

  constexpr MatStructure pattern = DIFFERENT_NONZERO_PATTERN;

  m_LHS.addScaledMatrix(m_A, m_dt * m_theta, pattern);  // Add dt * theta * A
  m_LHS.addScaledMatrix(m_M, m_dt * m_theta, pattern);  // Add dt * theta * M

  m_RHS.addScaledMatrix(
      m_A, -m_dt * (1.0 - m_theta), pattern);  // Add -dt * (1 - theta) * A
  m_RHS.addScaledMatrix(
      m_M, -m_dt * (1.0 - m_theta), pattern);  // Add -dt * (1 - theta) * M

  m_LHS.compress();
  m_RHS.compress();
}

template <typename real_t>
void ThetaMethodSolver<real_t>::step() {
  std::cout << " - Time: " << m_time << std::endl;

  // Increment time by dt
  m_time += m_dt;

  m_RHS.vmult(m_uold, m_rhs);
  m_rhs.add(m_dt * m_theta, m_Fnew);
  m_rhs.add(m_dt * (1.0 - m_theta), m_Fold);

  // Solve the linear system
  m_solver.setOperators(m_LHS);
  m_solver.solve(m_rhs, m_uh);

  m_uold = m_uh;
  m_Fold = m_Fnew;
}

template <typename real_t>
void ThetaMethodSolver<real_t>::setForcing(const la::Vector& F) {
  m_Fnew = F;
}

template <typename real_t>
void ThetaMethodSolver<real_t>::setSolver(
    la::LinearSolver::Type solver_type, la::LinearSolver::PrecondType pc_type) {
  m_solver.setType(solver_type);
  m_solver.setPreconditioner(pc_type);
}

template <typename real_t>
const la::Vector& ThetaMethodSolver<real_t>::getSolution() const {
  return m_uh;
}

// Explicit template instantiation
template class ThetaMethodSolver<double>;

}  // namespace timeintegration
}  // namespace vulpes
