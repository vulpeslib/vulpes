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
    const la::Vector& F)
    : m_dt(dt),
      m_theta(theta),
      m_T(T),
      m_time(t0),  // Initialize time with t0
      m_M(M),
      m_A(A),
      m_Mprj(Mprj),
      m_uh(u0),
      m_uold(u0),
      m_Fold(F),
      m_Fnew(F),
      // NOTE: stai attento alla sparsity pattern, se si puo` riutilizzare da quella dei dati
      m_LHS(Mprj.getMatrixSizes()),
      m_RHS(Mprj.getMatrixSizes()),
      m_solver() {
  assembleStaticSystem();
}

template <typename real_t>
void ThetaMethodSolver<real_t>::assembleStaticSystem() {
  m_LHS = m_Mprj;                              // Initialize LHS with Mprj
  // NOTE: reminder che nel caso di dt adattivo
  //       si puo` ri-utilizzare lo sparsity pattern della matrice
  //       e salvare qualcosina in termini di costo computazionale
  // NOTE: qua si ha l'esatto sparsity pattern del primo argomento
  //       visto che inizialmente LHS e` vuoto (solo zeri)
  m_LHS.addScaledMatrix(m_A, m_dt * m_theta);  // Add dt * theta * A
  m_LHS.addScaledMatrix(m_M, m_dt * m_theta);  // Add dt * theta * M

  m_RHS = m_Mprj;  // Initialize RHS with Mprj
  m_RHS.addScaledMatrix(
      m_A, -m_dt * (1.0 - m_theta));  // Add -dt * (1 - theta) * A
  m_RHS.addScaledMatrix(
      m_M, -m_dt * (1.0 - m_theta));  // Add -dt * (1 - theta) * M

  m_LHS.compress();
  m_RHS.compress();
}

template <typename real_t>
void ThetaMethodSolver<real_t>::step() {
  std::cout << " - Time: " << m_time << std::endl;

  // Increment time by dt
  m_time += m_dt;

  // computeForcingTerm(m_Fnew);  // Use the class member t

  // NOTE: se rhs diventa un membro della classe si puo` evitare la sua 
  //       allocazione/deallocazione ad ogni step
  la::Vector rhs(m_Fnew.getVectorSizes());
  m_RHS.vmult(m_uold, rhs);
  rhs.add(m_dt * m_theta, m_Fnew);
  rhs.add(m_dt * (1.0 - m_theta), m_Fold);

  // Solve the linear system
  m_solver.setOperators(m_LHS);
  m_solver.solve(rhs, m_uh);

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
/*template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::computeForcingTerm(
    la::Vector& F) {
  F.zero();

  fe::FeExpressionFunctionWrapper<Dim> wrapper =
      m_forcingfunction(m_time);  // Use the class member t

  fe::TrialFunction u(m_fespace);
  fe::TestFunction v(m_fespace);
  auto wf_f = wrapper * v;

  assemble::WeakFormIntegratorSimplexify integrator(
      m_mesh, m_cellmanager, std::tuple(&wf_f), std::tuple());

  for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id);
    const auto& rhs_loc = integrator.getRhsIntegrals();
    const auto ii = m_dofhandler.getCellToDof()[cell_id].data();
    const Eigen::Index ndof = m_fespace.getBasis().size();
    F.insertValues(&rhs_loc(0, 0), ii, ndof);
  }

  F.compress();
}*/

template <typename real_t>
const la::Vector& ThetaMethodSolver<real_t>::getSolution() const {
  return m_uh;
}

// Explicit template instantiation
template class ThetaMethodSolver<double>;

}  // namespace timeintegration
}  // namespace vulpes
