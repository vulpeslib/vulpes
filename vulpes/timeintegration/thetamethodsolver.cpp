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

// Authors: Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>,
//          Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#include "vulpes/timeintegration/thetamethodsolver.hpp"

#include <petscmat.h>  // Include PETSc for MatAXPY

#include <iostream>

namespace vulpes {
namespace timeintegration {

template <std::size_t Dim, typename real_t, typename index_t>
ThetaMethodSolver<Dim, real_t, index_t>::ThetaMethodSolver(
    real_t dt,
    real_t theta,
    real_t t0,
    real_t T,
    bool is_error,
    fe::FeSpaceModalLegendreDQ<Dim>& fe_space,
    const geometry::Mesh2D<real_t, index_t>& mesh,
    std::shared_ptr<const la::SparseMatrix> M,
    std::shared_ptr<const la::SparseMatrix> A,
    std::shared_ptr<const la::SparseMatrix> Mprj,
    ForcingFunction forcing_function)
    : m_dt(dt),
      m_theta(theta),
      m_T(T),
      m_iserror(is_error),
      m_time(t0),  // Initialize time with t0
      m_fespace(fe_space),
      m_mesh(mesh),
      m_dofhandler(mesh),
      m_cellmanager(mesh, fe_space),
      m_M(std::move(M)),
      m_A(std::move(A)),
      m_Mprj(std::move(Mprj)),
      m_LHS(m_dofhandler),
      m_RHS(m_dofhandler),
      m_uold(m_dofhandler),
      m_uh(m_dofhandler),
      m_Fnew(m_dofhandler),
      m_interror(0.0),
      m_forcingfunction(std::move(forcing_function)) {
  m_dofhandler.distributeDofs(fe_space);
  assembleStaticSystem();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::assembleStaticSystem() {
  m_LHS = *m_Mprj;
  MatAXPY(
      m_LHS.getPetscMatrix(), m_dt * m_theta, m_A->getPetscMatrix(),
      DIFFERENT_NONZERO_PATTERN);
  MatAXPY(
      m_LHS.getPetscMatrix(), m_dt * m_theta, m_M->getPetscMatrix(),
      DIFFERENT_NONZERO_PATTERN);

  m_RHS = *m_Mprj;
  MatAXPY(
      m_RHS.getPetscMatrix(), -m_dt * (1.0 - m_theta), m_A->getPetscMatrix(),
      DIFFERENT_NONZERO_PATTERN);
  MatAXPY(
      m_RHS.getPetscMatrix(), -m_dt * (1.0 - m_theta), m_M->getPetscMatrix(),
      DIFFERENT_NONZERO_PATTERN);

  m_LHS.compress();
  m_RHS.compress();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::setInitialCondition(
    const la::Vector& u0) {
  m_uold = u0;
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::initialize() {
  computeForcingTerm(m_Fnew);  // Use the class member t
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::step() {
  std::cout << " - Time: " << m_time << std::endl;

  // Increment time by dt
  m_time += m_dt;

  la::Vector F_old = m_Fnew;
  computeForcingTerm(m_Fnew);  // Use the class member t

  la::Vector rhs(m_dofhandler);
  m_RHS.vmult(m_uold, rhs);
  rhs.add(m_dt * m_theta, m_Fnew);
  rhs.add(m_dt * (1.0 - m_theta), F_old);

  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(m_LHS);
  solver.solve(rhs, m_uh);

  if (m_iserror) {
    computeError();  // Use the class member t
  }

  m_uold = m_uh;
}

template <std::size_t Dim, typename real_t, typename index_t>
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
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::computeError() {
  std::cout << "[TODO] implement computeError(t = " << m_time
            << ")\n";  // Use the class member t
}

template <std::size_t Dim, typename real_t, typename index_t>
const la::Vector& ThetaMethodSolver<Dim, real_t, index_t>::getSolution() const {
  return m_uh;
}

template <std::size_t Dim, typename real_t, typename index_t>
double ThetaMethodSolver<Dim, real_t, index_t>::getIntegratedError() const {
  return m_interror;
}

// Explicit template instantiation
template class ThetaMethodSolver<2, double, int32_t>;

}  // namespace timeintegration
}  // namespace vulpes
