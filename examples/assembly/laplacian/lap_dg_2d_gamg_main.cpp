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

// ========== MINIMAL GAMG EXAMPLE ==========
// Problem: -Delta u = f on [0,1] x [0,1] with Dirichlet boundary conditions
// Discretization: symmetric interior penalty DG, modal Legendre basis
// Solver: CG preconditioned with PETSc GAMG (smoothed aggregation AMG)
//
// Exact Solution: u(x,y) = x^2 + y^2
// Forcing Term:   f(x,y) = -4
//
// The exact solution is a quadratic polynomial, so for order >= 2 it belongs
// to the discrete space and the L2 error is only limited by the tolerance of
// the linear solver.
//
// Usage: lap_dg_2d_gamg_main [order] [n_cells_per_side]
// ==========================================

#include <iostream>
#include <string>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/la/gamg.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

constexpr std::size_t dim = 2;
using index_t = int32_t;
using namespace vulpes;

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  const std::size_t order = argc > 1 ? std::stoul(argv[1]) : 2;
  const index_t n = argc > 2 ? std::stoi(argv[2]) : 32;
  std::cout << "order: " << order << ", mesh: " << n << "x" << n << "\n";

  const auto mesh = geometry::mesh2d::rectangle<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {n, n}, false);

  // ====== WEAK FORMS (symmetric interior penalty) ======
  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  // -0.5 on interior faces (average), -1 on boundary faces
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<dim> force(
      [](const auto&) { return -4.0; }, 0);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [](const auto& pt) { return pt[0] * pt[0] + pt[1] * pt[1]; }, 2);
  auto nrm = fe::normal(fe_space);

  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_IA = bc * fe::inner(nrm, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(nrm, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F = force * v;
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(nrm, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify integrator(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));

  // ====== ASSEMBLY ======
  // The dofs of a DG cell form a block: GAMG aggregates whole cells
  const Eigen::Index ndof = fe_space.getBasis().size();
  la::SparseMatrix A(dof_handler, la::SparseMatrix::Plain, 1, ndof);
  la::Vector rhs(dof_handler), x(dof_handler);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    A.insertValues(integrator.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    // interior average term and its transpose (symmetric formulation)
    A.insertValues(integrator.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(
        integrator.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    A.insertValues(integrator.getIntegral(&wf_SA).data(), ii, ii, ndof);

    rhs.insertValues(integrator.getIntegral(&wf_F).data(), ii, ndof);
    rhs.insertValues(
        integrator.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(
          integrator.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof);
      A.insertValues(
          integrator.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof,
          la::RowMajor);
      A.insertValues(
          integrator.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
    }
  }
  A.compress();
  rhs.compress();

  // ====== SOLVE WITH CG + GAMG ======
  // GAMG needs the near null space of the Laplacian: the constant function
  A.setNearNullSpace(
      la::constantModalCoefficients(cell_manager, dof_handler));

  la::DataGAMG gamg_data;
  gamg_data.point_block_smoother = true;
  la::LinearSolver solver(la::LinearSolver::CG, la::LinearSolver::GAMG);
  solver.setOptionsGAMG(gamg_data);
  solver.setTolerances(1e-12, 1e-14, PETSC_DEFAULT, 1000);
  solver.setOperators(A);
  solver.solve(rhs, x);
  solver.printConvergenceInfo();

  // ====== ERROR ======
  const double errL2 = assemble::dg::computeL2Error(
      mesh, cell_manager, dof_handler, x, u_exact_expr);
  std::cout << "L2 error: " << errL2 << std::endl;

  return 0;
}
