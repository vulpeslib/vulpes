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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <chrono>
#include <iostream>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

constexpr std::size_t dim = 2;
using real_t = double;
using index_t = int32_t;
using namespace vulpes;

void solveAndComputeError(const auto& mesh, std::size_t order) {
  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<dim> force(
      [](const auto& pt) {
        return 12.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]);
      },
      order);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
      },
      order);

  fe::FeExpressionCellConstantTensor<dim> sigma([](const auto&, const auto&) {
    Eigen::Matrix2d sigma_vals;
    sigma_vals(0, 0) = 1.0;
    sigma_vals(0, 1) = 2.0;
    sigma_vals(1, 0) = 3.0;
    sigma_vals(1, 1) = 5.0;
    return Eigen::Matrix2d{sigma_vals};
  });
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(sigma * fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_rhs_exact = u_exact_expr * v;

  const Eigen::Index ndof = fe_space.getBasis().size();

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  fe::FeValues<dim> fe_values;
  sigma.precompute(fe_values, cell_manager.getCells());
  geometry::CartesianMapping<double, dim> map({1., 1.}, {0, 0});
  for (Eigen::Index i = 0; i < ndof; ++i) {
    for (Eigen::Index j = 0; j < ndof; ++j) {
      std::cout << i << j << std::endl;
      const auto p = wf_stiff.evaluatePoly(fe_values, i, j, 0, 0);
      const auto c = wf_stiff.evaluatePolyCoef(map, i, j);
      const auto pf =
          p.unaryExpr([](const auto& p) { return p.template to<double>(); });
      for (Eigen::Index ci = 0; ci < pf.rows(); ++ci) {
        for (Eigen::Index cj = 0; cj < pf.cols(); ++cj) {
          std::cout << pf(ci, cj) << std::endl;
        }
      }
      std::cout << c << std::endl;
      std::cout << "'---'" << std::endl;
    }
  }

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree integrator_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::SparseMatrix IA(dof_handler), SA(dof_handler), IAn(dof_handler),
      SAn(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    integrator_qfree.integrate(cell_id);

    const auto Alocs = integrator_simplexify.getIntegral(&wf_stiff);
    const auto Alocq = integrator_qfree.getIntegral(&wf_stiff);

    std::cout << Alocs << std::endl;
    std::cout << Alocq << std::endl;
    std::cout << (Alocs - Alocq).cwiseAbs().maxCoeff() << std::endl;
    std::cout << "=====" << std::endl;
  }
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();

  IA.compress();
  SA.compress();
  IAn.compress();
  SAn.compress();

  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, x);

  la::Vector residual(dof_handler);
  A.vmult(x, residual);
  residual.add(-1.0, rhs);
  std::cout << "residual: " << residual.norm() << std::endl;

  la::Vector u_exact(dof_handler);

  // Risolve il sistema Mprj * u_exact = rhs_exact
  la::LinearSolver solver_mass(
      la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver_mass.setOperators(Mprj);

  // Solves Mprj * u_exact = rhs_exact
  solver_mass.solve(rhs_exact, u_exact);
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      "/workspaces/vulpes/test/data/mesh/Mesh_P_20.vtk");

  index_t order = 1;
  solveAndComputeError(mesh, order);

  return 0;
}
