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

// Author: Emanuele Caruso <emanuele1.caruso@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {

TEST(ErrorIntegralTest, ScalarExpressionIntegration2D) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;

  // Load mesh from test data
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      path + "mesh/mesh_periodic_p0_voronoi.vtu");

  // Setup FE space
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(1);

  // Setup dof handler and cell manager
  dofs::DofHandler dof_handler(mesh);
  assemble::CellManager cell_manager(mesh, fe_space);

  // Define exact solution: sin(2*pi*x)*sin(2*pi*y)
  auto u_exact_expr = fe::FeExpressionFunctionWrapper<Dim>(
      [](const auto& pt) {
        const double pi = M_PI;
        return std::sin(2.0 * pi * pt(0)) * std::sin(2.0 * pi * pt(1));
      },
      16);

  // Test 1: Integral of exact solution should be ~0
  double integral_u_exact =
      assemble::dg::integrateFeExpression(mesh, cell_manager, u_exact_expr);
  EXPECT_NEAR(integral_u_exact, 0.0, 1e-10);

  // Test 2: Integral of u_exact^2 should be 0.25
  auto u_exact_squared = u_exact_expr * u_exact_expr;
  double integral_u_exact_squared =
      assemble::dg::integrateFeExpression(mesh, cell_manager, u_exact_squared);
  EXPECT_NEAR(integral_u_exact_squared, 0.25, 1e-6);

  // Test 3: Integral of constant function should equal domain area
  fe::FeExpressionConstant<Dim> const_expr(1.0);
  double integral_const =
      assemble::dg::integrateFeExpression(mesh, cell_manager, const_expr);
  double domain_area = 0.0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    domain_area += cell_ptr->measure();
  }
  EXPECT_NEAR(domain_area, 1.0, 1e-10);
  EXPECT_NEAR(integral_const, domain_area, 1e-10);
}

TEST(ErrorH1Integral, GradientScalarExpressionIntegration2D) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");

  const index_t order = 2;
  // const auto P = internal::computePermutationMatrix(order);

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);

  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& /*pt*/) { return 0.0; }, order + 2);

  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [](const auto& pt) { return (pt[0] + pt[1]); }, order);

  fe::FeExpressionFunctionWrapper<Dim, Dim> grad_u_exact_expr(
      [](const Eigen::Vector2d& /*pt*/) -> Eigen::Vector2d {
        return Eigen::Vector2d{1.0, 1.0};
      },
      order);

  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));

  la::SparseMatrix A(dof_handler), SA(dof_handler), SAn(dof_handler);

  la::Vector rhs(dof_handler);
  la::Vector x(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // Integrate all weak-form terms on the current cell.
    int_smplx.integrate(cell_id);

    // Map local DOFs (cell-based DG) to global indices.
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    A.insertValues(int_smplx.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    A.insertValues(int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(
        int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    A.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // Assemble RHS volume load and Dirichlet boundary contribution.
    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);

    // Boundary contribution
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      // Assemble neighbor coupling blocks across each face.
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof);
      // Add transpose
      A.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof,
          la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
    }
  }
  // Compress all matrices after assembly
  A.compress();
  rhs.compress();
  SA.compress();
  SAn.compress();

  // Solve the linear system with PETSC
  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, x);

  const double errH1int = assemble::dg::computeH1SemiError(
      mesh, cell_manager, dof_handler, x, grad_u_exact_expr);
  std::cout << "H1 Semi-error (integration-based): " << errH1int << "\n";
  EXPECT_NEAR(errH1int, 0.0, 1e-13);
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
