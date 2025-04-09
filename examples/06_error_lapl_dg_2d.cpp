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
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

int main(int argc, char* argv[]) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  mpi::MpiHandle::init(&argc, &argv);

  // Uncomment the following lines to read meshes from files
  const std::string path = "/workspaces/vulpes/test/data/";

  // Create a std::vector to store all the meshes
  std::vector<geometry::Mesh2D<real_t, index_t>> meshes;
  // Read the meshes from files and store them in the vecto
  meshes.push_back(
      geometry::mesh2d::read<real_t, index_t>(path + "mesh_P_20_err.vtk"));
  meshes.push_back(
      geometry::mesh2d::read<real_t, index_t>(path + "mesh_P_100_err.vtk"));
  meshes.push_back(
      geometry::mesh2d::read<real_t, index_t>(path + "mesh_P_200_err.vtk"));
  meshes.push_back(
      geometry::mesh2d::read<real_t, index_t>(path + "mesh_P_1000_err.vtk"));
  meshes.push_back(
      geometry::mesh2d::read<real_t, index_t>(path + "mesh_P_2000_err.vtk"));

  // Define the mesh for the unit square [0,1]x[0,1]
  /*const auto bottom_left = geometry::Point<real_t, 2>({0.0, 0.0});
  const auto top_right = geometry::Point<real_t, 2>({1.0, 1.0});
  const auto subdivisions =
      geometry::Point<index_t, 2>({5, 5});  // Adjust subdivisions as needed
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      bottom_left, top_right, subdivisions, false);*/

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());

  // Insert Matlab datas
  std::vector<double> h_vec = {
      0.395944542734375, 0.176496199151054, 0.128086595481263,
      0.063835821285564, 0.042842372434932};

  const index_t order = 2;

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 1.0);
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) {
        return 8 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]);
      },
      order);
  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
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
  auto wf_F_bnd = force * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  for (std::size_t i = 0; i < meshes.size(); i++) {
    dofs::DofHandler dof_handler(meshes[i]);
    dof_handler.distributeDofs(fe_space);

    assemble::WeakFormIntegratorSimplexify integrator_simplexify(
        meshes[i], dof_handler, std::tuple(&wf_F),
        std::tuple(&wf_IAn, &wf_SAn, &wf_F_dirichlet));
    assemble::WeakFormIntegratorQFree integrator_qfree(
        meshes[i], dof_handler, std::tuple(&wf_stiff, &wf_mass),
        std::tuple(&wf_IA, &wf_SA));

    la::SparseMatrix A(dof_handler), dGA(dof_handler);
    la::Vector rhs(dof_handler), x(dof_handler);
    const Eigen::Index ndof = fe_space.getBasis().size();
    for (index_t cell_id = 0; cell_id < meshes[i].numCells(); ++cell_id) {
      integrator_simplexify.integrate(cell_id);
      integrator_qfree.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& I = integrator_qfree.getIntegrals();
      {
        Eigen::Map<const Eigen::MatrixXd> Aloc(&I(0, 0, 0), ndof, ndof);
        A.insertValues(Aloc.data(), ii, ii, ndof);
        dGA.insertValues(Aloc.data(), ii, ii, ndof);
      }
      const auto& IFq = integrator_qfree.getFaceIntegrals();
      {
        Eigen::Map<const Eigen::MatrixXd> IAloc(&IFq(0, 0, 0), ndof, ndof);
        A.insertValues(IAloc.data(), ii, ii, ndof);
        A.insertValues(IAloc.data(), ii, ii, ndof, true);
      }
      {
        Eigen::Map<const Eigen::MatrixXd> SAloc(&IFq(0, 0, 1), ndof, ndof);
        dGA.insertValues(SAloc.data(), ii, ii, ndof);
        A.insertValues(SAloc.data(), ii, ii, ndof);
      }
      {
        const Eigen::VectorXd rhsloc =
            integrator_simplexify.getRhsIntegrals().col(0);
        const Eigen::VectorXd rhsloc_bnd =
            integrator_simplexify.getRhsFaceIntegrals().col(0);
        rhs.insertValues(rhsloc.data(), ii, ndof);
        rhs.insertValues(rhsloc_bnd.data(), ii, ndof);
      }

      const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
      const auto n_neighs = meshes[i].getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = meshes[i].getDualMap()[cell_id][ni];
        const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
        {
          Eigen::Map<const Eigen::MatrixXd> IAnloc(
              &IFn(0, 0, 0, ni), ndof, ndof);
          A.insertValues(IAnloc.data(), ii, iin, ndof);
          A.insertValues(IAnloc.data(), iin, ii, ndof, true);
        }

        {
          Eigen::Map<const Eigen::MatrixXd> SAnloc(
              &IFn(0, 0, 1, ni), ndof, ndof);
          A.insertValues(SAnloc.data(), ii, iin, ndof);
          dGA.insertValues(SAnloc.data(), ii, iin, ndof);
        }
      }
    }
    A.compress();
    dGA.compress();
    rhs.compress();

    la::LinearSolver solver(la::LinearSolver::LU, la::LinearSolver::None);
    solver.setOperators(A);
    solver.solve(rhs, x);

    la::Vector residual(dof_handler);
    A.vmult(x, residual);
    residual.add(-1.0, rhs);
    std::cout << "residual for mesh number " << i + 1 << ": " << residual.norm()
              << std::endl;

    la::Vector u_exact(dof_handler);
    la::SparseMatrix Mprj(dof_handler);

    // Assembla la matrice di massa Mprj
    assemble::WeakFormIntegratorQFree integrator_mass(
        meshes[i], dof_handler, std::tuple(&wf_mass), std::tuple());
    for (index_t cell_id = 0; cell_id < meshes[i].numCells(); ++cell_id) {
      integrator_mass.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& I = integrator_mass.getIntegrals();
      Eigen::Map<const Eigen::MatrixXd> Mloc(&I(0, 0, 0), ndof, ndof);
      Mprj.insertValues(Mloc.data(), ii, ii, ndof);
    }
    Mprj.compress();

    // Risolve il sistema Mprj * u_exact = rhs_exact
    la::LinearSolver solver_mass(la::LinearSolver::LU, la::LinearSolver::None);
    solver_mass.setOperators(Mprj);

    // Assembla il vettore rhs_exact usando u_exact_expr
    la::Vector rhs_exact(dof_handler);
    auto wf_rhs_exact = u_exact_expr * v;
    assemble::WeakFormIntegratorSimplexify integrator_exact(
        meshes[i], dof_handler, std::tuple(&wf_rhs_exact), std::tuple());
    for (index_t cell_id = 0; cell_id < meshes[i].numCells(); ++cell_id) {
      integrator_exact.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& I = integrator_exact.getRhsIntegrals();
      rhs_exact.insertValues(I.data(), ii, ndof);
    }
    rhs_exact.compress();

    // Solves Mprj * u_exact = rhs_exact
    solver_mass.solve(rhs_exact, u_exact);

    L2_errors[i] = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
    DG_errors[i] = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  std::vector<double> L2_conv_orders =
      postprocessing::compute_order(L2_errors, h_vec);
  std::vector<double> DG_conv_orders =
      postprocessing::compute_order(DG_errors, h_vec);
  std::cout << "L2 convergence orders: ";
  for (const auto& order : L2_conv_orders) {
    std::cout << order << " ";
  }
  std::cout << std::endl;
  std::cout << "DG convergence orders: ";
  for (const auto& order : DG_conv_orders) {
    std::cout << order << " ";
  }
  std::cout << std::endl;

  return 0;
}
