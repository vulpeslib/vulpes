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

constexpr std::size_t dim = 3;
using real_t = double;
using index_t = int32_t;
using namespace vulpes;

auto getPolyMeshes2D(const std::string& base_path) {
  std::vector<geometry::Mesh2D<real_t, index_t>> meshes;
  for (index_t nel : {8, 32, 128}) {
    meshes.push_back(
        geometry::mesh2d::read<real_t, index_t>(
            base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

auto getPolyMeshes3D(const std::string& base_path) {
  std::vector<geometry::Mesh3D<real_t, index_t>> meshes;
  for (index_t nel : {48, 384, 1296, 3072}) {
    meshes.push_back(
        geometry::mesh3d::readVTU<real_t, index_t>(
            base_path + "mesh_tet_" + std::to_string(nel) + "p.vtu"));
  }
  return meshes;
}

template <std::size_t Dim>
auto getCartesianMeshes(index_t n_lvls, bool tet_elem = false) {
  using MeshType = std::conditional_t<
      Dim == 2, geometry::Mesh2D<real_t, index_t>,
      std::conditional_t<Dim == 3, geometry::Mesh3D<real_t, index_t>, void>>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    if constexpr (Dim == 2) {
      meshes.push_back(
          geometry::mesh2d::rectangle<real_t, index_t>(
              {0.0, 0.0}, {1.0, 1.0}, {n, n}, false));
    } else if constexpr (Dim == 3) {
      meshes.push_back(
          geometry::mesh3d::rect_cuboid<real_t, index_t>(
              {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, tet_elem));
    }
    n = static_cast<index_t>(std::ceil(n * std::cbrt(2)));
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
};

ProbInfo solveAndComputeError(const auto& mesh, std::size_t order) {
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
               std::sin(2 * M_PI * pt[1]) * std::sin(2 * M_PI * pt[2]);
      },
      order + 2);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]) *
               std::sin(2 * M_PI * pt[2]);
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
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_rhs_exact = u_exact_expr * v;

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::SparseMatrix IA(dof_handler), SA(dof_handler), IAn(dof_handler),
      SAn(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    A.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);

    A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, true);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    IA.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    IA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof, true);
    SA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);
    rhs_exact.insertValues(
        int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    const auto check = [&](auto wf, index_t nid = 0) {
      const double err =
          (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf, nid))
              .cwiseAbs()
              .maxCoeff();
      if (err > 1e-8) {
        std::cout << "err: " << err << std::endl;
        std::cout << "WARNING: large error" << std::endl;
      }
    };
    check(&wf_stiff);
    check(&wf_mass);
    check(&wf_IA);
    check(&wf_SA);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      A.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof, true);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);
      dGA.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

      IAn.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      IAn.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof, true);
      SAn.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

      check(&wf_IAn, ni);
      check(&wf_SAn, ni);
    }
  }
  std::cout << "Finish assembly" << std::endl;
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();

  IA.compress();
  SA.compress();
  IAn.compress();
  SAn.compress();
  std::cout << "Finish compressing" << std::endl;

  const std::string nc = std::to_string(mesh.numCells());
  const std::string ps = std::to_string(order);
  const std::string tmp = nc + "_p" + ps;
  // A.saveAsMatlab("assemble_A_tet_" + tmp + ".m", "A_cpp");
  // Mprj.saveAsMatlab("assemble_M_tet_" + tmp + ".m", "M_cpp");
  // rhs.saveAsMatlab("assemble_rhs_tet_" + tmp + ".m", "rhs_cpp");

  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, x);
  std::cout << "Finish first solve" << std::endl;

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

  const auto errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
  const auto errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  // geometry::MeshExporter exporter(mesh);
  // exporter.save("tetra" + std::to_string(mesh.numCells()) + "_solution.vtu");

  return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  // Uncomment the following lines to read meshes from files
  const std::string path = "/workspaces/vulpes/test/data/";

  // const auto meshes = getCartesianMeshes<dim>(6);
  std::vector<geometry::Mesh3D<real_t, index_t>> meshes;

  if (argc > 2) {
    const auto mesh_type = std::string(argv[2]);
    if (mesh_type == "poly") {
      meshes = getPolyMeshes3D(path);
    } else if (mesh_type == "cart") {
      meshes = getCartesianMeshes<3>(argc > 3 ? std::atoi(argv[3]) : 8);
    } else if (mesh_type == "tet") {
      meshes = getCartesianMeshes<3>(argc > 3 ? std::atoi(argv[3]) : 8);
    } else {
      std::exit(-1);
    }
  } else {
    meshes = getPolyMeshes3D(path);
  }

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  index_t order = 1;
  if (argc > 1) {
    order = std::atoi(argv[1]);
    if (order < 1 || order > 16) {
      order = 1;
    }
  }
  std::cout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
  const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
  std::cout << "L2 convergence orders: " << L2_conv_orders << std::endl;
  std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;

  return 0;
}
