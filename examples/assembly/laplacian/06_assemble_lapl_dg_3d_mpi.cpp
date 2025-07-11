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
#include "vulpes/geometry/parallel_mesh.hpp"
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
using scalar_t = double;
using index_t = int32_t;
using namespace vulpes;

auto getMesh(const std::string& mesh_type, index_t nel2d) {
  const index_t nel = std::round(std::sqrt(nel2d));
  if (mesh_type == "poly") {
    const std::string path = "/workspaces/vulpes/test/data/";
    const auto mesh_2d = geometry::mesh2d::read<scalar_t, index_t>(
        path + "/mesh/Mesh_P_" + std::to_string(nel2d) + ".vtu");
    return geometry::Mesh3D<scalar_t, index_t>::extrude(mesh_2d, {0, 1.}, nel);
  } else if (mesh_type == "cart") {
    return geometry::mesh3d::rect_cuboid<scalar_t, index_t>(
        {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {nel, nel, nel}, false);
  } else if (mesh_type == "tet") {
    return geometry::mesh3d::rect_cuboid<scalar_t, index_t>(
        {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {nel, nel, nel}, true);
  } else {
    std::cout << "ERROR: unknown mesh type " << mesh_type << std::endl;
    std::exit(-1);
  }
}

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
};

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  index_t order = 1;
  if (argc > 1) {
    order = std::atoi(argv[1]);
    if (order < 1 || order > 16) {
      order = 1;
    }
  }
  std::cout << "Solving with P" << order << std::endl;

  std::string mesh_type = argc > 2 ? argv[2] : "cart";
  index_t nel = argc > 3 ? std::atoi(argv[3]) : 8;

  index_t dof_distrib_type = argc > 4 ? std::atoi(argv[4]) : 0;

  std::cout << "Init parallel mesh" << std::endl;
  using MeshType = geometry::Mesh3D<scalar_t, index_t>;
  geometry::ParallelMesh<MeshType> mesh(
      [&]() { return getMesh(mesh_type, nel); });

  std::cout << "num cells: " << mesh.numCells() << std::endl;

  std::cout << "Creating FE space and weak forms" << std::endl;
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

  std::cout << "Init cell manager" << std::endl;
  assemble::CellManager cell_manager(mesh, fe_space);
  std::cout << "Init dof handler" << std::endl;
  dofs::DofHandler dof_handler(mesh);
  std::cout << "Distributing dofs" << std::endl;
  dof_handler.distributeDofs(fe_space);
  if (dof_distrib_type == 2) {
    dof_handler.renumberMpiSubdomainWise();
  }
  dof_handler.finalize();

  std::cout << "Init integrators" << std::endl;
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  std::cout << "Init LA structures" << std::endl;
  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();

  std::cout << "dof_handler.getCellToDof()" << std::endl;
  std::cout << dof_handler.getCellToDof() << std::endl;

  std::cout << "mesh.localToGlobal(dim)" << std::endl;
  std::cout << mesh.localToGlobal(dim) << std::endl;

  // std::cout << "Start assembly" << std::endl;
  // for (index_t cell_id = 0; cell_id < mesh.nLocEntity(dim); ++cell_id) {
  //   int_smplx.integrate(cell_id);
  //   int_qfree.integrate(cell_id);

  //   // TODO: test 3 versions of ii
  //   std::vector<index_t> idxs(ndof);
  //   if (dof_distrib_type == 0) {
  //     const auto glob_cell_id = mesh.localToGlobal(dim)[cell_id];
  //     std::iota(idxs.begin(), idxs.end(), glob_cell_id * ndof);
  //   }
  //   // 0. manual using the loc to glob cell entity
  //   // 1. dof handler with no reordering
  //   // 2. dof handler with reordering
  //   const auto ii = (dof_distrib_type == 0)
  //                       ? idxs.data()
  //                       : dof_handler.getCellToDof()[cell_id].data();

  //   const Eigen::MatrixXd Aloc =
  //       Eigen::MatrixXd::Constant(ndof, ndof, cell_id * 1e2 + mpi::rank());
  //   A.insertValues(Aloc.data(), ii, ii, ndof);
  //   // dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
  //   // Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);

  //   // A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
  //   // A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, true);
  //   // dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
  //   // A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

  //   // rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);
  //   // rhs_exact.insertValues(
  //   //     int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
  //   // rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii,
  //   // ndof);

  //   // const auto n_neighs = mesh.getDualMap()[cell_id].size();
  //   // for (index_t ni = 0; ni < n_neighs; ++ni) {
  //   //   const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
  //   //   const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
  //   //   A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin,
  //   //   ndof); A.insertValues(
  //   //       int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof, true);
  //   //   A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin,
  //   //   ndof); dGA.insertValues(
  //   //       int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);
  //   // }
  // }
  // std::cout << "End assembly" << std::endl;
  // A.compress();
  // dGA.compress();
  // rhs.compress();
  // Mprj.compress();
  // rhs_exact.compress();

  // A.saveAsMatlab("A_mpi_test" + std::to_string(mpi::rank()) + ".m", "A");

  return 0;
}
