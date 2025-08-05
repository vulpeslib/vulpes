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

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  // Uncomment the following lines to read meshes from files
  const std::string path = "/workspaces/vulpes/test/data/";

  // const auto meshes = getCartesianMeshes<dim>(6);
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");

  index_t order = 1;
  if (argc > 1) {
    order = std::atoi(argv[1]);
    if (order < 1 || order > 16) {
      order = 1;
    }
  }
  std::cout << "Solving with P" << order << std::endl;

  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  la::Vector U(dof_handler);
  for(int i = 0; i < dof_handler.ndofs(); ++i) {
    U.setValue(i, i / 10.0);
  }
  U.compress();

  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);

  fe::FeExpressionFeProjection<
      dim, 1, decltype(fe_space), decltype(dof_handler)>
      wf_U(U, fe_space, dof_handler);

  auto wf_mass = u * v;
  auto wf_nonlinear = (wf_U * u) * v;

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_mass, &wf_nonlinear));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_mass, &wf_nonlinear));

  la::SparseMatrix A(dof_handler), Mprj(dof_handler);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);

    std::cout << int_smplx.getIntegral(&wf_nonlinear) << std::endl;
    std::cout << int_qfree.getIntegral(&wf_nonlinear) << std::endl;
    std::cout << "------" << std::endl;
  }

  return 0;
}
