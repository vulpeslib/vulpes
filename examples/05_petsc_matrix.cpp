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

#include <vector>

#include <vulpes/assemble/integrator_vem.hpp>
#include <vulpes/fe/fe_spaces/fe_scaled_monomials.hpp>
#include <vulpes/geometry/mesher.hpp>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/vvutils.hpp"

int main(int argc, char* argv[]) {
  using namespace vulpes;
  const int32_t order = 2;

  mpi::MpiHandle::init(&argc, &argv);

  using MeshType = geometry::Mesh2D<double, int32_t>;
  using ParallelMeshType = geometry::ParallelMesh<MeshType>;
  ParallelMeshType parallel_mesh;
  std::unique_ptr<MeshType> mesh_ptr;
  std::cout << "generating mesh on rank 0" << std::endl;
  if (mpi::root()) {
    mesh_ptr =
        std::make_unique<MeshType>(geometry::mesh2d::rectangle<double, int32_t>(
            {0, 0.}, {2., 3}, {5, 8}, true));
  }
  std::cout << "initFromRank0" << std::endl;
  parallel_mesh.initFromRank0(std::move(mesh_ptr));
  std::cout << "finish building parallel mesh" << std::endl;

  dofs::DofHandler<ParallelMeshType> dof_handler(parallel_mesh);
  fe::FeSpaceLagrangeCP<2> fe_space(order);
  dof_handler.distributeDofs(fe_space);

  Profiler::start("assemble-init");
  la::SparseMatrix system_matrix(dof_handler);
  Profiler::stop("assemble-init");
  const auto n_loc = dof_handler.getCellToDof()[0].size();
  Eigen::MatrixXd loc_mat = Eigen::MatrixXd::Ones(n_loc, n_loc);
  std::cout << "parallel_mesh.numCells()" << parallel_mesh.numCells()
            << std::endl;
  std::cout << "dof_handler.getCellToDof().size()"
            << dof_handler.getCellToDof().size() << std::endl;

  Profiler::start("assemble-cache");
  for (int32_t cell_id = 0; cell_id < parallel_mesh.numCells(); ++cell_id) {
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    system_matrix.insertValues(loc_mat.data(), ii, ii, n_loc);
  }
  Profiler::stop("assemble-cache");
  PROFILE(system_matrix.compress());
  Profiler::print();
  system_matrix.print();
  return 0;
}
