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

#include <mpi.h>

#include <fstream>
#include <iostream>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vvutils.hpp"

using namespace vulpes;
int main(int argc, char** argv) {
  mpi::MpiHandle::init(argc, argv);

  using MeshType = geometry::Mesh3D<double, int32_t>;
  geometry::ParallelMesh<MeshType> parallel_mesh;
  std::unique_ptr<MeshType> mesh_ptr;
  std::cout << "generating mesh on rank 0" << std::endl;
  if (mpi::root()) {
    mesh_ptr = std::make_unique<MeshType>(
        geometry::mesh3d::rect_cuboid<double, int32_t>(
            {0, 0., 0.}, {1., 2, 3}, {32, 32, 32}, true));
  }
  std::cout << "initFromRank0" << std::endl;
  parallel_mesh.initFromRank0(std::move(mesh_ptr));

  for (int order : {1, 2, 3}) {
    std::cout << "building dof handler" << std::endl;
    dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
    std::cout << "building fe space" << std::endl;
    fe::FeSpaceLagrangeCP<3> fe_space(order);
    std::cout << "distributing dofs" << std::endl;
    dof_handler.distributeDofs(fe_space);
    std::cout << "deallocation done" << std::endl;
  }

  dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
  fe::FeSpaceModalLegendreDQ<3> fe_space(4);
  dof_handler.distributeDofs(fe_space);


  ////////////////////////////////////////////////////////////////////////////

  const auto rank = mpi::rank();
  auto j = Profiler::dumpJson();
  std::ostringstream fname;
  fname << "profile_rank_" << rank << ".json";
  std::ofstream ofs(fname.str());
  if (!ofs) {
    std::cerr << "Rank " << rank << ": failed to open " << fname.str() << "\n";
  } else {
    ofs << j.dump(2) << std::endl;
    std::cout << "Rank " << rank << ": wrote profiling data to " << fname.str()
              << "\n";
  }

  return 0;
}
