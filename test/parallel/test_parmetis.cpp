// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include <gtest/gtest.h>
#include <parmetis.h>

#include <iostream>
#include <memory>
#include <utility>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {

TEST(Parmetis, Unconnected) {
  std::cout << "Parmetis Test" << std::endl;

  int rank = mpi::rank();
  int size = mpi::size();

  // Simple mesh example: each process has 1000 vertices
  idx_t nVertices = 5;
  idx_t ncon = 1;  // Number of constraints

  // Setup graph data
  assert(size == 2);
  std::vector<idx_t> vtxdist = {0, 5, 10};

  // Create adjacency structure (simple 1D mesh)
  std::vector<idx_t> xadj = (rank == 0) ? std::vector<idx_t>{0, 1, 3, 5, 7, 9}
                                        : std::vector<idx_t>{0, 2, 4, 6, 8, 9};
  std::vector<idx_t> adjncy =
      (rank == 0) ? std::vector<idx_t>{2, 8, 3, 0, 4, 1, 5, 2, 6}
                  : std::vector<idx_t>{3, 7, 4, 8, 5, 9, 6, 1, 7};

  if (mpi::root()) {
    std::vector<idx_t> adjncy_tmp;
    std::cout << "rank 0 | adjncy: " << adjncy << std::endl;
    for (int i = 1; i < size; ++i) {
      mpi::recv(adjncy_tmp, i);
      std::cout << "rank " << i << " | adjncy: " << adjncy_tmp << std::endl;
    }
  } else {
    mpi::send(adjncy, 0);
  }

  // Vertex weights and sizes
  std::vector<idx_t> part(nVertices);

  // ParMETIS parameters
  idx_t wgtflag = 0;
  idx_t numflag = 0;
  idx_t nparts = size;
  real_t ubvec = 1.05;
  idx_t options[3] = {1, 0, 15};
  idx_t edgecut;

  std::vector<real_t> tpwgts(nparts);
  for (int i = 0; i < size; ++i) {
    tpwgts[i] = 1. / nparts;
  }

  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  ParMETIS_V3_PartKway(
      vtxdist.data(), xadj.data(), adjncy.data(), nullptr, nullptr, &wgtflag,
      &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &edgecut,
      part.data(), &comm);

  if (mpi::root()) {
    std::cout << "Partitioning completed. Edge cuts: " << edgecut << std::endl;
    std::cout << "rank 0 | part: " << part << std::endl;
    for (int i = 1; i < size; ++i) {
      mpi::recv(part, i);
      std::cout << "rank " << i << " | part: " << part << std::endl;
    }
  } else {
    mpi::send(part, 0);
  }
}

TEST(Parmetis, Mesh2D) {
  using MeshType = geometry::Mesh2D<double, int32_t>;
  geometry::ParallelMesh<MeshType> parallel_mesh;
  std::unique_ptr<MeshType> mesh_ptr;
  std::cout << "generating mesh on rank 0" << std::endl;
  if (mpi::root()) {
    mesh_ptr =
        std::make_unique<MeshType>(geometry::mesh2d::rectangle<double, int32_t>(
            {0, 0.}, {2., 3}, {10, 15}, true));
  }
  std::cout << "initFromRank0" << std::endl;
  parallel_mesh.initFromRank0(std::move(mesh_ptr));
  std::cout << "finish building parallel mesh" << std::endl;

  for (int order : {1, 2, 3}) {
    dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
    fe::FeSpaceLagrangeCP<2> fe_space(order);
    dof_handler.distributeDofs(fe_space);
    std::cout << "deallocation done" << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Barrier(MPI_COMM_WORLD);
    if (mpi::root()) {
      std::cout << "serial dof handler" << std::endl;
      dofs::DofHandler<MeshType> serial_dof_handler(
          parallel_mesh.getRank0Mesh());
      serial_dof_handler.distributeDofs(fe_space);
      std::cout << "sparsity" << std::endl;
      std::cout << serial_dof_handler.getSparsityPattern() << std::endl;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Barrier(MPI_COMM_WORLD);
  }

  dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
  fe::FeSpaceModalLegendreDQ<2> fe_space(2);
  dof_handler.distributeDofs(fe_space);

  MPI_Barrier(MPI_COMM_WORLD);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  MPI_Barrier(MPI_COMM_WORLD);
  if (mpi::root()) {
    std::cout << "serial dof handler" << std::endl;
    dofs::DofHandler<MeshType> serial_dof_handler(parallel_mesh.getRank0Mesh());
    serial_dof_handler.distributeDofs(fe_space);
    std::cout << "sparsity" << std::endl;
    std::cout << serial_dof_handler.getSparsityPattern() << std::endl;
  } else {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  MPI_Barrier(MPI_COMM_WORLD);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  MPI_Barrier(MPI_COMM_WORLD);
}

TEST(Parmetis, Mesh3D) {
  using MeshType = geometry::Mesh3D<double, int32_t>;
  geometry::ParallelMesh<MeshType> parallel_mesh;
  std::unique_ptr<MeshType> mesh_ptr;
  std::cout << "generating mesh on rank 0" << std::endl;
  if (mpi::root()) {
    mesh_ptr = std::make_unique<MeshType>(
        geometry::mesh3d::rect_cuboid<double, int32_t>(
            {0, 0., 0.}, {1., 2, 3}, {4, 5, 6}, false));
  }
  MPI_Barrier(MPI_COMM_WORLD);
  std::cout << "initFromRank0" << std::endl;
  parallel_mesh.initFromRank0(std::move(mesh_ptr));

  for (int order : {1, 2, 3}) {
    dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
    fe::FeSpaceLagrangeCP<3> fe_space(order);
    dof_handler.distributeDofs(fe_space);
    std::cout << "deallocation done" << std::endl;

    MPI_Barrier(MPI_COMM_WORLD);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Barrier(MPI_COMM_WORLD);
    if (mpi::root()) {
      std::cout << "serial dof handler" << std::endl;
      dofs::DofHandler<MeshType> serial_dof_handler(
          parallel_mesh.getRank0Mesh());
      serial_dof_handler.distributeDofs(fe_space);
      std::cout << "sparsity" << std::endl;
      std::cout << serial_dof_handler.getSparsityPattern() << std::endl;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Barrier(MPI_COMM_WORLD);
  }

  {
    dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
    fe::FeSpaceModalLegendreDQ<3> fe_space(2);
    dof_handler.distributeDofs(fe_space);

    MPI_Barrier(MPI_COMM_WORLD);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Barrier(MPI_COMM_WORLD);
    if (mpi::root()) {
      std::cout << "serial dof handler" << std::endl;
      dofs::DofHandler<MeshType> serial_dof_handler(
          parallel_mesh.getRank0Mesh());
      serial_dof_handler.distributeDofs(fe_space);
      std::cout << "sparsity" << std::endl;
      std::cout << serial_dof_handler.getSparsityPattern() << std::endl;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MPI_Barrier(MPI_COMM_WORLD);
  }
}

}  // namespace vulpes
