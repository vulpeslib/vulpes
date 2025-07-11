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
#include "vulpes/fe/fe_spaces/fe_lagrange_tensor.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/vvutils.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {

TEST(Parmetis, Test) {
  int rank = mpi::rank();
  int size = mpi::size();

  // Simple mesh example: each process has 1000 vertices
  idx_t n_vertices = 100;
  idx_t ncon = 1;  // Number of constraints

  // Setup graph data
  std::vector<idx_t> vtxdist((size + 1));
  for (int i = 0; i <= size; i++) {
    vtxdist[i] = i * n_vertices;
  }

  // Create adjacency structure (simple 1D mesh)
  std::vector<idx_t> xadj(n_vertices + 1);
  std::vector<idx_t> adjncy(n_vertices * 2);

  for (idx_t i = 0; i < n_vertices; i++) {
    xadj[i] = i * 2;
    adjncy[i * 2] = vtxdist[rank] + ((i + n_vertices - 1) % n_vertices);
    adjncy[i * 2 + 1] = vtxdist[rank] + ((i + 1) % n_vertices);
  }
  xadj[n_vertices] = n_vertices * 2;

  // Vertex weights and sizes
  std::vector<idx_t> part(n_vertices);

  // ParMETIS parameters
  idx_t wgtflag = 0;
  idx_t numflag = 0;
  idx_t nparts = size;
  real_t ubvec = 1.05;
  idx_t options[3] = {1, 0, 15};
  idx_t edgecut;

  std::vector<real_t> tpwgts(nparts);
  for (int i = 0; i < size; ++i) {
    tpwgts[i] = 1. / static_cast<double>(nparts);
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

namespace internal {
template <typename FeSpaceType>
void runSparsityTest(
    const std::string& test_info, const FeSpaceType& fe_space, bool simplex) {
  constexpr auto Dim = FeSpaceType::dim;
  using Mesh2D = geometry::Mesh2D<double, int32_t>;
  using Mesh3D = geometry::Mesh3D<double, int32_t>;
  using MeshType = std::conditional_t<Dim == 2, Mesh2D, Mesh3D>;
  geometry::ParallelMesh<MeshType> parallel_mesh([simplex]() {
    if constexpr (Dim == 2) {
      return geometry::mesh2d::rectangle<double, int32_t>(
          {0, 0.}, {2., 3}, {10, 15}, simplex);
    }
    if constexpr (Dim == 3) {
      return geometry::mesh3d::rect_cuboid<double, int32_t>(
          {0, 0., 0.}, {1., 2, 3}, {4, 5, 6}, simplex);
    }
  });

  dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();
  const auto mpi_sp_pat = dof_handler.gatherSparsityPatternRank0();

  if (mpi::root()) {
    dofs::DofHandler<MeshType> serial_dof_handler(parallel_mesh.getRank0Mesh());
    serial_dof_handler.distributeDofs(fe_space);
    serial_dof_handler.finalize();

    EXPECT_EQ(mpi_sp_pat, serial_dof_handler.getSparsityPattern())
        << "Sparsity pattern mismatch in test: " << test_info;
  }
}
}  // namespace internal

TEST(Parmetis, MeshTria2D) {
  internal::runSparsityTest("LagrangeCP-1", fe::FeSpaceLagrangeCP<2>(1), true);
  internal::runSparsityTest("LagrangeCP-2", fe::FeSpaceLagrangeCP<2>(2), true);
  internal::runSparsityTest("LagrangeCP-3", fe::FeSpaceLagrangeCP<2>(3), true);
  internal::runSparsityTest("ModDQ-3", fe::FeSpaceModalLegendreDQ<2>(3), true);
}

TEST(Parmetis, MeshQuad2D) {
  internal::runSparsityTest("LagrangeCQ-1", fe::FeSpaceLagrangeCQ<2>(1), false);
  internal::runSparsityTest("LagrangeCQ-2", fe::FeSpaceLagrangeCQ<2>(2), false);
  internal::runSparsityTest("LagrangeCQ-3", fe::FeSpaceLagrangeCQ<2>(3), false);
  internal::runSparsityTest("ModDQ-3", fe::FeSpaceModalLegendreDQ<2>(3), false);
}

TEST(Parmetis, MeshTet3D) {
  internal::runSparsityTest("LagrangeCP-1", fe::FeSpaceLagrangeCP<3>(1), true);
  internal::runSparsityTest("LagrangeCP-2", fe::FeSpaceLagrangeCP<3>(2), true);
  internal::runSparsityTest("LagrangeCP-3", fe::FeSpaceLagrangeCP<3>(3), true);
  internal::runSparsityTest("ModDQ-3", fe::FeSpaceModalLegendreDQ<3>(3), true);
}

TEST(Parmetis, MeshHex3D) {
  internal::runSparsityTest("LagrangeCQ-1", fe::FeSpaceLagrangeCQ<3>(1), false);
  internal::runSparsityTest("LagrangeCQ-2", fe::FeSpaceLagrangeCQ<3>(2), false);
  internal::runSparsityTest("LagrangeCQ-3", fe::FeSpaceLagrangeCQ<3>(3), false);
  internal::runSparsityTest("ModDQ-3", fe::FeSpaceModalLegendreDQ<3>(3), false);
}

}  // namespace vulpes
