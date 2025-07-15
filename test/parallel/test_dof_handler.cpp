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

namespace internal {

template <typename MeshType, typename DofHandlerType, typename FeSpaceType>
void sparsityTestSameSerial(
    const geometry::ParallelMesh<MeshType>& parallel_mesh,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space,
    const std::string& test_info) {
  const auto mpi_sp_pat = dof_handler.gatherSparsityPatternRank0();
  if (mpi::root()) {
    dofs::DofHandler<MeshType> serial_dof_handler(parallel_mesh.getRank0Mesh());
    serial_dof_handler.distributeDofs(fe_space);
    serial_dof_handler.finalize();

    EXPECT_EQ(mpi_sp_pat, serial_dof_handler.getSparsityPattern())
        << "Sparsity pattern mismatch in test: " << test_info;
  }
}

template <typename IndexType, typename InverseMapType>
void inversionTest(
    const std::vector<IndexType>& fw_mapping,
    const InverseMapType& bk_mapping,
    const std::string& test_info) {
  for (std::size_t i = 0; i < fw_mapping.size(); ++i) {
    EXPECT_EQ(i, bk_mapping.at(fw_mapping[i]))
        << "Inversion mapping mismatch in test: " << test_info;
  }
}

template <typename Point, typename FeSpaceType, typename MeshType>
std::vector<Point> getPhysicalPoints(
    const MeshType& mesh,
    const std::vector<Point>& ref_nodes,
    const FeSpaceType& fe_space,
    Eigen::Index cell_id) {
  using real_t = Point::Scalar;
  using index_t = MeshType::index_t;
  constexpr auto dim = MeshType::self_dim;
  geometry::Cell<dim, real_t, index_t> cell(
      mesh, cell_id, geometry::CellInitAll);
  auto real_support = ref_nodes;

  if (fe_space.elemType() == fe::FeType::Simplex) {
    Eigen::Matrix<real_t, dim, dim + 1> vtxs;
    Eigen::Index cnt = 0;
    for (const auto id : mesh.getCellToVtxMap()[cell_id]) {
      vtxs.col(cnt++) = mesh.getVertexes()[id];
    }
    const auto mapping = geometry::SimplexMapping<real_t, dim>(vtxs);
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
  } else if ((fe_space.elemType() == fe::FeType::Tensor)) {
    const auto& vtxs = mesh.getVertexes();
    const auto& cell_to_vtxs = mesh.getCellToVtxMap();
    assert((dim == 2) || (dim == 3));
    const auto oppose_vtx_id = (dim == 2) ? 2 : 6;
    const auto tr = vtxs[cell_to_vtxs[cell_id][0]];
    const auto st = vtxs[cell_to_vtxs[cell_id][oppose_vtx_id]] - tr;
    const auto mapping = geometry::CartesianMapping<real_t, dim>(st, tr);
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
  } else {
    const auto mapping = geometry::CartesianMapping<real_t, dim>(cell.bbox());
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
  }

  return real_support;
}

template <typename MeshType, typename DofHandlerType, typename FeSpaceType>
void supportTest(
    const geometry::ParallelMesh<MeshType>& mesh,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space,
    const std::string& test_info) {
  using Point = MeshType::SelfPoint;
  using index_t = MeshType::index_t;

  std::vector<Point> ref_nodes;
  for (const auto& pt : fe_space.getNodes()) {
    ref_nodes.push_back(pt.unaryExpr([](const auto& x) { return x.get_d(); }));
  }

  std::vector<uint8_t> visited_dof(dof_handler.ndofsGlobal(), 0);
  std::vector<Point> glob_dof_to_pt(dof_handler.ndofsGlobal());
  for (index_t cell_id = 0; cell_id < mesh.nOwnedCells(); ++cell_id) {
    const auto physical_pts =
        getPhysicalPoints(mesh, ref_nodes, fe_space, cell_id);

    // the local cell dof must be the range 0..n
    const auto loc_cdofs = dof_handler.getCellToCellDof()[cell_id];
    const std::set<index_t> sorted_loc_cdof{loc_cdofs.begin(), loc_cdofs.end()};
    for (auto it = sorted_loc_cdof.begin(); it != sorted_loc_cdof.end(); ++it) {
      EXPECT_EQ(*it, std::distance(sorted_loc_cdof.begin(), it))
          << "Range mismatch in test: " << test_info;
    }

    const auto glob_cell_dofs = dof_handler.getCellToDof()[cell_id];
    EXPECT_EQ(loc_cdofs.size(), glob_cell_dofs.size())
        << "Global local size mismatch in test: " << test_info;

    // for each dof of the cell, check the physical point match what we have
    // encountered
    for (index_t i = 0; i < loc_cdofs.size(); ++i) {
      const index_t glob_cell_dof = glob_cell_dofs[i];
      const auto pt = physical_pts[i];
      if (visited_dof[glob_cell_dof]) {
        EXPECT_NEAR((pt - glob_dof_to_pt[glob_cell_dof]).norm(), 0.0, 1e-12)
            << "Physical point mismatch in test: " << test_info;
      } else {
        glob_dof_to_pt[glob_cell_dof] = pt;
        visited_dof[glob_cell_dof] = 1;
      }
    }
  }

  // gather data in root
  std::vector<std::vector<uint8_t>> all_visited_dof(mpi::size());
  std::vector<std::vector<Point>> all_glob_dof_to_pt(mpi::size());
  if (mpi::root()) {
    all_visited_dof[0] = visited_dof;
    all_glob_dof_to_pt[0] = glob_dof_to_pt;
    for (int p = 1; p < mpi::size(); ++p) {
      mpi::recv(all_visited_dof[p], p);
      mpi::recv(all_glob_dof_to_pt[p], p);
    }
  } else {
    mpi::send(visited_dof, 0);
    mpi::send(glob_dof_to_pt, 0);
  }
  // for each dof, check that shared dofs have same support
  if (mpi::root()) {
    std::size_t first_pt_id;
    for (std::size_t dof_id = 0; dof_id < dof_handler.ndofs(); ++dof_id) {
      for (int p = 0; p < mpi::size(); ++p) {
        if (all_visited_dof[p][dof_id]) {
          first_pt_id = p;
          break;
        }
      }
      for (int p = first_pt_id + 1; p < mpi::size(); ++p) {
        if (all_visited_dof[p][dof_id]) {
          const auto pt_first_proc = all_glob_dof_to_pt[first_pt_id][dof_id];
          const auto pt_curr_proc = all_glob_dof_to_pt[p][dof_id];
          EXPECT_NEAR((pt_first_proc - pt_curr_proc).norm(), 0.0, 1e-12)
              << "Physical point mismatch in gathered test: " << test_info;
        }
      }
    }
  }
}

template <typename FeSpaceType>
void runTest(
    const std::string& test_info,
    const FeSpaceType& fe_space,
    bool simplex,
    bool renumbering = false) {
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
  if (renumbering) {
    dof_handler.renumberMpiSubdomainWise();
  }
  dof_handler.finalize();

  inversionTest(
      dof_handler.getLocToGlobNumbering(), dof_handler.getGlobToLocNumbering(),
      test_info);
  if (dof_handler.hasRenumbering()) {
    inversionTest(
        dof_handler.getRefToCurrNumbering(),
        dof_handler.getCurrToRefNumbering(), test_info);
  }

  // if the fe space is physical, check the support
  if constexpr (requires(FeSpaceType fe) { fe.getNodes(); }) {
    supportTest(parallel_mesh, dof_handler, fe_space, test_info);
  }

  if (!dof_handler.hasRenumbering()) {
    sparsityTestSameSerial(parallel_mesh, dof_handler, fe_space, test_info);
  }
}
}  // namespace internal

TEST(MpiDofHandler, MeshTria2D) {
  const bool simplx_msh = true;
  internal::runTest("LagrangeCP-1", fe::FeSpaceLagrangeCP<2>(1), simplx_msh);
  internal::runTest("LagrangeCP-2", fe::FeSpaceLagrangeCP<2>(2), simplx_msh);
  internal::runTest("LagrangeCP-3", fe::FeSpaceLagrangeCP<2>(3), simplx_msh);
  internal::runTest("ModalDQ-3", fe::FeSpaceModalLegendreDQ<2>(3), simplx_msh);
}

TEST(MpiDofHandler, MeshQuad2D) {
  const bool simplx_msh = false;
  internal::runTest("LagrangeCQ-1", fe::FeSpaceLagrangeCQ<2>(1), simplx_msh);
  internal::runTest("LagrangeCQ-2", fe::FeSpaceLagrangeCQ<2>(2), simplx_msh);
  internal::runTest("LagrangeCQ-3", fe::FeSpaceLagrangeCQ<2>(3), simplx_msh);
  internal::runTest("ModalDQ-3", fe::FeSpaceModalLegendreDQ<2>(3), simplx_msh);
}

TEST(MpiDofHandler, MeshTet3D) {
  const bool simplx_msh = true;
  internal::runTest("LagrangeCP-1", fe::FeSpaceLagrangeCP<3>(1), simplx_msh);
  internal::runTest("LagrangeCP-2", fe::FeSpaceLagrangeCP<3>(2), simplx_msh);
  internal::runTest("LagrangeCP-3", fe::FeSpaceLagrangeCP<3>(3), simplx_msh);
  internal::runTest("ModalDQ-3", fe::FeSpaceModalLegendreDQ<3>(3), simplx_msh);
}

TEST(MpiDofHandler, MeshHex3D) {
  const bool simplx_msh = false;
  internal::runTest("LagrangeCQ-1", fe::FeSpaceLagrangeCQ<3>(1), simplx_msh);
  internal::runTest("LagrangeCQ-2", fe::FeSpaceLagrangeCQ<3>(2), simplx_msh);
  internal::runTest("LagrangeCQ-3", fe::FeSpaceLagrangeCQ<3>(3), simplx_msh);
  internal::runTest("ModalDQ-3", fe::FeSpaceModalLegendreDQ<3>(3), simplx_msh);
}

TEST(MpiDofHandler_Renumber, MeshTria2D) {
  const bool simplx_msh = true;
  const bool renumber = true;
  internal::runTest(
      "LagrangeCP-1", fe::FeSpaceLagrangeCP<2>(1), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCP-2", fe::FeSpaceLagrangeCP<2>(2), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCP-3", fe::FeSpaceLagrangeCP<2>(3), simplx_msh, renumber);
  internal::runTest(
      "ModalDQ-3", fe::FeSpaceModalLegendreDQ<2>(3), simplx_msh, renumber);
}

TEST(MpiDofHandler_Renumber, MeshQuad2D) {
  const bool simplx_msh = false;
  const bool renumber = true;
  internal::runTest(
      "LagrangeCQ-1", fe::FeSpaceLagrangeCQ<2>(1), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCQ-2", fe::FeSpaceLagrangeCQ<2>(2), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCQ-3", fe::FeSpaceLagrangeCQ<2>(3), simplx_msh, renumber);
  internal::runTest(
      "ModalDQ-3", fe::FeSpaceModalLegendreDQ<2>(3), simplx_msh, renumber);
}

TEST(MpiDofHandler_Renumber, MeshTet3D) {
  const bool simplx_msh = true;
  const bool renumber = true;
  internal::runTest(
      "LagrangeCP-1", fe::FeSpaceLagrangeCP<3>(1), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCP-2", fe::FeSpaceLagrangeCP<3>(2), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCP-3", fe::FeSpaceLagrangeCP<3>(3), simplx_msh, renumber);
  internal::runTest(
      "ModalDQ-3", fe::FeSpaceModalLegendreDQ<3>(3), simplx_msh, renumber);
}

TEST(MpiDofHandler_Renumber, MeshHex3D) {
  const bool simplx_msh = false;
  const bool renumber = true;
  internal::runTest(
      "LagrangeCQ-1", fe::FeSpaceLagrangeCQ<3>(1), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCQ-2", fe::FeSpaceLagrangeCQ<3>(2), simplx_msh, renumber);
  internal::runTest(
      "LagrangeCQ-3", fe::FeSpaceLagrangeCQ<3>(3), simplx_msh, renumber);
  internal::runTest(
      "ModalDQ-3", fe::FeSpaceModalLegendreDQ<3>(3), simplx_msh, renumber);
}

}  // namespace vulpes
