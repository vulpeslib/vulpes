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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <vector>

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/dofs/numbering.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_tensor.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/fe/fe_spaces/fe_vem.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace dofs {

TEST(DofsTest, DofHandlerBasic2D) {
  fe::FeSpaceLagrangeCP<2> fe_space(3);
  const auto mesh = geometry::mesh2d::rectangle<double, int64_t>(
      {0., 0}, {1., 1.}, {2, 2}, true);
  DofHandler<geometry::Mesh2D<double, int64_t>> dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
}

template <typename T>
class DofHandler3DTypedTest : public testing::Test {
 public:
  using DofHandler3DType = T;
};

using DofHandler3DTypes = ::testing::Types<
    fe::FeSpaceLagrangeCP<3>,
    // fe::FeSpaceLagrangeCQ<3>,
    fe::FeSpaceModalLegendreDQ<3>,
    fe::FeSpaceVEM<3>>;

TYPED_TEST_SUITE(DofHandler3DTypedTest, DofHandler3DTypes);

TYPED_TEST(DofHandler3DTypedTest, BasicBenchmarkTest) {
  using FeSpaceType = typename TestFixture::DofHandler3DType;
  for (std::size_t order = 1; order <= 3; order += 1) {
    for (int64_t n_el = 4; n_el <= 8; n_el *= 2) {
      for (bool use_tetra_elems : {true, false}) {
        if (FeSpaceType::elemType() == fe::FeType::Simplex &&
            !use_tetra_elems) {
          continue;
        }
        if (FeSpaceType::elemType() == fe::FeType::Tensor && use_tetra_elems) {
          continue;
        }
        // Start timing
        auto start = std::chrono::high_resolution_clock::now();

        // Initialize finite element space with current order
        FeSpaceType fe_space(order);

        // Create mesh based on current n_el
        auto mesh = geometry::mesh3d::rect_cuboid<double, int64_t>(
            {0., 0., 0.}, {1., 1., 1.}, {n_el, n_el, n_el}, use_tetra_elems);

        // Initialize and distribute degrees of freedom
        DofHandler<geometry::Mesh3D<double, int64_t>> dof_handler(mesh);
        std::cout << "start distribuing" << std::endl;
        dof_handler.distributeDofs(fe_space);

        // Stop timing
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;

        // Output elapsed time
        std::cout << "Order: " << order << ", n_el: " << n_el
                  << ", use_tetra: " << use_tetra_elems
                  << ", Time elapsed: " << elapsed.count() << " seconds\n";
        std::cout << "#Cell " << mesh.numCells() << std::endl;
        std::cout << "#Vtxs " << mesh.getVertexes().size() << std::endl;
        std::cout << "DoFs  " << dof_handler.ndofs() << std::endl;

        // if (dof_handler.ndofs() < 5000) {
        //   std::cout << dof_handler.getSparsityPattern() << std::endl;
        //   for (auto f : {
        //            computeReverseCuthillMckeeOrdering<int64_t>,
        //            computeBoostCuthillMckeeOrdering<int64_t>,
        //            computeBoostKingOrdering<int64_t>,
        //        }) {
        //     for (bool r : {false}) {
        //       auto tmp = dof_handler;
        //       tmp.applyRenumbering(f, r);
        //       std::cout << tmp.getSparsityPattern() << std::endl;
        //     }
        //   }
        // }

        Profiler::print();
        Profiler::clear();
        std::cout << "================================" << std::endl;
      }
    }
  }
}

template <typename T>
class DofHandler2DCPTypesTest : public testing::Test {
 public:
  using DofHandler2DCPType = T;
};

using DofHandler2DCPTypes =
    ::testing::Types<fe::FeSpaceLagrangeCP<2>, fe::FeSpaceSpectralCP<2>>;

TYPED_TEST_SUITE(DofHandler2DCPTypesTest, DofHandler2DCPTypes);

TYPED_TEST(DofHandler2DCPTypesTest, DofSupportCheck) {
  constexpr std::size_t dim = 2;
  using FeSpaceType = typename TestFixture::DofHandler2DCPType;
  using index_t = int64_t;
  using real_t = double;

  const index_t n_el = 5;
  const std::size_t order = 4;
  const bool use_tetra_elems = true;

  FeSpaceType fe_space(order);
  std::vector<geometry::Point<real_t, dim>> ref_nodes;
  for (const auto& pt : fe_space.getNodes()) {
    ref_nodes.push_back(pt.unaryExpr([](const auto& x) { return x.get_d(); }));
  }
  auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0., 0.}, {1., 1.}, {n_el, n_el}, use_tetra_elems);

  DofHandler<geometry::Mesh2D<real_t, index_t>> dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::map<index_t, geometry::Point<real_t, dim>> glob_dof_to_pt;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // transform reference triangle to physical triangle
    Eigen::Matrix<real_t, dim, dim + 1> vtxs;
    index_t cnt = 0;
    for (const auto id : mesh.getCellToVtxMap()[cell_id]) {
      vtxs.col(cnt++) = mesh.getVertexes()[id];
    }
    const auto mapping = geometry::SimplexMapping<real_t, dim>(vtxs);
    // apply mapping to reference nodes
    auto real_support = ref_nodes;
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
    // for each dof in the cell check that the node is the same
    // calculated in another cell (if exists, otherwise is added)
    const auto glob_cell_dofs = dof_handler.getCellToDof()[cell_id];
    const auto loc_cell_dofs = dof_handler.getCellToCellDof()[cell_id];
    EXPECT_EQ(loc_cell_dofs.size(), glob_cell_dofs.size());
    std::set<index_t> sorted_lcdofs(loc_cell_dofs.begin(), loc_cell_dofs.end());
    for (auto it = sorted_lcdofs.begin(); it != sorted_lcdofs.end(); ++it) {
      EXPECT_EQ(*it, std::distance(sorted_lcdofs.begin(), it));
    }

    for (index_t i = 0; i < loc_cell_dofs.size(); ++i) {
      const index_t loc_cell_dof = loc_cell_dofs[i];
      const index_t glob_cell_dof = glob_cell_dofs[i];
      const auto pt = real_support[loc_cell_dof];
      if (glob_dof_to_pt.contains(glob_cell_dof)) {
        EXPECT_NEAR((pt - glob_dof_to_pt[glob_cell_dof]).norm(), 0.0, 1e-12);
      } else {
        glob_dof_to_pt[glob_cell_dof] = pt;
      }
    }
  }
}

template <typename T>
class DofHandler3DCPTypesTest : public testing::Test {
 public:
  using DofHandler3DCPType = T;
};

using DofHandler3DCPTypes =
    ::testing::Types<fe::FeSpaceLagrangeCP<3>, fe::FeSpaceSpectralCP<3>>;

TYPED_TEST_SUITE(DofHandler3DCPTypesTest, DofHandler3DCPTypes);

TYPED_TEST(DofHandler3DCPTypesTest, DofSupportCheck) {
  constexpr std::size_t dim = 3;
  using FeSpaceType = typename TestFixture::DofHandler3DCPType;
  using index_t = int64_t;
  using real_t = double;

  const index_t n_el = 3;
  const std::size_t order = 4;
  const bool use_tetra_elems = true;

  FeSpaceType fe_space(order);
  std::vector<geometry::Point<real_t, dim>> ref_nodes;
  for (const auto& pt : fe_space.getNodes()) {
    ref_nodes.push_back(pt.unaryExpr([](const auto& x) { return x.get_d(); }));
  }
  auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0., 0., 0.}, {1., 1., 1.}, {n_el, n_el, n_el}, use_tetra_elems);

  DofHandler<geometry::Mesh3D<real_t, index_t>> dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::map<index_t, geometry::Point<real_t, dim>> glob_dof_to_pt;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    Eigen::Matrix<real_t, dim, dim + 1> vtxs;
    index_t cnt = 0;
    for (const auto id : mesh.getCellToVtxMap()[cell_id]) {
      vtxs.col(cnt++) = mesh.getVertexes()[id];
    }
    const auto mapping = geometry::SimplexMapping<real_t, dim>(vtxs);
    auto real_support = ref_nodes;
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
    const auto glob_cell_dofs = dof_handler.getCellToDof()[cell_id];
    const auto loc_cell_dofs = dof_handler.getCellToCellDof()[cell_id];
    EXPECT_EQ(loc_cell_dofs.size(), glob_cell_dofs.size());
    std::set<index_t> sorted_lcdofs(loc_cell_dofs.begin(), loc_cell_dofs.end());
    for (auto it = sorted_lcdofs.begin(); it != sorted_lcdofs.end(); ++it) {
      EXPECT_EQ(*it, std::distance(sorted_lcdofs.begin(), it));
    }

    for (index_t i = 0; i < loc_cell_dofs.size(); ++i) {
      const index_t loc_cell_dof = loc_cell_dofs[i];
      const index_t glob_cell_dof = glob_cell_dofs[i];
      const auto pt = real_support[loc_cell_dof];
      if (glob_dof_to_pt.contains(glob_cell_dof)) {
        EXPECT_NEAR((pt - glob_dof_to_pt[glob_cell_dof]).norm(), 0.0, 1e-12);
      } else {
        glob_dof_to_pt[glob_cell_dof] = pt;
      }
    }
  }
}

TEST(DofHandler2DCQTest, DofSupportCheck) {
  constexpr std::size_t dim = 2;
  using FeSpaceType = fe::FeSpaceLagrangeCQ<dim>;
  using index_t = int32_t;
  using real_t = double;

  const index_t n_el = 3;
  const std::size_t order = 5;
  const bool use_tetra_elems = false;

  FeSpaceType fe_space(order);
  std::vector<geometry::Point<real_t, dim>> ref_nodes;
  for (const auto& pt : fe_space.getNodes()) {
    ref_nodes.push_back(pt.unaryExpr([](const auto& x) { return x.get_d(); }));
  }
  auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0., 0.}, {1., 1.}, {n_el, n_el}, use_tetra_elems);

  DofHandler<geometry::Mesh2D<real_t, index_t>> dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::map<index_t, geometry::Point<real_t, dim>> glob_dof_to_pt;
  const auto& vtxs = mesh.getVertexes();
  const auto& cell_to_vtxs = mesh.getCellToVtxMap();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const auto tr = vtxs[cell_to_vtxs[cell_id][0]];
    const auto st = vtxs[cell_to_vtxs[cell_id][2]] - tr;
    const auto mapping = geometry::CartesianMapping<real_t, dim>(st, tr);
    auto real_support = ref_nodes;
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
    const auto glob_cell_dofs = dof_handler.getCellToDof()[cell_id];
    const auto loc_cell_dofs = dof_handler.getCellToCellDof()[cell_id];
    EXPECT_EQ(loc_cell_dofs.size(), glob_cell_dofs.size());
    std::set<index_t> sorted_lcdofs(loc_cell_dofs.begin(), loc_cell_dofs.end());
    for (auto it = sorted_lcdofs.begin(); it != sorted_lcdofs.end(); ++it) {
      EXPECT_EQ(*it, std::distance(sorted_lcdofs.begin(), it));
    }

    for (index_t i = 0; i < loc_cell_dofs.size(); ++i) {
      const index_t loc_cell_dof = loc_cell_dofs[i];
      const index_t glob_cell_dof = glob_cell_dofs[i];
      const auto pt = real_support[loc_cell_dof];
      if (glob_dof_to_pt.contains(glob_cell_dof)) {
        EXPECT_NEAR((pt - glob_dof_to_pt[glob_cell_dof]).norm(), 0.0, 1e-12);
      } else {
        glob_dof_to_pt[glob_cell_dof] = pt;
      }
    }
  }
}

TEST(DofHandler3DCQTest, DofSupportCheck) {
  constexpr std::size_t dim = 3;
  using FeSpaceType = fe::FeSpaceLagrangeCQ<dim>;
  using index_t = int32_t;
  using real_t = double;

  const index_t n_el = 3;
  const std::size_t order = 5;
  const bool use_tetra_elems = false;

  FeSpaceType fe_space(order);
  std::vector<geometry::Point<real_t, dim>> ref_nodes;
  for (const auto& pt : fe_space.getNodes()) {
    ref_nodes.push_back(pt.unaryExpr([](const auto& x) { return x.get_d(); }));
  }
  auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0., 0., 0.}, {3., 3., 3.}, {n_el, n_el, n_el}, use_tetra_elems);

  DofHandler<geometry::Mesh3D<real_t, index_t>> dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::map<index_t, geometry::Point<real_t, dim>> glob_dof_to_pt;
  const auto& vtxs = mesh.getVertexes();
  const auto& cell_to_vtxs = mesh.getCellToVtxMap();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const auto tr = vtxs[cell_to_vtxs[cell_id][0]];
    const auto st = vtxs[cell_to_vtxs[cell_id][6]] - tr;
    const auto mapping = geometry::CartesianMapping<real_t, dim>(st, tr);
    auto real_support = ref_nodes;
    for (auto& pt : real_support) {
      pt = mapping.transform(pt);
    }
    const auto glob_cell_dofs = dof_handler.getCellToDof()[cell_id];
    const auto loc_cell_dofs = dof_handler.getCellToCellDof()[cell_id];
    EXPECT_EQ(loc_cell_dofs.size(), glob_cell_dofs.size());
    std::set<index_t> sorted_lcdofs(loc_cell_dofs.begin(), loc_cell_dofs.end());
    for (auto it = sorted_lcdofs.begin(); it != sorted_lcdofs.end(); ++it) {
      EXPECT_EQ(*it, std::distance(sorted_lcdofs.begin(), it));
    }

    for (index_t i = 0; i < loc_cell_dofs.size(); ++i) {
      const index_t loc_cell_dof = loc_cell_dofs[i];
      const index_t glob_cell_dof = glob_cell_dofs[i];
      const auto pt = real_support[loc_cell_dof];
      if (glob_dof_to_pt.contains(glob_cell_dof)) {
        const double dist = (pt - glob_dof_to_pt[glob_cell_dof]).norm();
        EXPECT_LT(dist, 1e-12);
      } else {
        glob_dof_to_pt[glob_cell_dof] = pt;
      }
    }
  }
}

TEST(DofsTest, CellToDofAfterRenumbering) {
  using index_t = int64_t;
  using MeshType = geometry::Mesh2D<double, index_t>;
  const auto mesh = geometry::mesh2d::rectangle<double, index_t>(
      {0., 0.}, {1., 1.}, {4, 4}, true);
  fe::FeSpaceLagrangeCP<2> fe_space(2);

  DofHandler<MeshType> plain(mesh);
  plain.distributeDofs(fe_space);
  plain.finalize();

  DofHandler<MeshType> renumbered(mesh);
  renumbered.distributeDofs(fe_space);
  renumbered.applyRenumbering(
      computeReverseCuthillMckeeOrdering<index_t>, false);
  renumbered.finalize();

  const auto& old_to_new = renumbered.getRefToCurrNumbering();
  ASSERT_EQ(old_to_new.size(), plain.ndofs());
  bool is_identity = true;
  for (std::size_t i = 0; i < old_to_new.size(); ++i) {
    if (old_to_new[i] != static_cast<index_t>(i)) {
      is_identity = false;
    }
  }
  EXPECT_FALSE(is_identity);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const auto plain_dofs = plain.getCellToDof()[cell_id];
    const auto new_dofs = renumbered.getCellToDof()[cell_id];
    ASSERT_EQ(plain_dofs.size(), new_dofs.size());
    for (index_t i = 0; i < new_dofs.size(); ++i) {
      EXPECT_EQ(new_dofs[i], old_to_new[plain_dofs[i]]);
    }
  }
}

TEST(DofsTest, ComposedRenumberingsStayInverse) {
  using index_t = int64_t;
  const auto mesh = geometry::mesh2d::rectangle<double, index_t>(
      {0., 0.}, {1., 1.}, {4, 4}, true);
  fe::FeSpaceLagrangeCP<2> fe_space(2);

  DofHandler<geometry::Mesh2D<double, index_t>> dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.applyRenumbering(
      computeReverseCuthillMckeeOrdering<index_t>, false);
  dof_handler.applyRenumbering(computeBoostKingOrdering<index_t>, false);

  const auto& old_to_new = dof_handler.getRefToCurrNumbering();
  const auto& new_to_old = dof_handler.getCurrToRefNumbering();
  ASSERT_EQ(old_to_new.size(), new_to_old.size());
  for (std::size_t i = 0; i < old_to_new.size(); ++i) {
    EXPECT_EQ(new_to_old[old_to_new[i]], static_cast<index_t>(i));
  }
}

}  // namespace dofs
}  // namespace vulpes
