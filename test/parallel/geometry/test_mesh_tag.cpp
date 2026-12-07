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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

using real_t = double;
using index_t = int32_t;

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}

template <int Dim>
void testMeshTags() {
  using MeshType = std::conditional_t<
      Dim == 3, vulpes::geometry::Mesh3D<real_t, index_t>,
      vulpes::geometry::Mesh2D<real_t, index_t>>;
  using PMesh = vulpes::geometry::ParallelMesh<MeshType>;

  std::unique_ptr<MeshType> serial_mesh;
  std::vector<index_t> reference_vertex_tag;
  std::vector<index_t> reference_vertex_tag_2;
  std::vector<index_t> reference_cell_tag;
  std::vector<index_t> reference_cell_tag_2;
  const std::string vtx_tag_name{"vertex_tag"};
  const std::string vtx_tag_name_2{"vertex_tag_2"};
  const std::string cell_tag_name{"cell_tag"};
  const std::string cell_tag_name_2{"cell_tag_2"};
  int reference_vertex_ok = 0;
  int reference_vertex_2_ok = 0;
  int reference_cell_ok = 0;
  int reference_cell_2_ok = 0;

  const std::string mesh_path =
      std::string(VULPES_SOURCE_DIR) +
      (Dim == 2 ? "/test/data/mesh/mesh-tag-test/tagged_2d.vtu"
                : "/test/data/mesh/mesh-tag-test/tagged_3d.vtu");
  if (vulpes::mpi::root()) {
    std::cout << "Reading serial reference on rank 0: " << mesh_path << '\n';
    std::cout << "MPI ranks: " << vulpes::mpi::size() << '\n';
  }

  if (vulpes::mpi::root()) {
    if constexpr (Dim == 2) {
      serial_mesh = std::make_unique<MeshType>(
          vulpes::geometry::mesh2d::read<real_t, index_t>(
              mesh_path, false, true));
    } else if constexpr (Dim == 3) {
      serial_mesh = std::make_unique<MeshType>(
          vulpes::geometry::mesh3d::readVTU<real_t, index_t>(
              mesh_path, false, true));
    }
  }

  auto get_tags = [&](int& reference_ok, int entity_type,
                      std::vector<index_t>& reference_tag,
                      const std::string& tag_name) {
    if (vulpes::mpi::root()) {
      const auto& tags = serial_mesh->getMeshTags();
      const auto& current_tag = tags.tags[entity_type];
      if (current_tag.contains(tag_name)) {
        reference_tag = current_tag.at(tag_name);
        reference_ok = 1;
      }
    }
    vulpes::mpi::bcast(reference_ok, 0);
    vulpes::mpi::bcast(reference_tag, 0);
  };

  get_tags(
      reference_vertex_ok, MeshType::VtxEnty, reference_vertex_tag,
      vtx_tag_name);
  get_tags(
      reference_vertex_2_ok, MeshType::VtxEnty, reference_vertex_tag_2,
      vtx_tag_name_2);
  get_tags(
      reference_cell_ok, MeshType::CellEnty, reference_cell_tag, cell_tag_name);
  get_tags(
      reference_cell_2_ok, MeshType::CellEnty, reference_cell_tag_2,
      cell_tag_name_2);

  // Parallel
  PMesh mesh;
  mesh.initFromRank0(std::move(serial_mesh));

  bool local_ok = true;
  std::ostringstream errors;
  const auto& mesh_tags = mesh.getMeshTags();

  auto check_tags = [&](int reference_ok, int entity_type,
                        const std::vector<index_t>& reference_tag,
                        const std::string& tag_name) {
    const auto& local_tags = mesh_tags.tags[entity_type];
    if (!reference_ok) {
      local_ok = false;
      errors << "  serial reference is missing " << tag_name << '\n';
      return;
    }
    if (!local_tags.contains(tag_name)) {
      local_ok = false;
      errors << "  parallel mesh is missing " << tag_name << '\n';
      return;
    }
    const auto& local_tag = local_tags.at(tag_name);
    const auto& l2g = mesh.localToGlobal(entity_type);
    if (local_tag.size() != l2g.size()) {
      local_ok = false;
      errors << "  " << tag_name << " size = " << local_tag.size()
             << ", expected owned+ghost = " << l2g.size() << '\n';
      return;
    }
    for (std::size_t local_id = 0; local_id < l2g.size(); ++local_id) {
      const auto global_id = static_cast<std::size_t>(l2g[local_id]);
      if (global_id >= reference_tag.size()) {
        local_ok = false;
        errors << "  invalid global_id " << global_id << '\n';
        break;
      }
      if (local_tag[local_id] != reference_tag[global_id]) {
        local_ok = false;
        errors << "  local_id=" << local_id << " global_id=" << global_id
               << " local_tag=" << local_tag[local_id]
               << " serial_tag=" << reference_tag[global_id] << '\n';
        break;
      }
    }
  };

  check_tags(
      reference_vertex_ok, MeshType::VtxEnty, reference_vertex_tag,
      vtx_tag_name);
  check_tags(
      reference_vertex_2_ok, MeshType::VtxEnty, reference_vertex_tag_2,
      vtx_tag_name_2);
  check_tags(
      reference_cell_ok, MeshType::CellEnty, reference_cell_tag, cell_tag_name);
  check_tags(
      reference_cell_2_ok, MeshType::CellEnty, reference_cell_tag_2,
      cell_tag_name_2);

  for (int r = 0; r < vulpes::mpi::size(); ++r) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (vulpes::mpi::rank() == r) {
      std::cout << "rank " << r << ": " << (local_ok ? "PASS" : "FAIL")
                << "  vertices=" << mesh.localToGlobal(MeshType::VtxEnty).size()
                << " (owned " << mesh.nLocEntity(MeshType::VtxEnty)
                << ", ghost " << mesh.nGhostEntity(MeshType::VtxEnty) << ")"
                << "  cells=" << mesh.localToGlobal(MeshType::CellEnty).size()
                << " (owned " << mesh.nLocEntity(MeshType::CellEnty)
                << ", ghost " << mesh.nGhostEntity(MeshType::CellEnty) << ")\n";
      if (!local_ok) {
        std::cout << errors.str();
      }
      std::cout << std::flush;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  const int global_ok = vulpes::mpi::reduce(local_ok ? 1 : 0, MPI_LAND, 0);

  if (vulpes::mpi::root()) {
    std::cout << (global_ok ? "PASS" : "FAIL") << ": " << Dim
              << "D MPI tags equal original serial mesh\n";
    EXPECT_TRUE(global_ok);
  }
}

TEST(MeshTagTest, Parallel2D) {
  testMeshTags<2>();
}

TEST(MeshTagTest, Parallel3D) {
  testMeshTags<3>();
}
