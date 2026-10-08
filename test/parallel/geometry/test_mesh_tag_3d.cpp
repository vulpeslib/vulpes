// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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
#include <utility>
#include <vector>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}

TEST(MeshTagTest, Parallel3D) {
  using real_t = double;
  using index_t = int32_t;
  using MeshType = vulpes::geometry::Mesh3D<real_t, index_t>;
  using PMesh = vulpes::geometry::ParallelMesh<MeshType>;

  const std::string mesh_path = std::string(VULPES_SOURCE_DIR) +
                                "/test/data/mesh/mesh-tag-test/tagged_3d.vtu";

  if (vulpes::mpi::root()) {
    std::cout << "Reading serial reference on rank 0: " << mesh_path << '\n';
    std::cout << "MPI ranks: " << vulpes::mpi::size() << '\n';
  }

  std::unique_ptr<MeshType> serial_mesh;
  std::vector<index_t> reference_vertex_tag;
  std::vector<index_t> reference_vertex_tag_2;
  std::vector<index_t> reference_cell_tag;
  std::vector<index_t> reference_cell_tag_2;
  int reference_vertex_ok = 0;
  int reference_vertex_2_ok = 0;
  int reference_cell_ok = 0;
  int reference_cell_2_ok = 0;

  if (vulpes::mpi::root()) {
    serial_mesh = std::make_unique<MeshType>(
        vulpes::geometry::mesh3d::readVTU<real_t, index_t>(mesh_path, false,
                                                          true));

    const auto& tags = serial_mesh->getMeshTags();

    const auto& vertex_tags = tags.tags[MeshType::VtxEnty];
    if (vertex_tags.contains("vertex_tag")) {
      reference_vertex_tag = vertex_tags.at("vertex_tag");
      reference_vertex_ok = 1;
    }
    if (vertex_tags.contains("vertex_tag_2")) {
      reference_vertex_tag_2 = vertex_tags.at("vertex_tag_2");
      reference_vertex_2_ok = 1;
    }

    const auto& cell_tags = tags.tags[MeshType::CellEnty];
    if (cell_tags.contains("cell_tag")) {
      reference_cell_tag = cell_tags.at("cell_tag");
      reference_cell_ok = 1;
    }
    if (cell_tags.contains("cell_tag_2")) {
      reference_cell_tag_2 = cell_tags.at("cell_tag_2");
      reference_cell_2_ok = 1;
    }
  }

  // Broadcast reference arrays
  vulpes::mpi::bcast(reference_vertex_ok, 0);
  vulpes::mpi::bcast(reference_vertex_2_ok, 0);
  vulpes::mpi::bcast(reference_cell_ok, 0);
  vulpes::mpi::bcast(reference_cell_2_ok, 0);
  vulpes::mpi::bcast(reference_vertex_tag, 0);
  vulpes::mpi::bcast(reference_vertex_tag_2, 0);
  vulpes::mpi::bcast(reference_cell_tag, 0);
  vulpes::mpi::bcast(reference_cell_tag_2, 0);

  // Parallelize the mesh.
  PMesh mesh;
  mesh.initFromRank0(std::move(serial_mesh));

  bool local_ok = true;
  std::ostringstream errors;

  if (!reference_vertex_ok) {
    local_ok = false;
    errors << "  serial reference is missing 'vertex_tag'\n";
  }
  if (!reference_vertex_2_ok) {
    local_ok = false;
    errors << "  serial reference is missing 'vertex_tag_2'\n";
  }
  if (!reference_cell_ok) {
    local_ok = false;
    errors << "  serial reference is missing 'cell_tag'\n";
  }
  if (!reference_cell_2_ok) {
    local_ok = false;
    errors << "  serial reference is missing 'cell_tag_2'\n";
  }

  const auto& mesh_tags = mesh.getMeshTags();
  const auto& local_vertex_tags = mesh_tags.tags[MeshType::VtxEnty];
  const auto& local_cell_tags = mesh_tags.tags[MeshType::CellEnty];

  if (reference_vertex_ok) {
    if (!local_vertex_tags.contains("vertex_tag")) {
      local_ok = false;
      errors << "  parallel mesh is missing 'vertex_tag'\n";
    } else {
      const auto& local_tag = local_vertex_tags.at("vertex_tag");
      const auto& l2g = mesh.localToGlobal(MeshType::VtxEnty);

      if (local_tag.size() != l2g.size()) {
        local_ok = false;
        errors << "  vertex_tag size = " << local_tag.size()
               << ", expected owned+ghost vertices = " << l2g.size() << '\n';
      } else {
        for (std::size_t local_id = 0; local_id < l2g.size(); ++local_id) {
          const auto global_id = static_cast<std::size_t>(l2g[local_id]);

          if (global_id >= reference_vertex_tag.size()) {
            local_ok = false;
            errors << "  invalid global vertex id " << global_id << '\n';
            break;
          }

          if (local_tag[local_id] != reference_vertex_tag[global_id]) {
            local_ok = false;
            errors << "  vertex local=" << local_id << " global=" << global_id
                   << " local_tag=" << local_tag[local_id]
                   << " serial_tag=" << reference_vertex_tag[global_id] << '\n';
            break;
          }
        }
      }
    }
  }

  if (reference_vertex_2_ok) {
    if (!local_vertex_tags.contains("vertex_tag_2")) {
      local_ok = false;
      errors << "  parallel mesh is missing 'vertex_tag_2'\n";
    } else {
      const auto& local_tag = local_vertex_tags.at("vertex_tag_2");
      const auto& l2g = mesh.localToGlobal(MeshType::VtxEnty);

      if (local_tag.size() != l2g.size()) {
        local_ok = false;
        errors << "  vertex_tag_2 size = " << local_tag.size()
               << ", expected owned+ghost vertices = " << l2g.size() << '\n';
      } else {
        for (std::size_t local_id = 0; local_id < l2g.size(); ++local_id) {
          const auto global_id = static_cast<std::size_t>(l2g[local_id]);

          if (global_id >= reference_vertex_tag_2.size()) {
            local_ok = false;
            errors << "  invalid global vertex id " << global_id
                   << " for vertex_tag_2\n";
            break;
          }

          if (local_tag[local_id] != reference_vertex_tag_2[global_id]) {
            local_ok = false;
            errors << "  vertex_tag_2 vertex local=" << local_id
                   << " global=" << global_id
                   << " local_tag=" << local_tag[local_id]
                   << " serial_tag=" << reference_vertex_tag_2[global_id]
                   << '\n';
            break;
          }
        }
      }
    }
  }

  if (reference_cell_ok) {
    if (!local_cell_tags.contains("cell_tag")) {
      local_ok = false;
      errors << "  parallel mesh is missing 'cell_tag'\n";
    } else {
      const auto& local_tag = local_cell_tags.at("cell_tag");
      const auto& l2g = mesh.localToGlobal(MeshType::CellEnty);

      if (local_tag.size() != l2g.size()) {
        local_ok = false;
        errors << "  cell_tag size = " << local_tag.size()
               << ", expected owned+ghost cells = " << l2g.size() << '\n';
      } else {
        for (std::size_t local_id = 0; local_id < l2g.size(); ++local_id) {
          const auto global_id = static_cast<std::size_t>(l2g[local_id]);

          if (global_id >= reference_cell_tag.size()) {
            local_ok = false;
            errors << "  invalid global cell id " << global_id << '\n';
            break;
          }

          if (local_tag[local_id] != reference_cell_tag[global_id]) {
            local_ok = false;
            errors << "  cell local=" << local_id << " global=" << global_id
                   << " local_tag=" << local_tag[local_id]
                   << " serial_tag=" << reference_cell_tag[global_id] << '\n';
            break;
          }
        }
      }
    }
  }

  if (reference_cell_2_ok) {
    if (!local_cell_tags.contains("cell_tag_2")) {
      local_ok = false;
      errors << "  parallel mesh is missing 'cell_tag_2'\n";
    } else {
      const auto& local_tag = local_cell_tags.at("cell_tag_2");
      const auto& l2g = mesh.localToGlobal(MeshType::CellEnty);

      if (local_tag.size() != l2g.size()) {
        local_ok = false;
        errors << "  cell_tag_2 size = " << local_tag.size()
               << ", expected owned+ghost cells = " << l2g.size() << '\n';
      } else {
        for (std::size_t local_id = 0; local_id < l2g.size(); ++local_id) {
          const auto global_id = static_cast<std::size_t>(l2g[local_id]);

          if (global_id >= reference_cell_tag_2.size()) {
            local_ok = false;
            errors << "  invalid global cell id " << global_id
                   << " for cell_tag_2\n";
            break;
          }

          if (local_tag[local_id] != reference_cell_tag_2[global_id]) {
            local_ok = false;
            errors << "  cell_tag_2 cell local=" << local_id
                   << " global=" << global_id
                   << " local_tag=" << local_tag[local_id]
                   << " serial_tag=" << reference_cell_tag_2[global_id] << '\n';
            break;
          }
        }
      }
    }
  }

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

  const int global_ok =
      vulpes::mpi::reduce(local_ok ? 1 : 0, MPI_LAND, 0);

  if (vulpes::mpi::root()) {
    std::cout << (global_ok ? "PASS" : "FAIL")
              << ": 3D MPI tags equal original serial mesh\n";
  }

  if (vulpes::mpi::root()) {
    EXPECT_TRUE(global_ok);
  }
}
