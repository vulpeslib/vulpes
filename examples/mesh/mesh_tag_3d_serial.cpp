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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/env.hpp"

int main(int argc, char* argv[]) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  using MeshType = geometry::Mesh3D<real_t, index_t>;

  constexpr std::array<index_t, 5> vertex_tag_values = {11, 23, 37, 41, 59};
  constexpr std::array<index_t, 5> cell_tag_values = {101, 203, 307, 409, 503};

  const std::string mesh_path =
      argc > 1
          ? argv[1]
          : getVulpesRoot() +
                "/test/data/mesh/mesh-tag-test/tagged_3d_mpi.vtu";

  std::cout << "Reading: " << mesh_path << '\n';

  const auto mesh =
      geometry::mesh3d::readVTU<real_t, index_t>(mesh_path, false, true);

  const auto& mesh_tags = mesh.getMeshTags();
  const auto& vertex_tags = mesh_tags.tags[MeshType::VtxEnty];
  const auto& cell_tags = mesh_tags.tags[MeshType::CellEnty];

  const auto slab_index = [](real_t x) {
    const auto idx = static_cast<int>(std::floor(5.0 * x + 1e-12));
    return std::clamp(idx, 0, 4);
  };

  // First verify the already-supported 3D CellData path.
  if (!cell_tags.contains("cell_tag")) {
    std::cerr << "FAIL: missing CellData tag 'cell_tag'\n";
    return 1;
  }

  const auto& cell_tag = cell_tags.at("cell_tag");

  if (cell_tag.size() != static_cast<std::size_t>(mesh.numCells())) {
    std::cerr << "FAIL: cell_tag size = " << cell_tag.size()
              << ", number of cells = " << mesh.numCells() << '\n';
    return 1;
  }

  for (index_t cid = 0; cid < mesh.numCells(); ++cid) {
    const auto cell_vertices = mesh.getCellToVtxMap()[cid];

    real_t center_x = 0.0;
    for (const auto vid : cell_vertices) {
      center_x += mesh.getVertexes()[vid][0];
    }
    center_x /= static_cast<real_t>(cell_vertices.size());

    const index_t expected = cell_tag_values[slab_index(center_x)];

    if (cell_tag[cid] != expected) {
      std::cerr << "FAIL: cell " << cid << ", center_x = " << center_x
                << ", cell_tag = " << cell_tag[cid]
                << ", expected = " << expected << '\n';
      return 1;
    }
  }

  std::cout << "PASS: cell_tag imported and correctly associated\n";

  // Now verify PointData. On the current main this is expected to fail,
  // because Mesh3D::readVTU() does not yet import PointData into MeshTag.
  if (!vertex_tags.contains("vertex_tag")) {
    std::cerr << "EXPECTED CURRENT FAILURE: missing PointData tag 'vertex_tag'\n";
    return 1;
  }

  const auto& vertex_tag = vertex_tags.at("vertex_tag");

  if (vertex_tag.size() != mesh.getVertexes().size()) {
    std::cerr << "FAIL: vertex_tag size = " << vertex_tag.size()
              << ", number of vertices = " << mesh.getVertexes().size()
              << '\n';
    return 1;
  }

  for (std::size_t vid = 0; vid < mesh.getVertexes().size(); ++vid) {
    const real_t x = mesh.getVertexes()[vid][0];
    const index_t expected = vertex_tag_values[slab_index(x)];

    if (vertex_tag[vid] != expected) {
      std::cerr << "FAIL: vertex " << vid << ", x = " << x
                << ", vertex_tag = " << vertex_tag[vid]
                << ", expected = " << expected << '\n';
      return 1;
    }
  }

  std::cout << "PASS\n"
            << "  vertices: " << mesh.getVertexes().size() << '\n'
            << "  cells:    " << mesh.numCells() << '\n'
            << "  vertex_tag: imported and correctly associated\n"
            << "  cell_tag:   imported and correctly associated\n";

  return 0;
}
