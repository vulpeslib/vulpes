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
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <filesystem>

#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes::geometry;
  const std::string output_dir = "output/generation/";
  std::filesystem::create_directories(output_dir);

  const auto distanceRectangle =
      dist2d::RectangleDistance<double>({-1., -1.}, {0, 1.});

  auto [mesh, centroid] = vulpoly::mesh(
      distanceRectangle, 250, {},
      vulpoly::VulPolyParams<double>{.max_iter = 1000});

  // clip to zero vertices on the axis we are reflecting
  // it is important that they are exactly zero
  for (auto& pt : mesh.getVertexes()) {
    if (std::abs(pt[0] - 0.0) < 1e-4) {
      pt[0] = 0.0;
    }
  }

  // reflect the mesh points
  auto mesh_reflected = mesh;
  for (auto& pt : mesh_reflected.getVertexes()) {
    pt[0] = -pt[0];
  }
  // the CCW ordering is lost, we reverse it
  // also the facet order is wrong but it will be fixed during the merge
  for (int32_t cid = 0; cid < mesh_reflected.getCellToVtxMap().size(); ++cid) {
    auto row = mesh_reflected.getCellToVtxMap()[cid];
    std::reverse(row.begin(), row.end());
  }

  const Mesh2D<double, int> final_mesh =
      mesh2d::mergeMeshes(mesh, mesh_reflected);
  exportMesh(final_mesh, output_dir + "square500.vtu");

  return 0;
}
