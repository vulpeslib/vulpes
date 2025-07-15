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

#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes::geometry;

  const auto distanceRectangle =
      dist2d::RectangleDistance<double>({-1., -1.}, {0, 1.});

  auto [mesh, centroid] = polymesher::mesh(
      distanceRectangle, 25000, {},
      polymesher::PolyMesherParams<double>{.max_iter = 1000});

  for (auto& pt : mesh.getVertexes()) {
    if (std::abs(pt[0] - 0.0) < 0.0001) {
      pt[0] = 0.0;
    }
  }

  using Point = decltype(mesh)::SelfPoint;
  std::vector<Point> vtxs;

  for (const auto& pt : mesh.getVertexes()) {
    vtxs.push_back(pt);
  }
  std::vector<int> old_to_new(mesh.getVertexes().size());
  for (std::size_t i = 0; i < mesh.getVertexes().size(); ++i) {
    auto& pt = mesh.getVertexes()[i];
    if (pt[0] != 0.0) {
      vtxs.push_back(Point{-pt[0], pt[1]});
      old_to_new[i] = vtxs.size() - 1;
    } else {
      old_to_new[i] = i;
    }
  }

  auto cell_to_vtx = mesh.getCellToVtxMap();
  for (int cid = 0; cid < mesh.getCellToVtxMap().size(); ++cid) {
    for (auto vtx : mesh.getCellToVtxMap()[cid]) {
      cell_to_vtx.data().push_back(old_to_new[vtx]);
    }
    cell_to_vtx.indices().push_back(cell_to_vtx.data().size());
  }

  Mesh2D<double, int> mesh50000(vtxs, cell_to_vtx);

  {
    MeshExporter exporter(mesh50000);
    std::vector<double> cell_mat(mesh50000.numCells(), 0);
    for (int i = 0; i < mesh50000.numCells() / 2; ++i) {
      cell_mat[i] = 1;
    }
    exporter.attachCellData("cell_mat", cell_mat);
    exporter.save("square50000.vtu");
  }

  return 0;
}
