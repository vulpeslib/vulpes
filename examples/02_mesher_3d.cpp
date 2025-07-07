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
  // example of CVT on a cube
  {
    const auto distanceR =
        dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});

    const std::vector<Point<double, 3>> fixed_pts = {};
    const Mesh3D<double, int32_t> mesh = polymesher::mesh(
        distanceR, 200, fixed_pts,
        polymesher::PolyMesherParams<double>{
            .max_iter = 2000,
            .clipping_relax = 0.5,
        });

    MeshExporter exporter(mesh);
    exporter.save("voronoi_mesh_mia_rel03_200.vtu");
  }
  // example of more complex geometry
  {
    const auto distanceR =
        dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
    const auto distanceC = dist3d::SphereDistance<double>({2., 2., 2.}, 0.8);
    const auto distanceFunction = distanceR - distanceC;

    const std::vector<Point<double, 3>> fixed_pts = {};
    const Mesh3D<double, int32_t> mesh = polymesher::mesh(
        distanceFunction, 200, fixed_pts,
        polymesher::PolyMesherParams<double>{.clipping_relax = 0.0});

    {
      MeshExporter exporter(mesh);
      decltype(exporter)::MeshDataAttachement data;
      for (const auto& pt : mesh.getVertexes()) {
        data.vertex_data["field"].push_back(pt[0] + pt[1] + pt[2]);
      }
      for (int i = 0; i < mesh.numCells(); ++i) {
        data.cell_data["id"].push_back(i);
      }
      exporter.setData(data);
      exporter.save("voro3d.vtu");
    }
    {
      MeshExporterSubmesh exporter(mesh, 1);
      exporter.save("voro3d_1.vtu");
    }
  }
  // example of octahedron space-filling tessellation
  {
    const auto mesh = polymesher::buildOctahedronTessellation<double, int32_t>(
        {0., 0., 0.}, {1., 1., 1.}, {10, 10, 10});
    MeshExporter exporter(mesh);
    exporter.save("octa3d.vtu");
  }
  // example of extrusion of heagonal 2d-space-filling tessellation
  {
    const auto mesh_2d = polymesher::buildHexagonTessellation<double, int32_t>(
        {0., 0.}, {1., 1.}, {10, 10});
    const auto mesh = Mesh3D<double, int32_t>::extrude(mesh_2d, {0, 1.}, 3);
    MeshExporter exporter(mesh);
    exporter.save("hexa3d.vtu");
  }
  return 0;
}
