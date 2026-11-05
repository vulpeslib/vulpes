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

// Author: Andrea Cassarà <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Meshes of arbitrary polygons: a polygon given by its vertices, the same
// polygon with a circular hole, and polygons read from GeoJSON files.

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/env.hpp>

#include "examples/mesh/generation/polygon_utilities.hpp"

int main() {
  using namespace vulpes::geometry;
  using polygon_utilities::Point2;
  const std::string output_dir = "output/generation/";
  std::filesystem::create_directories(output_dir);

  const auto report = [](const std::string& name, const auto& mesh,
                         double polygon_area) {
    double mesh_area = 0.0;
    for (int32_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      mesh_area += Cell2D<double, int32_t>(mesh, cell_id, CellInitMeasure)
                       .measure();
    }
    std::cout << name << ": " << mesh.numCells() << " cells, area "
              << mesh_area << ", polygon area " << polygon_area << std::endl;
  };

  // an L-shaped polygon given by its vertices
  const std::vector<Point2> l_shape = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.4},
                                       {0.4, 0.4}, {0.4, 1.0}, {0.0, 1.0}};
  const auto l_mesh = polygon_utilities::meshPolygon(l_shape, 300, 200);
  exportMesh(l_mesh, output_dir + "polygon_l_shape.vtu");
  report("L shape", l_mesh, polygon_utilities::polygonArea(l_shape));

  // PolygonDistance combines with the other distance functions: the same
  // polygon with a circular hole
  const dist2d::PolygonDistance<double> l_distance(l_shape);
  const dist2d::CircleDistance<double> hole({0.2, 0.2}, 0.1);
  const auto [hole_mesh, centroids] =
      vulpoly::mesh(l_distance - hole, 300, {});
  exportMesh(hole_mesh, output_dir + "polygon_l_shape_hole.vtu");
  report(
      "L shape with a hole", hole_mesh,
      polygon_utilities::polygonArea(l_shape) - M_PI * 0.1 * 0.1);

  // polygons from GeoJSON files; Lake Como has a detailed boundary, so only
  // some of its vertices are kept
  const std::string data_dir =
      vulpes::getVulpesRoot() + "/examples/data/polygons/";
  struct Domain {
    std::string name;
    std::size_t stride;
  };
  for (const auto& domain : std::vector<Domain>{
           {"Pentagon", 1},
           {"Concave_L", 1},
           {"Concave_C", 1},
           {"Lake_Como", 12}}) {
    auto vertices = polygon_utilities::sampleVertices(
        polygon_utilities::readGeoJson(data_dir + domain.name + ".geojson"),
        domain.stride);
    polygon_utilities::translateToOrigin(vertices);
    const auto mesh = polygon_utilities::meshPolygon(vertices, 300, 200);
    exportMesh(mesh, output_dir + "polygon_" + domain.name + ".vtu");
    report(domain.name, mesh, polygon_utilities::polygonArea(vertices));
  }

  return 0;
}
