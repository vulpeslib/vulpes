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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Meshes of arbitrary polygons with PolygonDistance: polygons given by their
// vertices, and one of them with a circular hole.

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes::geometry;
  using Point2 = Point<double, 2>;
  const std::string output_dir = "output/generation/";
  std::filesystem::create_directories(output_dir);

  const auto report = [](const std::string& name, const auto& mesh,
                         double polygon_area) {
    double mesh_area = 0.0;
    for (int32_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      mesh_area +=
          Cell2D<double, int32_t>(mesh, cell_id, CellInitMeasure).measure();
    }
    std::cout << name << ": " << mesh.numCells() << " cells, area " << mesh_area
              << ", polygon area " << polygon_area << std::endl;
  };
  const auto polygonArea = [](const std::vector<Point2>& vertices) {
    double area = 0.0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      const auto& start = vertices[i];
      const auto& end = vertices[(i + 1) % vertices.size()];
      area += start[0] * end[1] - end[0] * start[1];
    }
    return 0.5 * std::abs(area);
  };

  struct Domain {
    std::string name;
    std::vector<Point2> vertices;
  };
  const std::vector<Point2> l_shape = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.4},
                                       {0.4, 0.4}, {0.4, 1.0}, {0.0, 1.0}};
  const std::vector<Domain> domains = {
      {"l_shape", l_shape},
      {"c_shape",
       {{0.0, 0.0},
        {1.0, 0.0},
        {1.0, 0.2},
        {0.3, 0.2},
        {0.3, 0.4},
        {0.8, 0.4},
        {0.8, 0.6},
        {0.3, 0.6},
        {0.3, 0.8},
        {1.0, 0.8},
        {1.0, 1.0},
        {0.0, 1.0}}},
      {"pentagon",
       {{0.5, 0.9},
        {0.880423, 0.623607},
        {0.735114, 0.176393},
        {0.264886, 0.176393},
        {0.119577, 0.623607}}}};

  for (const auto& domain : domains) {
    const dist2d::PolygonDistance<double> polygon(domain.vertices);
    const auto [mesh, centroids] = vulpoly::mesh(polygon, 300, {});
    // Moving the vertices onto the boundary can leave very short edges. Two
    // passes: a pass skips the edges next to one it has just collapsed.
    const double area = polygonArea(domain.vertices);
    const double tolerance = 0.02 * std::sqrt(area / mesh.numCells());
    const auto clean_mesh = mesh2d::collapseEdges(
        mesh2d::collapseEdges(mesh, tolerance), tolerance);
    exportMesh(clean_mesh, output_dir + "polygon_" + domain.name + ".vtu");
    report(domain.name, clean_mesh, area);
  }

  // PolygonDistance combines with the other distance functions: the L shape
  // with a circular hole
  const dist2d::PolygonDistance<double> l_distance(l_shape);
  const dist2d::CircleDistance<double> hole({0.2, 0.2}, 0.1);
  const auto [hole_mesh, hole_centroids] =
      vulpoly::mesh(l_distance - hole, 300, {});
  exportMesh(hole_mesh, output_dir + "polygon_l_shape_hole.vtu");
  report(
      "l_shape with a hole", hole_mesh,
      polygonArea(l_shape) - M_PI * 0.1 * 0.1);

  return 0;
}
