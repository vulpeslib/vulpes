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
#include <vector>

#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes::geometry;
  const std::string output_dir = "output/generation/";
  std::filesystem::create_directories(output_dir);

  // example of a square with two circular inclusions in the corners

  const auto distanceRectangle =
      dist2d::RectangleDistance<double>({0., 0.}, {1., 1.});
  const auto distanceCircle1 = dist2d::CircleDistance<double>({0, 0}, 0.2);
  const auto distanceCircle2 = dist2d::CircleDistance<double>({1, 1}, 0.2);

  const auto distanceFunction1 =
      (distanceRectangle - distanceCircle1) - distanceCircle2;
  const auto distanceFunction2 = distanceRectangle & distanceCircle1;
  const auto distanceFunction3 = distanceRectangle & distanceCircle2;

  // mesh the square without the corners
  const auto [mesh1, centroid1] = vulpoly::mesh(distanceFunction1, 1000, {});
  exportMesh(mesh1, output_dir + "square_no_corners.vtu");
  // mesh the lower left corner
  const auto [mesh2, centroid2] = vulpoly::mesh(distanceFunction2, 300, {});
  exportMesh(mesh2, output_dir + "quarter_circle_LL.vtu");
  // mesh the upper right corner
  const auto [mesh3, centroid3] = vulpoly::mesh(distanceFunction3, 300, {});
  exportMesh(mesh3, output_dir + "quarter_circle_UR.vtu");

  // filter and merge the centroids to be only the internal to the domain
  std::vector<Point<double, 2>> centroids;
  for (const auto& pt : centroid1) {
    if (computeDistance(pt, distanceFunction1).back() < 0.0) {
      centroids.push_back(pt);
    }
  }
  for (const auto& pt : centroid2) {
    if (computeDistance(pt, distanceFunction2).back() < 0.0) {
      centroids.push_back(pt);
    }
  }
  for (const auto& pt : centroid3) {
    if (computeDistance(pt, distanceFunction3).back() < 0.0) {
      centroids.push_back(pt);
    }
  }

  // do one step of voronoi to merge the three meshes
  auto mesh4 = vulpoly::mesh(
      centroids, distanceRectangle, {},
      vulpoly::VulPolyParams<double>{.max_iter = 1, .clip_to_bnd = false});
  exportMesh(mesh4, output_dir + "multi_domain_dull_bnd.vtu");

  // manually put on the circumference the points near the boundary
  // we do this by manual inspection of "multi_domain_dull_bnd.vtu"
  {
    Point<double, 2> C(0.0, 0.0);
    double r = 0.191;
    for (auto& vtx : mesh4.getVertexes()) {
      const auto d = (vtx - C).norm();
      if (d > .186 && d < .196) {
        const auto v = vtx - C;
        const double distance = v.norm();
        const auto v_normalized = v / distance;
        vtx = C + r * v_normalized;
      }
    }
  }
  {
    Point<double, 2> C(1.0, 1.0);
    double r = 0.193;
    for (auto& vtx : mesh4.getVertexes()) {
      const auto d = (vtx - C).norm();
      if (d > .185 && d < .198) {
        const auto v = vtx - C;
        const double distance = v.norm();
        const auto v_normalized = v / distance;
        vtx = C + r * v_normalized;
      }
    }
  }

  exportMesh(mesh4, output_dir + "multi_domain_sharp_bnd.vtu");

  return 0;
}
