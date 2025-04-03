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
      dist2d::RectangleDistance<double>({1., 1.}, {3., 2.});
  const auto distanceCircle = dist2d::CircleDistance<double>({3, 2}, 0.5);
  const auto distanceFunction = distanceRectangle | distanceCircle;

  const std::vector<Point<double, 2>> fixed_pts = {
      {2.5, 2.0}, {3.0, 1.5}, {1, 1}, {1, 2}, {3, 1},
  };

  const Mesh2D<double, int32_t> mesh =
      polymesher::mesh(distanceFunction, 100, fixed_pts);
  MeshExporter exporter(mesh);
  exporter.save("voro2d.vtu");
  return 0;
}
