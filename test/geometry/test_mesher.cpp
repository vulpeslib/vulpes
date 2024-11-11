// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#include <gtest/gtest.h>

#include <vector>

#include "vulpes/geometry/mesher.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, Polymesher) {
  const auto distanceRectangle =
      dist2d::RectangleDistance<double>({1., 1.}, {3., 2.});
  const auto distanceCircle = dist2d::CircleDistance<double>({3, 2}, 0.5);
  const auto distanceFunction = distanceRectangle | distanceCircle;

  const std::vector<Point<double, 2>> fixed_pts = {
      {2.5, 2.0}, {3.0, 1.5}, {1, 1}, {1, 2}, {3, 1},
  };

  const Mesh2D<double, int32_t> mesh =
      polymesher::mesh(distanceFunction, 100, fixed_pts);
  mesh.outputVTU("voro2d.vtu");
}

TEST(GeometryTest, Polymesher3D) {
  const auto distanceR =
      dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
  const auto distanceC = dist3d::SphereDistance<double>({2., 2., 2.}, 0.8);
  const auto distanceFunction = distanceR - distanceC;

  const std::vector<Point<double, 3>> fixed_pts = {};
  const Mesh3D<double, int32_t> mesh =
      polymesher::mesh(distanceFunction, 200, fixed_pts);
  mesh.outputVTU("voro3d.vtu");
}

TEST(GeometryTest, Rectangle) {
  const auto mesh =
      mesh2d::rectangle<double, int32_t>({0, 0.}, {1., 2}, {10, 20}, true);
  mesh.outputVTU("rectanlge.vtu");
}

TEST(GeometryTest, RectCuboid) {
  const auto mesh = mesh3d::rect_cuboid<double, int32_t>(
      {0, 0, 0.}, {1., 2, 3}, {10, 10, 10}, true);
  mesh.outputVTU("rect_cuboid.vtu");
}

}  // namespace geometry
}  // namespace vulpes
