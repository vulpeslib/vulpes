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

#include "vulpes/geometry/mesher.hpp"

namespace vulpes {
namespace geometry {
// TEST(GeometryTest, Distance) {
//   auto distanceRectangle =
//       polymesher::RectangleDistance<double>({1., 1.}, {3., 2.});
//   auto distanceCircle = polymesher::CircleDistance<double>({3, 2}, 0.8);
//   auto distanceUnion = distanceRectangle | distanceCircle;
//   auto distanceIntersection = distanceRectangle & distanceCircle;
//   auto distanceDifference = distanceRectangle - distanceCircle;

//   for (double x = 0; x < 5.0; x += 0.02) {
//     for (double y = 0; y < 5.0; y += 0.02) {
//       double d1 = polymesher::computeDistance({x, y},
//       distanceRectangle).back(); double d2 = polymesher::computeDistance({x,
//       y}, distanceCircle).back(); double d3 = polymesher::computeDistance({x,
//       y}, distanceUnion).back(); double d4 =
//           polymesher::computeDistance({x, y}, distanceIntersection).back();
//       double d5 =
//           polymesher::computeDistance({x, y}, distanceDifference).back();
//       std::printf("%f,%f,%f,%f,%f,%f,%f\n", x, y, d1, d2, d3, d4, d5);
//     }
//   }
// }

TEST(GeometryTest, Polymesher) {
  auto distanceRectangle =
      dist2d::RectangleDistance<double>({1., 1.}, {3., 2.});
  auto distanceCircle = dist2d::CircleDistance<double>({3, 2}, 0.5);
  auto distanceFunction = distanceRectangle | distanceCircle;

  std::vector<Point<double, 2>> fixed_pts = {
      {2.5, 2.0}, {3.0, 1.5}, {1, 1}, {1, 2}, {3, 1},
  };

  polymesher::mesh(distanceFunction, 100, fixed_pts);
}

// TEST(GeometryTest, Polymesher) {
//   auto distanceR =
//       dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
//   auto distanceC = dist3d::SphereDistance<double>({2., 2., 2.}, 0.8);
//   auto distanceFunction = distanceR - distanceC;

//   const std::vector<Point<double, 3>> fixed_pts = {};
//   // TODO: check reflections for 3D case, some seems to be too far from
//   border polymesher::mesh(distanceFunction, 1000, fixed_pts);
// }

}  // namespace geometry
}  // namespace vulpes