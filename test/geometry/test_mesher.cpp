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
TEST(GeometryTest, Distance) { 
  
  auto distanceFunction = polymesher::RectangleDistance({1, 1}, {4, 4}) | polymesher::CircleDistance({4, 4}, 2.0); 
  auto distance = polymesher::computeDistance({0, 0}, distanceFunction);

  auto distance2 = polymesher::computeDistance({0, 0}, polymesher::RectangleDistance({1, 1}, {4, 4}));
  
}
}  // namespace geometry
}  // namespace vulpes