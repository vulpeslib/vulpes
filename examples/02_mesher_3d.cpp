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

#include <vulpes/geometry/mesher.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>

int main() {
  using namespace vulpes::geometry;
  const auto distanceR =
      dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
  const auto distanceC = dist3d::SphereDistance<double>({2., 2., 2.}, 0.8);
  const auto distanceFunction = distanceR - distanceC;

  const std::vector<Point<double, 3>> fixed_pts = {};
  const Mesh3D<double, int32_t> mesh =
      polymesher::mesh(distanceFunction, 200, fixed_pts);

  MeshExporter exporter(mesh);
  exporter.save("voro3d.vtu");
  return 0;
}
