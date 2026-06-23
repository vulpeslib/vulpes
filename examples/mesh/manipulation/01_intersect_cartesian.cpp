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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <filesystem>
#include <vector>

#include <vulpes/geometry/mesh/mesh_2d.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/env.hpp>

int main() {
  using namespace vulpes::geometry;
  const std::string output_dir = "output/manipulation/";
  std::filesystem::create_directories(output_dir);
  const auto mesh = mesh2d::read<double, int32_t>(
      vulpes::getVulpesRoot() + "/examples/data/BrainCoronalNoHoles.vtu", true);

  const auto new_mesh = mesh2d::intersectCartesianGrid(mesh, 16);
  exportMesh(
      new_mesh, output_dir + "CartesianIntersectionBrainCoronalHoles.vtu");

  std::cout << "Starting mesh: " << mesh.numCells() << " " << mesh.nEntity(1)
            << std::endl;
  std::cout << "Clipped cmesh: " << new_mesh.numCells() << " "
            << new_mesh.nEntity(1) << std::endl;
  return 0;
}
