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
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <filesystem>
#include <vector>

#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

/*
Uncomment the code that you need based on your preferred element type.
*/

int main() {
  using namespace vulpes::geometry;
  const std::string output_dir = "output/generation/";
  std::filesystem::create_directories(output_dir);
  // ---------------------------------------------------------------------------
  // example of Polygonal Mesh generation
  // For a convergence study use: {16384, 32768, 65536, 131072, 262144}
  for (int numelems : {64, 256}) {
    std::cout << "Generating mesh with " << numelems << " elements."
              << std::endl;
    const auto distanceR =
        dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});

    const std::vector<Point<double, 3>> fixed_pts = {};
    const auto [mesh, centroids] = vulpoly::mesh(
        distanceR, numelems, fixed_pts,
        vulpoly::VulPolyParams<double>{
            .max_iter = 1000,
            .clipping_relax = 0.0,
        });

    MeshExporter exporter(mesh);
    exporter.save(
        output_dir + "Mesh_cube_poly_" + std::to_string(numelems) + ".vtu");
  }
  // ---------------------------------------------------------------------------
  // example of more complex geometry
  // {
  //   const auto distanceR =
  //       dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
  //   const auto distanceC = dist3d::SphereDistance<double>({2., 2., 2.}, 0.8);
  //   const auto distanceFunction = distanceR - distanceC;

  //   const std::vector<Point<double, 3>> fixed_pts = {};
  //   const auto [mesh, centroids] = vulpoly::mesh(
  //       distanceFunction, 200, fixed_pts,
  //       vulpoly::VulPolyParams<double>{.clipping_relax = 0.0});
  //   exportMesh(mesh, "CubeWithoutCorner.vtu");
  // }
  // // example of octahedron space-filling tessellation
  // {
  //   const auto mesh = vulpoly::buildOctahedronTessellation<double,
  //   int32_t>(
  //       {0., 0., 0.}, {1., 1., 1.}, {10, 10, 10});
  //   MeshExporter exporter(mesh);
  //   exporter.save("octa3d.vtu");
  // }
  // // example of extrusion of heagonal 2d-space-filling tessellation
  // {
  //   const auto mesh_2d = vulpoly::buildHexagonTessellation<double,
  //   int32_t>(
  //       {0., 0.}, {1., 1.}, {10, 10});
  //   const auto mesh = Mesh3D<double, int32_t>::extrude(mesh_2d, {0, 1.}, 3);
  //   MeshExporter exporter(mesh);
  //   exporter.save("hexa3d.vtu");
  // }
  return 0;
}
