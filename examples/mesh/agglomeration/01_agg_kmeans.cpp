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
#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  //-----------------
  // Options
  //-------------
  if (argc < 3) {
    std::cout << "Need to pass 'n_initial_cells' and 'n_target_agg_cell'"
              << std::endl;
    std::exit(-1);
  }
  const int32_t n_initial_cells = std::stoi(argv[1]);
  const int32_t n_target_agg_cell = std::stoi(argv[2]);

  using namespace vulpes::geometry;
  const std::string output_dir = "output/agglomeration/";
  std::filesystem::create_directories(output_dir);

  //-------------------------------
  // Mesh creation
  //----------------------------
  const int n = std::sqrt(n_initial_cells);
  Mesh2D<double, int32_t> mesh = mesh2d::rectangle<double, int32_t>(
      {-1.0, -1.0}, {1.0, 1.0}, {n, n}, true);
  exportMesh(mesh, output_dir + "KMeansOriginal.vtu");

  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Base);

  //----------------------
  // Direct K ways
  //----------------
  const auto k_mesh_direct =
      kmeans.agglomerate(mesh, MethodType::DirectKWay, n_target_agg_cell)[0];
  exportMesh(k_mesh_direct, output_dir + "KMeansDirectKWay.vtu");

  //----------------------
  // Mult fact
  //----------------
  const auto target_h = std::sqrt(4. / n_target_agg_cell);
  std::cout << "target h:" << target_h << std::endl;
  const auto k_mesh_mult =
      kmeans.agglomerate(mesh, MethodType::MultFactor, target_h);
  for (size_t i = 0; i < k_mesh_mult.size(); ++i) {
    exportMesh(
        k_mesh_mult[i],
        output_dir + "KMeansMultFact_" + std::to_string(i) + ".vtu");
  }

  //----------------------
  // Bisect
  //----------------
  const int32_t target_lvl = std::floor(std::log2(n_target_agg_cell));
  std::cout << "target lvl:" << target_lvl << std::endl;
  auto k_mesh_bisect =
      kmeans.agglomerate(mesh, MethodType::BisectNRef, target_lvl);
  for (size_t i = 0; i < k_mesh_bisect.size(); ++i) {
    exportMesh(
        k_mesh_bisect[i],
        output_dir + "KMeansBisectNRef_" + std::to_string(i) + ".vtu");
  }

  return 0;
}
