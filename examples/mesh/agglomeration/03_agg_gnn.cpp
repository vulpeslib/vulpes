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
#include <vector>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/env.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  using namespace vulpes::geometry;
  const std::string output_dir = "output/agglomeration/";
  std::filesystem::create_directories(output_dir);

  //-------------------------------
  // Options
  //----------------------------
  if (argc < 3) {
    std::cout << "Need to pass 'n_initial_cells' and 'n_target_agg_cell'"
              << std::endl;
    std::exit(-1);
  }
  const int32_t n_initial_cells = std::stoi(argv[1]);
  const int32_t n_target_agg_cell = std::stoi(argv[2]);

  const std::string model_dir =
      vulpes::getVulpesRoot() + "/vulpes/geometry/gnn_models/";

  //-------------------------------
  // Mesh creation
  //----------------------------
  const int n = std::sqrt(n_initial_cells);
  Mesh2D<double, int32_t> mesh = mesh2d::rectangle<double, int32_t>(
      {-1.0, -1.0}, {1.0, 1.0}, {n, n}, true);
  exportMesh(mesh, output_dir + "GNNOriginal.vtu");

  //---------------
  // BisectNRef
  //--------------------------

  const int32_t target_lvl = std::floor(std::log2(n_target_agg_cell));
  std::cout << "target lvl:" << target_lvl << std::endl;
  GNNAgglomeration<Mesh2D<double, int32_t>> gnn_agg(model_dir, SAGEType::Base);
  Profiler::start("agg");
  auto gnn_bisect =
      gnn_agg.agglomerate(mesh, MethodType::BisectNRef, target_lvl, true);
  Profiler::stop("agg");
  for (size_t i = 0; i < gnn_bisect.size(); ++i) {
    exportMesh(
        gnn_bisect[i],
        output_dir + "SageBisectNRef_" + std::to_string(i) + ".vtu");
  }

  //---------------
  // MultFact
  //--------------------------
  const auto target_h = std::sqrt(4. / n_target_agg_cell);
  std::cout << "target h:" << target_h << std::endl;
  Profiler::start("agg");
  auto gnn_mult_fact =
      gnn_agg.agglomerate(mesh, MethodType::MultFactor, target_h, true);
  Profiler::stop("agg");
  for (size_t i = 0; i < gnn_mult_fact.size(); ++i) {
    exportMesh(
        gnn_mult_fact[i],
        output_dir + "SageMultFact_" + std::to_string(i) + ".vtu");
  }

  Profiler::print();
  return 0;
}
