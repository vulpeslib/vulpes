// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);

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
  exportMesh(mesh, output_dir + "ParmetisOriginal.vtu");

  //---------------
  // DirectKWay
  //--------------------------
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;
  Profiler::start("agg");
  auto parm_direct_k = parmetis_agg.agglomerate(
      mesh, MethodType::DirectKWay, n_target_agg_cell)[0];
  Profiler::stop("agg");
  exportMesh(parm_direct_k, output_dir + "ParmetisDirectKWay.vtu");

  //---------------
  // BisectNRef
  //--------------------------
  const int32_t target_lvl = std::floor(std::log2(n_target_agg_cell));
  std::cout << "target lvl:" << target_lvl << std::endl;
  Profiler::start("agg");
  auto parmetis_bisect =
      parmetis_agg.agglomerate(mesh, MethodType::BisectNRef, target_lvl);
  Profiler::stop("agg");
  for (size_t i = 0; i < parmetis_bisect.size(); ++i) {
    exportMesh(
        parmetis_bisect[i],
        output_dir + "ParmetisBisectNRef_" + std::to_string(i) + ".vtu");
  }

  //---------------
  // MultFact
  //--------------------------
  const auto target_h = std::sqrt(4. / n_target_agg_cell);
  std::cout << "target h:" << target_h << std::endl;
  Profiler::start("agg");
  const auto parmetis_mult =
      parmetis_agg.agglomerate(mesh, MethodType::MultFactor, target_h);
  Profiler::stop("agg");
  for (size_t i = 0; i < parmetis_mult.size(); ++i) {
    exportMesh(
        parmetis_mult[i],
        output_dir + "ParmetisFact_" + std::to_string(i) + ".vtu");
  }

  Profiler::print();
  return 0;
}
