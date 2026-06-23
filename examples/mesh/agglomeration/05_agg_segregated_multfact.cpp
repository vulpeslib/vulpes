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

#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/env.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  using namespace vulpes::geometry;

  vulpes::mpi::MpiHandle::init(&argc, &argv);
  const std::string output_dir = "output/agglomeration/";
  std::filesystem::create_directories(output_dir);

  const auto mesh = mesh2d::read<double, int32_t>(
      vulpes::getVulpesRoot() + "/examples/data/Emilia7.vtu", true, true);

  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Base);
  auto meshes = kmeans.agglomerate(
      mesh, MethodType::MultFactor, 2000.0, true, "PhysicalTag");

  for (size_t i = 0; i < meshes.size(); ++i) {
    MeshExporter exporter(meshes[i]);
    exporter.save(output_dir + "Emilia7KMeans_" + std::to_string(i) + ".vtu");
  }

  return 0;
}
