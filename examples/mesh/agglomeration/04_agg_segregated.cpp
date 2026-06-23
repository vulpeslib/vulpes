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

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/env.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>
#include <vulpes/utils/vvutils.hpp>

int main(int argc, char* argv[]) {
  using namespace vulpes::geometry;
  using namespace vulpes::datastructure;

  vulpes::mpi::MpiHandle::init(&argc, &argv);
  const std::string output_dir = "output/agglomeration/";
  std::filesystem::create_directories(output_dir);

  // uniform white-gray agglomeration
  {
    const auto mesh = mesh2d::read<double, int32_t>(
        vulpes::getVulpesRoot() + "/examples/data/BrainPatch.vtu", true, true);
    KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Base);
    ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;

    const auto par_mesh_direct = parmetis_agg.agglomerate(
        mesh, MethodType::DirectKWay, 3100, true, "CellID")[0];
    exportMesh(
        par_mesh_direct, output_dir + "BrainPatchParmetisDirectKWay.vtu");

    const auto k_mesh_direct = kmeans.agglomerate(
        mesh, MethodType::DirectKWay, 3100, true, "CellID")[0];
    exportMesh(k_mesh_direct, output_dir + "BrainPatchKMeansDirectKWay.vtu");
  }

  // custom white-gray agglomeration
  {
    auto mesh = mesh2d::read<double, int32_t>(
        vulpes::getVulpesRoot() + "/examples/data/BrainPatchHole.vtu", true,
        true);
    const auto ntags = vulpes::geometry::internal::removeEmptySets(
        mesh.getMeshTags().tags[2]["CellID"]);
    exportMesh(mesh, output_dir + "BrainPatchHoleParmetis.0.vtu");

    ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;
    std::vector<int32_t> agg_sizes = {1000, 500};
    for (int32_t agg_id = 0; agg_id < ntags; ++agg_id) {
      auto mesh_tmp = mesh2d::read<double, int32_t>(
          output_dir + "BrainPatchHoleParmetis." + std::to_string(agg_id) +
              ".vtu",
          true, true);

      IndexTracker<int64_t> tracker(
          mesh_tmp.getMeshTags().tags[2].at("CellID"));
      const auto agg_ids = tracker.indicesOf(agg_id);
      const auto par_mesh_direct = parmetis_agg.agglomerate(
          mesh_tmp, MethodType::DirectKWay, agg_sizes[agg_id], true, "CellID",
          tracker.indicesOf(agg_id))[0];

      exportMesh(
          par_mesh_direct, output_dir + "BrainPatchHoleParmetis." +
                               std::to_string(agg_id + 1) + ".vtu");
    }
  }

  return 0;
}
