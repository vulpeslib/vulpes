// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>
#include <vulpes/utils/vvutils.hpp>

int main(int argc, char* argv[]) {
  using namespace vulpes::geometry;

  vulpes::mpi::MpiHandle::init(&argc, &argv);

  const auto mesh = mesh2d::read<double, int32_t>(
      "/workspaces/vulpes/examples/data/BrainVentricle.vtu", true, true);
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Base);
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;

  const auto par_mesh_direct = parmetis_agg.agglomerate(
      mesh, MethodType::DirectKWay, 3100, true, "CellID")[0];
  exportMesh(par_mesh_direct, "BrainVentricleParmetisDirectKWay.vtu");

  const auto k_mesh_direct =
      kmeans.agglomerate(mesh, MethodType::DirectKWay, 3100, true, "CellID")[0];
  exportMesh(k_mesh_direct, "BrainVentricleKMeansDirectKWay.vtu");

  return 0;
}
