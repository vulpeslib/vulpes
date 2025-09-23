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

#include <vulpes/datastructure/index_tracker.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main() {
  using namespace vulpes;
  using namespace vulpes::geometry;

  auto mesh = mesh2d::read<double, int32_t>(
      "/workspaces/vulpes/examples/data/BrainVentricle.vtu", true, true);
  internal::removeEmptySets(mesh.getMeshTags().tags[2]["CellID"]);

  datastructure::IndexTracker<int32_t> indicator(
      mesh.getMeshTags().tags[2]["CellID"]);

  // extract the subdomains
  const auto mesh0 = mesh.subMesh(indicator.indicesOf(0));
  const auto mesh1 = mesh.subMesh(indicator.indicesOf(1));
  exportMesh(mesh0, "BrainVentricleField0.vtu");
  exportMesh(mesh1, "BrainVentricleField1.vtu");
  
  // intersect the cartesian grids
  const auto grids = mesh2d::internal::buildCartesianBbox(mesh, 128, 1.0);
  const auto cart0 = mesh2d::intersectCartesianGrid(mesh0, grids, 0.25);
  exportMesh(cart0, "CartIntersectBrainVentricleField0.vtu");
  const auto cart1 = mesh2d::intersectCartesianGrid(mesh1, grids, 0.25);
  exportMesh(cart1, "CartIntersectBrainVentricleField1.vtu");

  // merge the meshes
  const auto new_mesh = mesh2d::mergeMeshes(cart0, cart1);
  exportMesh(new_mesh, "CartIntersectBrainVentricle.vtu");

  return 0;
}
