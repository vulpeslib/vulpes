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

#include <vulpes/datastructure/index_tracker.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/env.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>
#include <vulpes/utils/vvutils.hpp>

double smallestEdge(const auto& mesh) {
  double smallest_edge = std::numeric_limits<double>::max();
  for (int eid = 0; eid < mesh.getFacetToVtxMap().size(); ++eid) {
    const auto vtx1 = mesh.getVertexes()[mesh.getFacetToVtxMap()[eid][0]];
    const auto vtx2 = mesh.getVertexes()[mesh.getFacetToVtxMap()[eid][1]];
    smallest_edge = std::min(smallest_edge, (vtx1 - vtx2).squaredNorm());
  }
  return smallest_edge;
}

int main() {
  using namespace vulpes;
  using namespace vulpes::geometry;
  const std::string output_dir = "output/manipulation/";
  std::filesystem::create_directories(output_dir);

  const auto mesh = mesh2d::read<double, int32_t>(
      vulpes::getVulpesRoot() + "/examples/data/BrainPatch.vtu", true, true);

  const auto smallest_edge = smallestEdge(mesh);
  std::cout << "Smallest edge: " << smallest_edge << std::endl;

  auto cell_tag = mesh.getMeshTags().tags[2].at("CellID");
  internal::removeEmptySets(cell_tag);
  datastructure::IndexTracker<int32_t> indicator(cell_tag);

  // extract the subdomains
  const auto mesh0 = mesh.subMesh(indicator.indicesOf(0));
  const auto mesh1 = mesh.subMesh(indicator.indicesOf(1));
  exportMesh(mesh0, output_dir + "BrainPatchField0.vtu");
  exportMesh(mesh1, output_dir + "BrainPatchField1.vtu");

  // intersect the cartesian grids
  const auto grids = mesh2d::internal::buildCartesianBbox(mesh, 128, 1.0);
  auto cart0 = mesh2d::intersectCartesianGrid(mesh0, grids, 0.25);
  cart0.getMeshTags().tags[2]["CellID"].resize(cart0.numCells(), 0);
  exportMesh(cart0, output_dir + "CartIntersectBrainPatchField0.vtu");
  auto cart1 = mesh2d::intersectCartesianGrid(mesh1, grids, 0.25);
  cart1.getMeshTags().tags[2]["CellID"].resize(cart1.numCells(), 1);
  exportMesh(cart1, output_dir + "CartIntersectBrainPatchField1.vtu");

  // merge the meshes
  auto new_mesh = mesh2d::mergeMeshes(cart0, cart1);
  new_mesh = mesh2d::collapseEdges(new_mesh, 0.1 * smallest_edge);
  exportMesh(new_mesh, output_dir + "CartIntersectBrainPatch.vtu");

  return 0;
}
