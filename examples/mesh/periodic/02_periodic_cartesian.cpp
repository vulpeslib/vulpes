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

// Author: GitHub Copilot

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <algorithm>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace {

template <typename MeshType>
bool equalMeshShapeAndValues(
    const MeshType& lhs,
    const MeshType& rhs,
    double tol = 1e3 * std::numeric_limits<double>::epsilon()) {
  if (lhs.getVertexes().size() != rhs.getVertexes().size()) {
    return false;
  }
  if (lhs.getCellToVtxMap().size() != rhs.getCellToVtxMap().size()) {
    return false;
  }

  for (std::size_t i = 0; i < lhs.getVertexes().size(); ++i) {
    const auto& a = lhs.getVertexes()[i];
    const auto& b = rhs.getVertexes()[i];
    if (std::abs(a[0] - b[0]) > tol || std::abs(a[1] - b[1]) > tol) {
      return false;
    }
  }

  const auto n_cells = static_cast<std::size_t>(lhs.getCellToVtxMap().size());
  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    const auto row_l = lhs.getCellToVtxMap()[cid];
    const auto row_r = rhs.getCellToVtxMap()[cid];
    const auto row_size = static_cast<std::size_t>(row_l.size());
    if (row_size != static_cast<std::size_t>(row_r.size())) {
      return false;
    }
    for (std::size_t k = 0; k < row_size; ++k) {
      if (row_l[k] != row_r[k]) {
        return false;
      }
    }
  }

  return true;
}

template <typename MeshType>
bool hasSameIndexTag(const MeshType& lhs, const MeshType& rhs) {
  const auto& lhs_tags = lhs.getMeshTags().tags[MeshType::VtxEnty];
  const auto& rhs_tags = rhs.getMeshTags().tags[MeshType::VtxEnty];
  if (!lhs_tags.contains("Index") || !rhs_tags.contains("Index")) {
    return false;
  }
  return lhs_tags.at("Index") == rhs_tags.at("Index");
}

template <typename MeshType>
bool hasExpectedPeriodicState(const MeshType& mesh, int expected_closed_flag) {
  const auto& md = mesh.getMetadata();
  if (!md.ints.contains("MeshPeriodicTopologyClosed") ||
      md.ints.at("MeshPeriodicTopologyClosed").empty()) {
    return false;
  }
  return md.ints.at("MeshPeriodicTopologyClosed").front() ==
         expected_closed_flag;
}

template <typename MeshType>
void printClosedTopologyDiagnostics(const MeshType& mesh_closed) {
  using index_t = int32_t;
  const auto& md = mesh_closed.getMetadata();
  const auto& cell_tags = mesh_closed.getMeshTags().tags[MeshType::CellEnty];
  const auto n_cells = static_cast<std::size_t>(mesh_closed.getCellToVtxMap().size());
  const auto n_facets = static_cast<std::size_t>(mesh_closed.getFacetToVtxMap().size());
  const auto n_vtx = static_cast<std::size_t>(mesh_closed.getVertexes().size());
  const auto n_base = static_cast<std::size_t>(md.ints.at("NumVertices").front());

  bool all_cell_vid_in_range = true;
  index_t max_vid = -1;
  for (std::size_t cid = 0; cid < n_cells; ++cid) {
    const auto row = mesh_closed.getCellToVtxMap()[cid];
    for (const auto vid : row) {
      max_vid = std::max(max_vid, vid);
      if (vid < 0 || static_cast<std::size_t>(vid) >= n_base) {
        all_cell_vid_in_range = false;
      }
    }
  }

  const bool has_preserved_connectivity =
      cell_tags.contains("CellToVtxMap_with_ghosts_data") &&
      cell_tags.contains("CellToVtxMap_with_ghosts_indices");

  std::cout << "\nClosed topology diagnostics:\n";
  std::cout << "  n_vertices(closed) = " << n_vtx << "\n";
  std::cout << "  n_vertices(base md) = " << n_base << "\n";
  std::cout << "  n_cells = " << n_cells << "\n";
  std::cout << "  n_facets = " << n_facets << "\n";
  std::cout << "  max vid in closed cell map = " << max_vid << "\n";
  std::cout << "  closed cell map uses only base ids: "
            << (all_cell_vid_in_range ? "OK" : "FAIL") << "\n";
  std::cout << "  has preserved ghost connectivity tags: "
            << (has_preserved_connectivity ? "YES" : "NO") << "\n";

  if (has_preserved_connectivity) {
    const auto& cdata = cell_tags.at("CellToVtxMap_with_ghosts_data");
    const auto& cidx = cell_tags.at("CellToVtxMap_with_ghosts_indices");
    std::cout << "  preserved c2v data size = " << cdata.size() << "\n";
    std::cout << "  preserved c2v index size = " << cidx.size() << "\n";
    std::cout << "  preserved c2v index expected (n_cells+1): "
              << (cidx.size() == n_cells + 1 ? "OK" : "FAIL") << "\n";
  }

  const bool has_ghost_x = md.doubles.contains("GhostVertices_x");
  const bool has_ghost_y = md.doubles.contains("GhostVertices_y");
  const bool has_ghost_map = md.ints.contains("GhostVertexOriginalIndices");
  std::cout << "  metadata has GhostVertices_x/y/map: "
            << ((has_ghost_x && has_ghost_y && has_ghost_map) ? "YES" : "NO")
            << "\n";

  const auto& vtx_tags = mesh_closed.getMeshTags().tags[MeshType::VtxEnty];
  std::cout << "  closed mesh has vertex Index tag: "
            << (vtx_tags.contains("Index") ? "YES" : "NO") << "\n";

  const std::size_t n_print_cells = std::min<std::size_t>(5, n_cells);
  std::cout << "  first " << n_print_cells << " closed cells (vertex ids):\n";
  for (std::size_t cid = 0; cid < n_print_cells; ++cid) {
    const auto row = mesh_closed.getCellToVtxMap()[cid];
    std::cout << "    cell " << cid << ": ";
    for (std::size_t k = 0; k < static_cast<std::size_t>(row.size()); ++k) {
      std::cout << row[k] << (k + 1 == static_cast<std::size_t>(row.size())
                                  ? ""
                                  : ", ");
    }
    std::cout << "\n";
  }
}

}  // namespace

int main() {
  using index_t = int32_t;
  using MeshType = vulpes::geometry::Mesh2D<double, index_t>;

  // Hardcoded Cartesian resolution: n x n cells
  const index_t n = 3;

  MeshType mesh = vulpes::geometry::mesh2d::rectangle_periodic<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {n, n}, false);

  const auto& md = mesh.getMetadata();
  std::cout << "Periodic metadata summary:\n";
  std::cout << "  XPeriod = " << md.doubles.at("XPeriod").front() << "\n";
  std::cout << "  YPeriod = " << md.doubles.at("YPeriod").front() << "\n";
  std::cout << "  NumVertices = " << md.ints.at("NumVertices").front()
            << "\n";
  std::cout << "  NumCells = " << md.ints.at("NumCells").front() << "\n";
  std::cout << "  NumEdges = " << md.ints.at("NumEdges").front() << "\n";
  std::cout << "  NumPeriodicGhosts = "
            << md.ints.at("NumPeriodicGhosts").front() << "\n";
  std::cout << "  MeshPeriodicTopologyClosed = "
            << md.ints.at("MeshPeriodicTopologyClosed").front() << "\n";

  const auto& verts = mesh.getVertexes();
  const auto n_base = md.ints.at("NumVertices").front();
  const auto n_ghost = md.ints.at("NumPeriodicGhosts").front();
  const auto& index_tag =
      mesh.getMeshTags().tags[MeshType::VtxEnty].at("Index");

  std::cout << "\nVertex debug (id: (x,y), IndexTag, kind):\n";
  for (index_t vid = 0; vid < static_cast<index_t>(verts.size()); ++vid) {
    const bool is_ghost = vid >= n_base;
    std::cout << "  " << vid << ": (" << verts[vid][0] << ", "
              << verts[vid][1] << "), idx=" << index_tag[vid] << ", "
              << (is_ghost ? "ghost" : "base") << "\n";
  }

  std::cout << "\nGhost summary:\n";
  std::cout << "  base vertices  : " << n_base << "\n";
  std::cout << "  ghost vertices : " << n_ghost << "\n";
  if (md.ints.contains("GhostVertexOriginalIndices")) {
    const auto& gmap = md.ints.at("GhostVertexOriginalIndices");
    std::cout << "  ghost->original map entries: " << gmap.size() << "\n";
  }

    std::cout << "\nRound-trip topology test (open -> close -> open):\n";
    const auto mesh_closed = vulpes::geometry::mesh2d::closePeriodicTopology(mesh);
    const auto mesh_reopened =
      vulpes::geometry::mesh2d::openPeriodicTopology(mesh_closed);

    const bool closed_flag_ok = hasExpectedPeriodicState(mesh_closed, 1);
    const bool reopened_flag_ok = hasExpectedPeriodicState(mesh_reopened, 0);
    const bool geometry_ok = equalMeshShapeAndValues(mesh, mesh_reopened);
    const bool index_tag_ok = hasSameIndexTag(mesh, mesh_reopened);
    const bool compatible =
      closed_flag_ok && reopened_flag_ok && geometry_ok && index_tag_ok;

    std::cout << "  close flag set to 1: " << (closed_flag_ok ? "OK" : "FAIL")
        << "\n";
    std::cout << "  reopen flag set to 0: "
        << (reopened_flag_ok ? "OK" : "FAIL") << "\n";
    std::cout << "  geometry/connectivity round-trip: "
        << (geometry_ok ? "OK" : "FAIL") << "\n";
    std::cout << "  vertex Index tag round-trip: "
        << (index_tag_ok ? "OK" : "FAIL") << "\n";
    std::cout << "  overall compatibility: "
        << (compatible ? "PASS" : "FAIL") << "\n";

    printClosedTopologyDiagnostics(mesh_closed);

  const std::string output_dir = "/workspaces/vulpes/build/output_vtk/";
  std::filesystem::create_directories(output_dir);

  const std::string output_file = output_dir + "cartesian_mesh_n" +
                                  std::to_string(n) + ".vtu";
  const std::string output_file_closed =
      output_dir + "cartesian_mesh_n" + std::to_string(n) + "_closed.vtu";
  const std::string output_file_reopened =
      output_dir + "cartesian_mesh_n" + std::to_string(n) + "_reopened.vtu";

  vulpes::geometry::MeshExporter<MeshType> exporter(mesh);
  exporter.save(output_file);
  vulpes::geometry::MeshExporter<MeshType>(mesh_closed).save(output_file_closed);
  vulpes::geometry::MeshExporter<MeshType>(mesh_reopened)
      .save(output_file_reopened);

  std::cout << "Generated Cartesian mesh with n = " << n << "\n";
  std::cout << "Output written to: " << output_file << "\n";
  std::cout << "Closed topology output: " << output_file_closed << "\n";
  std::cout << "Reopened topology output: " << output_file_reopened << "\n";

  return 0;
}
