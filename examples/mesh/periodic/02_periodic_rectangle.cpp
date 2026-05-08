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

// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace {

template <typename MeshType>
void printCellConnectivity(const MeshType& mesh, const std::string& label) {
  const std::size_t n_print = std::min<std::size_t>(
      10, static_cast<std::size_t>(mesh.getCellToVtxMap().size()));
  std::cout << label << " -- first " << n_print << " cells (vertex ids):\n";
  for (std::size_t cid = 0; cid < n_print; ++cid) {
    const auto row = mesh.getCellToVtxMap()[cid];
    std::cout << "  cell " << cid << ": ";
    for (std::size_t k = 0; k < static_cast<std::size_t>(row.size()); ++k) {
      std::cout << row[k];
      if (k + 1 < static_cast<std::size_t>(row.size())) {
        std::cout << ", ";
      }
    }
    std::cout << "\n";
  }
}

}  // namespace

int main() {
  using index_t = int32_t;
  using MeshType = vulpes::geometry::Mesh2D<double, index_t>;

  // Hardcoded rectangular resolution: n x n cells
  const index_t n = 3;
  // select triangular or quadrilateral elements
  const bool is_triangular = true;

  // --- Build periodic mesh (returned CLOSED by default) ---
  MeshType mesh_closed =
      vulpes::geometry::mesh2d::rectangle_periodic<double, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, is_triangular);
  const auto mesh_open =
      vulpes::geometry::mesh2d::openPeriodicTopology(mesh_closed);

  const auto& md_closed = mesh_closed.getMetadata();
  const auto& md_open = mesh_open.getMetadata();
  const auto n_base = md_closed.ints.at("NumVertices").front();
  const auto n_ghost = md_closed.ints.at("NumPeriodicGhosts").front();

  std::cout << "Periodic mesh (closed): " << n_base << " base vertices, "
            << n_ghost << " ghosts, " << mesh_closed.getCellToVtxMap().size()
            << " cells\n";
  std::cout << "Periodic mesh (open): " << mesh_open.getVertexes().size()
            << " vertices, " << mesh_open.getCellToVtxMap().size()
            << " cells\n";

  // --- Open / close round-trip from factory output ---
  const auto mesh_closed_roundtrip =
      vulpes::geometry::mesh2d::closePeriodicTopology(mesh_open);

  const bool round_trip_ok =
      (md_closed.ints.at("MeshPeriodicTopologyClosed").front() == 1) &&
      (md_open.ints.at("MeshPeriodicTopologyClosed").front() == 0) &&
      (mesh_closed_roundtrip.getMetadata()
           .ints.at("MeshPeriodicTopologyClosed")
           .front() == 1) &&
      (mesh_closed_roundtrip.getVertexes().size() ==
       mesh_closed.getVertexes().size()) &&
      (mesh_closed_roundtrip.getCellToVtxMap().size() ==
       mesh_closed.getCellToVtxMap().size());

  std::cout << "\nRound-trip (closed -> open -> closed): "
            << (round_trip_ok ? "PASS" : "FAIL") << "\n";

  // --- Connectivity prints ---
  std::cout << "\n";
  printCellConnectivity(mesh_closed, "Closed mesh");
  std::cout << "\n";
  printCellConnectivity(mesh_open, "Open mesh");

  // --- Export ---
  const std::string output_dir = "/workspaces/vulpes/build/output_vtk/";
  std::filesystem::create_directories(output_dir);
  const std::string element_kind = is_triangular ? "tri" : "quad";
  const std::string base =
      output_dir + "rectangle_mesh_n" + std::to_string(n) + "_" + element_kind;

  // Export closed mesh; MeshExporter automatically reopens periodic meshes.
  vulpes::geometry::MeshExporter<MeshType>(mesh_closed).save(base + ".vtu");

  std::cout << "\nOutput: " << base << ".vtu\n";

  return 0;
}
