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

// Diagnostic MPI program: verifies that ParallelMesh correctly distributes
// periodic 2D meshes. Three checks are performed for each mesh:
//
//   C1  sum of owned cells across all ranks == global cell count
//   C2  every rank has ghost cells (meaningful only for nranks > 1)
//   C3  per-cell neighbour count in the parallel dual map matches the serial mesh
//   C4  numCells() == nLocEntity(2) + nGhostEntity(2) on every rank
//
// C3 is the critical check: a failing C3 means periodic cross-boundary
// neighbour connections are being lost during the parallel decomposition.
//
// Run with:
//   mpirun -n 4 ./mesh_periodic_mpi

#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace {

using real_t = double;
using index_t = int32_t;
using SerialMesh = vulpes::geometry::Mesh2D<real_t, index_t>;
using PMesh = vulpes::geometry::ParallelMesh<SerialMesh>;

// Run all four checks on an already-constructed parallel mesh and print
// a per-rank summary followed by a global check table.
// Returns true (on rank 0) when every check passes; false otherwise.
bool runTest(PMesh& pmesh, const std::string& label) {
  const index_t local_owned = pmesh.nLocEntity(2);
  const index_t local_ghost = pmesh.nGhostEntity(2);
  const index_t local_total = pmesh.numCells();
  const index_t global_cells = pmesh.nEntity(2);

  // C3 — get serial neighbour counts from rank 0 and broadcast to all
  std::vector<int> serial_neigh_count;
  if (vulpes::mpi::root()) {
    const auto& serial = pmesh.getRank0Mesh();
    serial_neigh_count.resize(serial.numCells());
    for (index_t cid = 0; cid < serial.numCells(); ++cid) {
      serial_neigh_count[cid] =
          static_cast<int>(serial.getDualMap()[cid].size());
    }
  }
  vulpes::mpi::bcast(serial_neigh_count, 0);

  // Per-owned-cell check
  index_t min_neigh = (local_owned > 0) ? std::numeric_limits<index_t>::max() : 0;
  index_t max_neigh = 0;
  int c3_local = 1;
  for (index_t cid = 0; cid < local_owned; ++cid) {
    const auto n_neigh = static_cast<index_t>(pmesh.getDualMap()[cid].size());
    const auto global_cid = pmesh.localToGlobal(2)[cid];
    min_neigh = std::min(min_neigh, n_neigh);
    max_neigh = std::max(max_neigh, n_neigh);
    if (n_neigh != static_cast<index_t>(serial_neigh_count[global_cid])) {
      c3_local = 0;
    }
  }

  // C4 local consistency
  const int c4_local = (local_total == local_owned + local_ghost) ? 1 : 0;

  // Barrier-ordered per-rank output
  if (vulpes::mpi::root()) {
    std::cout << "\n--- " << label << " (global cells: " << global_cells
              << ") ---\n";
    std::cout << "  rank  owned  ghost  total  neigh[min..max]\n";
  }
  for (int r = 0; r < vulpes::mpi::size(); ++r) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (vulpes::mpi::rank() == r) {
      std::cout << "  " << r << "     " << local_owned << "      " << local_ghost
                << "      " << local_total << "      [" << min_neigh << ".."
                << max_neigh << "]\n"
                << std::flush;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Global reductions (meaningful values only on rank 0)
  const int total_owned =
      vulpes::mpi::reduce(static_cast<int>(local_owned), MPI_SUM, 0);
  const int min_ghost =
      vulpes::mpi::reduce(static_cast<int>(local_ghost), MPI_MIN, 0);
  const int c3_global = vulpes::mpi::reduce(c3_local, MPI_LAND, 0);
  const int c4_global = vulpes::mpi::reduce(c4_local, MPI_LAND, 0);

  bool all_pass = false;
  if (vulpes::mpi::root()) {
    const bool c1 = (total_owned == static_cast<int>(global_cells));
    const bool c2 = (vulpes::mpi::size() == 1) || (min_ghost > 0);
    const bool c3 = static_cast<bool>(c3_global);
    const bool c4 = static_cast<bool>(c4_global);

    std::cout << "  C1 sum_owned==" << global_cells << ":  " << total_owned
              << "  " << (c1 ? "PASS" : "FAIL") << "\n";
    if (vulpes::mpi::size() == 1) {
      std::cout << "  C2 ghost>0 on all ranks:  SKIP (single rank)\n";
    } else {
      std::cout << "  C2 ghost>0 on all ranks:  min_ghost=" << min_ghost << "  "
                << (c2 ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "  C3 neigh count matches serial:  " << (c3 ? "PASS" : "FAIL")
              << "\n";
    std::cout << "  C4 numCells()==owned+ghost:  " << (c4 ? "PASS" : "FAIL")
              << "\n";

    all_pass = c1 && c2 && c3 && c4;
    std::cout << "  => " << (all_pass ? "ALL PASS" : "SOME CHECKS FAILED")
              << "\n";
  }
  return all_pass;
}

}  // namespace

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(argc, argv);

  if (vulpes::mpi::root()) {
    std::cout << "=== ParallelMesh periodic-mesh correctness test ===\n";
    std::cout << "Ranks: " << vulpes::mpi::size() << "\n";
  }

  bool overall_pass = true;

  // Test 1: rectangle_periodic 4x4 quads
  {
    constexpr index_t n = 4;
    PMesh pmesh([n]() {
      return vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, false);
    });
    const bool ok = runTest(pmesh, "rectangle_periodic 4x4 quads");
    if (vulpes::mpi::root()) overall_pass = overall_pass && ok;
  }

  // Test 2: rectangle_periodic 4x4 triangles
  {
    constexpr index_t n = 4;
    PMesh pmesh([n]() {
      return vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, true);
    });
    const bool ok = runTest(pmesh, "rectangle_periodic 4x4 triangles");
    if (vulpes::mpi::root()) overall_pass = overall_pass && ok;
  }

  // Test 3: smallest voronoi periodic mesh (20 cells) — the mesh type used by SWE
  {
    const std::string path =
        vulpes::getVulpesRoot() + "/test/data/mesh/mesh_periodic_p0_voronoi.vtu";
    PMesh pmesh([&path]() {
      return vulpes::geometry::mesh2d::read<real_t, index_t>(path);
    });
    const bool ok = runTest(pmesh, "voronoi p0 periodic (20 cells)");
    if (vulpes::mpi::root()) overall_pass = overall_pass && ok;
  }

  if (vulpes::mpi::root()) {
    std::cout << "\n=== SUMMARY: "
              << (overall_pass ? "ALL TESTS PASS" : "SOME TESTS FAILED")
              << " ===\n";
  }

  return 0;
}
