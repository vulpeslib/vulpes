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
// periodic 2D meshes and exports a VTU for each mesh with per-cell fields:
//
//   global_id              global cell index (matches VTK cell index in
//   ParaView) local_id               local cell index on the owning rank
//   owning_rank            MPI rank that owns the cell
//   is_ghost_on_rank_R     1 if rank R holds this cell as a ghost, 0 otherwise
//
// Four correctness checks are performed for each mesh:
//
//   owned_sum     sum of owned cells across all ranks == global cell count
//   has_ghosts    every rank has at least one ghost cell (nranks > 1 only)
//   dual_intact   per-cell neighbour count in the parallel dual map matches
//                 the serial mesh — the critical check for periodic edges
//   sizes_match   numCells() == nLocEntity(2) + nGhostEntity(2) on every rank
//
// Run with:
//   mpirun -n 4 ./mesh_periodic_mpi

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace {

using real_t = double;
using index_t = int32_t;
using SerialMesh = vulpes::geometry::Mesh2D<real_t, index_t>;
using PMesh = vulpes::geometry::ParallelMesh<SerialMesh>;

// Run all four checks on an already-constructed parallel mesh and print
// a per-rank summary followed by a global check table. Exports a VTU of
// the full global mesh to output/periodic/<label>_partition.vtu with
// owning_rank, local_id, and global_id as cell data fields.
// Returns true (on rank 0) when every check passes; false otherwise.
bool runTest(PMesh& pmesh, const std::string& label) {
  const index_t local_owned = pmesh.nLocEntity(2);
  const index_t local_ghost = pmesh.nGhostEntity(2);
  const index_t local_total = pmesh.numCells();
  const index_t global_cells = pmesh.nEntity(2);

  // dual_intact — get serial neighbour counts from rank 0 and broadcast so
  // every rank can compare its local dual map against the ground truth.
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

  index_t min_neigh =
      (local_owned > 0) ? std::numeric_limits<index_t>::max() : 0;
  index_t max_neigh = 0;
  int dual_intact_local = 1;
  for (index_t cid = 0; cid < local_owned; ++cid) {
    const auto n_neigh = static_cast<index_t>(pmesh.getDualMap()[cid].size());
    const auto global_cid = pmesh.localToGlobal(2)[cid];
    min_neigh = std::min(min_neigh, n_neigh);
    max_neigh = std::max(max_neigh, n_neigh);
    if (n_neigh != static_cast<index_t>(serial_neigh_count[global_cid])) {
      dual_intact_local = 0;
    }
  }

  // sizes_match — local consistency between owned/ghost counts and numCells()
  const int sizes_match_local =
      (local_total == local_owned + local_ghost) ? 1 : 0;

  // Barrier-ordered per-rank output
  if (vulpes::mpi::root()) {
    std::cout << "\n--- " << label << " (global cells: " << global_cells
              << ") ---\n";
    std::cout << "  rank  owned  ghost  total  neigh[min..max]\n";
  }
  for (int r = 0; r < vulpes::mpi::size(); ++r) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (vulpes::mpi::rank() == r) {
      std::cout << "  " << r << "     " << local_owned << "      "
                << local_ghost << "      " << local_total << "      ["
                << min_neigh << ".." << max_neigh << "]\n"
                << std::flush;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // Global reductions (meaningful values only on rank 0)
  const int total_owned =
      vulpes::mpi::reduce(static_cast<int>(local_owned), MPI_SUM, 0);
  const int min_ghost =
      vulpes::mpi::reduce(static_cast<int>(local_ghost), MPI_MIN, 0);
  const int dual_intact_global =
      vulpes::mpi::reduce(dual_intact_local, MPI_LAND, 0);
  const int sizes_match_global =
      vulpes::mpi::reduce(sizes_match_local, MPI_LAND, 0);

  bool all_pass = false;
  if (vulpes::mpi::root()) {
    const bool owned_sum = (total_owned == static_cast<int>(global_cells));
    const bool has_ghosts = (vulpes::mpi::size() == 1) || (min_ghost > 0);
    const bool dual_intact = static_cast<bool>(dual_intact_global);
    const bool sizes_match = static_cast<bool>(sizes_match_global);

    std::cout << "  owned_sum    sum==" << global_cells << ": " << total_owned
              << "  " << (owned_sum ? "PASS" : "FAIL") << "\n";
    if (vulpes::mpi::size() == 1) {
      std::cout << "  has_ghosts   SKIP (single rank)\n";
    } else {
      std::cout << "  has_ghosts   min_ghost=" << min_ghost << "  "
                << (has_ghosts ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "  dual_intact  neigh count matches serial:  "
              << (dual_intact ? "PASS" : "FAIL") << "\n";
    std::cout << "  sizes_match  numCells()==owned+ghost:  "
              << (sizes_match ? "PASS" : "FAIL") << "\n";

    all_pass = owned_sum && has_ghosts && dual_intact && sizes_match;
    std::cout << "  => " << (all_pass ? "ALL PASS" : "SOME CHECKS FAILED")
              << "\n";
  }

  // --- VTU export ---
  // Each rank gathers its owned-cell mapping and ghost global IDs, sends
  // them to rank 0, which exports the full serial mesh with per-cell fields:
  //   global_id, local_id, owning_rank, is_ghost_on_rank_R (one per rank)
  {
    std::vector<int> gids(local_owned), lids(local_owned);
    for (index_t i = 0; i < local_owned; ++i) {
      gids[i] = static_cast<int>(pmesh.localToGlobal(2)[i]);
      lids[i] = static_cast<int>(i);
    }
    const index_t n_ghost = pmesh.nGhostEntity(2);
    std::vector<int> ghost_gids(n_ghost);
    for (index_t i = 0; i < n_ghost; ++i) {
      ghost_gids[i] = static_cast<int>(pmesh.localToGlobal(2)[local_owned + i]);
    }

    if (!vulpes::mpi::root()) {
      vulpes::mpi::send(gids, 0);
      vulpes::mpi::send(lids, 0);
      vulpes::mpi::send(ghost_gids, 0);
    } else {
      const index_t n_global = pmesh.nEntity(2);
      const int nranks = vulpes::mpi::size();
      std::vector<int> global_id(n_global, -1);
      std::vector<int> local_id(n_global, -1);
      std::vector<int> owning_rank(n_global, -1);
      std::vector<std::vector<int>> is_ghost(
          nranks, std::vector<int>(n_global, 0));

      // Fill from rank 0's owned and ghost cells
      for (index_t i = 0; i < local_owned; ++i) {
        global_id[gids[i]] = gids[i];
        local_id[gids[i]] = lids[i];
        owning_rank[gids[i]] = 0;
      }
      for (int gid : ghost_gids) {
        is_ghost[0][gid] = 1;
      }

      // Receive and fill from other ranks
      for (int r = 1; r < nranks; ++r) {
        std::vector<int> recv_gids, recv_lids, recv_ghost_gids;
        vulpes::mpi::recv(recv_gids, r);
        vulpes::mpi::recv(recv_lids, r);
        vulpes::mpi::recv(recv_ghost_gids, r);
        for (std::size_t k = 0; k < recv_gids.size(); ++k) {
          global_id[recv_gids[k]] = recv_gids[k];
          local_id[recv_gids[k]] = recv_lids[k];
          owning_rank[recv_gids[k]] = r;
        }
        for (int gid : recv_ghost_gids) {
          is_ghost[r][gid] = 1;
        }
      }

      std::string safe_label = label;
      std::replace(safe_label.begin(), safe_label.end(), ' ', '_');
      const std::string outdir = "output/periodic/";
      std::filesystem::create_directories(outdir);
      const std::string outfile = outdir + safe_label + "_n" +
                                  std::to_string(nranks) + "_partition.vtu";

      vulpes::geometry::MeshExporter<SerialMesh> exporter(pmesh.getRank0Mesh());
      exporter.attachCellData("global_id", global_id);
      exporter.attachCellData("local_id", local_id);
      exporter.attachCellData("owning_rank", owning_rank);
      for (int r = 0; r < nranks; ++r) {
        exporter.attachCellData(
            "is_ghost_on_rank_" + std::to_string(r), is_ghost[r]);
      }
      exporter.save(outfile);
      std::cout << "  Exported: " << outfile << "\n";
    }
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
    if (vulpes::mpi::root()) {
      overall_pass = overall_pass && ok;
    }
  }

  // Test 2: rectangle_periodic 4x4 triangles
  {
    constexpr index_t n = 4;
    PMesh pmesh([n]() {
      return vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, true);
    });
    const bool ok = runTest(pmesh, "rectangle_periodic 4x4 triangles");
    if (vulpes::mpi::root()) {
      overall_pass = overall_pass && ok;
    }
  }

  // Test 3: smallest voronoi periodic mesh (20 cells) — the mesh type used by
  // SWE
  {
    const std::string path = vulpes::getVulpesRoot() +
                             "/test/data/mesh/mesh_periodic_p0_voronoi.vtu";
    PMesh pmesh([&path]() {
      return vulpes::geometry::mesh2d::read<real_t, index_t>(path);
    });
    const bool ok = runTest(pmesh, "voronoi p0 periodic 20 cells");
    if (vulpes::mpi::root()) {
      overall_pass = overall_pass && ok;
    }
  }

  if (vulpes::mpi::root()) {
    std::cout << "\n=== SUMMARY: "
              << (overall_pass ? "ALL TESTS PASS" : "SOME TESTS FAILED")
              << " ===\n";
  }

  return 0;
}
