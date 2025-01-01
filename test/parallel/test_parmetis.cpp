// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#include <gtest/gtest.h>
#include <parmetis.h>

#include "vulpes/utils/mpi_wrappers.hpp"


TEST(Parmetis, Test) {
  std::cout << "hi" << std::endl;

  int rank = vulpes::mpi::MpiHandle::rank();
  int size = vulpes::mpi::MpiHandle::size();

  // Simple mesh example: each process has 1000 vertices
  idx_t nVertices = 1000;
  idx_t ncon = 1;  // Number of constraints

  // Setup graph data
  std::vector<idx_t> vtxdist((size + 1));
  for (int i = 0; i <= size; i++) {
    vtxdist[i] = i * nVertices;
  }

  // Create adjacency structure (simple 1D mesh)
  std::vector<idx_t> xadj(nVertices + 1);
  std::vector<idx_t> adjncy(nVertices * 2);

  for (idx_t i = 0; i < nVertices; i++) {
    xadj[i] = i * 2;
    adjncy[i * 2] = vtxdist[rank] + ((i + nVertices - 1) % nVertices);
    adjncy[i * 2 + 1] = vtxdist[rank] + ((i + 1) % nVertices);
  }
  xadj[nVertices] = nVertices * 2;

  // Vertex weights and sizes
  std::vector<idx_t> vwgt(nVertices * ncon, 1);
  std::vector<idx_t> part(nVertices);

  // ParMETIS parameters
  idx_t wgtflag = 0;
  idx_t numflag = 0;
  idx_t nparts = size;
  real_t ubvec = 1.05;
  idx_t options[3] = {1, 0, 15};
  idx_t edgecut;

  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  ParMETIS_V3_PartKway(vtxdist.data(), xadj.data(), adjncy.data(), vwgt.data(),
                       nullptr, &wgtflag, &numflag, &ncon, &nparts, nullptr,
                       &ubvec, options, &edgecut, part.data(), &comm);

  if (rank == 0) {
    std::cout << "Partitioning completed. Edge cuts: " << edgecut << std::endl;
  }
}