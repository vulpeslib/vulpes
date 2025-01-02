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

template <typename T>
std::ostream &operator<<(std::ostream &os, const std::vector<T> &v) {
  using namespace std;
  copy(v.begin(), v.end(), ostream_iterator<T>(os, ", "));
  os << "\n";
  return os;
}

TEST(Parmetis, Test) {
  std::cout << "Parmetis Test" << std::endl;

  int rank = vulpes::mpi::rank();
  int size = vulpes::mpi::size();

  // Simple mesh example: each process has 1000 vertices
  idx_t nVertices = 5;
  idx_t ncon = 1;  // Number of constraints

  // Setup graph data
  assert(size == 2);
  std::vector<idx_t> vtxdist = {0, 5, 10};

  // Create adjacency structure (simple 1D mesh)
  std::vector<idx_t> xadj = (rank == 0) ? std::vector<idx_t>{0, 1, 3, 5, 7, 9}
                                        : std::vector<idx_t>{0, 2, 4, 6, 8, 9};
  std::vector<idx_t> adjncy =
      (rank == 0) ? std::vector<idx_t>{2, 8, 3, 0, 4, 1, 5, 2, 6}
                  : std::vector<idx_t>{3, 7, 4, 8, 5, 9, 6, 1, 7};

  if (vulpes::mpi::root()) {
    std::vector<idx_t> adjncy_tmp;
    std::cout << "rank 0 | adjncy: " << adjncy << std::endl;
    for (int i = 1; i < size; ++i) {
      vulpes::mpi::recv(adjncy_tmp, i);
      std::cout << "rank " << i << " | adjncy: " << adjncy_tmp << std::endl;
    }
  } else {
    vulpes::mpi::send(adjncy, 0);
  }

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

  std::vector<real_t> tpwgts(nparts);
  for (int i = 0; i < size; ++i) {
    tpwgts[i] = 1. / nparts;
  }

  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  ParMETIS_V3_PartKway(vtxdist.data(), xadj.data(), adjncy.data(), nullptr,
                       nullptr, &wgtflag, &numflag, &ncon, &nparts,
                       tpwgts.data(), &ubvec, options, &edgecut, part.data(),
                       &comm);

  if (vulpes::mpi::root()) {
    std::cout << "Partitioning completed. Edge cuts: " << edgecut << std::endl;
    std::cout << "rank 0 | part: " << part << std::endl;
    for (int i = 1; i < size; ++i) {
      vulpes::mpi::recv(part, i);
      std::cout << "rank " << i << " | part: " << part << std::endl;
    }
  } else {
    vulpes::mpi::send(part, 0);
  }
}