// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <mpi.h>

#include <fstream>
#include <iostream>
#include <vector>

#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/profiler.hpp"

int main(int argc, char** argv) {
  vulpes::mpi::MpiHandle::init(argc, argv);
  const int rank = vulpes::mpi::rank();
  const int size = vulpes::mpi::size();

  // Example: profile an MPI broadcast + local compute on each rank
  Profiler::startInterval("allocate");
  std::vector<uint8_t> data(10000000);
  Profiler::stopInterval("allocate");

  Profiler::startInterval("broadcast");
  vulpes::mpi::bcast(data, 0);
  Profiler::stopInterval("broadcast");

  // Some dummy work: e.g. sleep proportional to rank
  Profiler::startInterval("work");
  for (volatile int i = 0; i < 10000000 * (rank + 1); ++i) {
    // busy‐wait
  }
  Profiler::stopInterval("work");

  // Optionally, synchronize so all ranks finish before dumping
  Profiler::startInterval("barrier");
  MPI_Barrier(MPI_COMM_WORLD);
  Profiler::stopInterval("barrier");

  // Dump JSON stats
  auto j = Profiler::dumpJson();

  // Create a per‐rank filename
  std::ostringstream fname;
  fname << "profile_rank_" << rank << ".json";

  std::ofstream ofs(fname.str());
  if (!ofs) {
    std::cerr << "Rank " << rank << ": failed to open " << fname.str() << "\n";
  } else {
    ofs << j.dump(2) << std::endl;
    std::cout << "Rank " << rank << ": wrote profiling data to " << fname.str()
              << "\n";
  }

  return 0;
}
