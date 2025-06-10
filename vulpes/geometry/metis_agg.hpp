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

#ifndef VULPES_GEOMETRY_METIS_AGG_HPP_
#define VULPES_GEOMETRY_METIS_AGG_HPP_

#include <parmetis.h>

#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace geometry {

template <typename IndexType>
std::vector<::idx_t> agglomerateWithParmetis(
    datastructure::CrsMap<IndexType, IndexType>& dual, idx_t nparts) {
  const auto rank = mpi::rank();
  const auto size = mpi::size();
  // how many vertices on each proc
  std::vector<::idx_t> vtxdist(size + 1);
  // crs map in Metis format
  std::vector<::idx_t> xadj;
  std::vector<::idx_t> adjncy;

  if (rank == 0) {
    // how many vertices on each proc
    vtxdist[0] = 0;
    for (int i = 0; i < size; ++i) {
      vtxdist[i + 1] =
          vtxdist[i] + dual.size() / size + (i < (dual.size() % size));
    }
    assert(vtxdist.back() == dual.size());

    // build local crs map for others
    for (int p = 1; p < size; ++p) {
      xadj.resize(vtxdist[p + 1] - vtxdist[p] + 1);
      const std::size_t adjncy_size =
          dual.indices()[vtxdist[p + 1]] - dual.indices()[vtxdist[p]];
      const auto offset = dual.indices()[vtxdist[p]];
      for (std::size_t j = 0; j < xadj.size(); ++j) {
        xadj[j] = dual.indices()[j + vtxdist[p]] - offset;
      }
      mpi::send(xadj, p);
      mpi::send(adjncy_size, p);
      mpi::send(&dual.data()[offset], adjncy_size, p);
    }

    // build local crs map for self
    xadj.assign(
        dual.indices().begin(), dual.indices().begin() + vtxdist[1] + 1);
    adjncy.assign(
        dual.data().begin(), dual.data().begin() + dual.indices()[vtxdist[1]]);
  } else {
    mpi::recv(xadj, 0);
    adjncy.resize(mpi::recv<std::size_t>(0));
    mpi::recv(adjncy.data(), static_cast<int32_t>(adjncy.size()), 0);
  }
  mpi::bcast(vtxdist, 0);

  // ParMETIS parameters
  idx_t ncon = 1;
  idx_t wgtflag = 0;
  idx_t numflag = 0;
  real_t ubvec = 1.05;
  const idx_t random_seed = 0;
  idx_t options[3] = {1, 0, random_seed};
  assert(ncon == 1);
  std::vector<real_t> tpwgts(ncon * nparts);
  for (int i = 0; i < nparts; ++i) {
    tpwgts[i] = 1. / static_cast<double>(nparts);
  }

  // result buffer
  std::vector<idx_t> part(vtxdist[rank + 1] - vtxdist[rank]);

  std::cout << "Partition the graph;" << std::endl;
  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  idx_t edgecut;
  ParMETIS_V3_PartKway(
      vtxdist.data(), xadj.data(), adjncy.data(), nullptr, nullptr, &wgtflag,
      &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &edgecut,
      part.data(), &comm);
  return part;
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_METIS_AGG_HPP_
