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

template <typename MeshType>
std::pair<MeshType, std::vector<typename MeshType::index_t>>
agglomerateWithParmetis(
    const MeshType& mesh, typename MeshType::index_t nparts) {
  using index_t = typename MeshType::index_t;
  using float_t = typename MeshType::float_t;
  const auto rank = mpi::rank();
  const auto size = mpi::size();

  auto dual = mesh.getDualMap();

  // how many vertices on each proc
  std::vector<index_t> vtxdist(size + 1);
  // crs map in Metis format
  std::vector<index_t> xadj;
  std::vector<index_t> adjncy;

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
  index_t ncon = 1;
  index_t wgtflag = 0;
  index_t numflag = 0;
  real_t ubvec = 1.05;
  const index_t random_seed = 0;
  index_t options[3] = {1, 0, random_seed};
  assert(ncon == 1);
  std::vector<real_t> tpwgts(ncon * nparts);
  for (int i = 0; i < nparts; ++i) {
    tpwgts[i] = 1. / static_cast<double>(nparts);
  }

  // result buffer
  std::vector<index_t> part(vtxdist[rank + 1] - vtxdist[rank]);

  std::cout << "Partition the graph;" << std::endl;
  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  index_t edgecut;
  ParMETIS_V3_PartKway(
      vtxdist.data(), xadj.data(), adjncy.data(), nullptr, nullptr, &wgtflag,
      &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &edgecut,
      part.data(), &comm);

  // Make connected-> if there are unconnected set of nodes in a partition
  // assign them a new partition

  // NOTE: TODO: the idea is good but I think this is the wrong place
  // where to put this code. In particular, it could be very general and
  // should be put in the agglomeration method to automatically create new
  // partitions. As of now, it is a duplicate with the very similar code in
  // k-means. Please, put one unique implementation in the mesh_base.hpp

  // We first create new_to_old datastructure
  std::vector<std::vector<index_t>> new_to_old(nparts);
  for (index_t i = 0; i < part.size(); i++) {
    new_to_old[part[i]].push_back(i);
  }

  std::vector<std::vector<index_t>> connected_comps;
  // NOTE: TODO: use an std::vector, the queue order is not needed
  std::queue<index_t> node_queue;
  std::vector<index_t> current_comp;
  std::vector<bool> visited(part.size(), false);

  for (index_t new_cid = 0; new_cid < nparts; new_cid++) {
    std::vector<index_t> old_cids(
        new_to_old[new_cid].begin(), new_to_old[new_cid].end());

    std::sort(old_cids.begin(), old_cids.end());

    for (auto cur_cid : old_cids) {
      if (!visited[cur_cid]) {
        visited[cur_cid] = true;
        node_queue.push(cur_cid);
        current_comp.push_back(cur_cid);

        while (!node_queue.empty()) {
          auto node = node_queue.front();
          node_queue.pop();

          for (index_t j = 0; j < dual[node].size(); j++) {
            auto next_node = dual[node][j];
            auto it =
                std::lower_bound(old_cids.begin(), old_cids.end(), next_node);
            if (!visited[next_node] &&
                (it != old_cids.end() && (*it == next_node))) {
              node_queue.push(next_node);
              visited[next_node] = true;
              current_comp.push_back(next_node);
            }
          }
        }
        connected_comps.push_back(current_comp);
        current_comp.clear();
      }
    }
  }

  // for all new groups
  std::vector<index_t> final_labels(part.size());

  for (index_t i = 0; i < connected_comps.size(); i++) {
    for (index_t j = 0; j < connected_comps[i].size(); j++) {
      final_labels[connected_comps[i][j]] = i;
    }
  }

  return {mesh.agglomerate(final_labels), final_labels};
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_METIS_AGG_HPP_
