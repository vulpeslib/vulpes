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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/geometry/agglomeration/parmetis_agglomeration.hpp"

#include <iostream>
#include <string>
#include <vector>

#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
typename ParmetisAgglomeration<MeshType>::IndVec
ParmetisAgglomeration<MeshType>::splitSubsetKWay(
    const MeshType&, std::size_t k, const IndVec& subset) {
  const auto rank = mpi::rank();
  const auto size = mpi::size();

  using index_t = SCOTCH_Num;
  using real_t = float;

  const MapType dual_map = internal::buildSubDual(this->m_dual_map, subset);

  index_t nparts = k;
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
          vtxdist[i] + dual_map.size() / size + (i < (dual_map.size() % size));
    }
    assert(vtxdist.back() == dual_map.size());

    // build local crs map for others
    for (int p = 1; p < size; ++p) {
      xadj.resize(vtxdist[p + 1] - vtxdist[p] + 1);
      const std::size_t adjncy_size =
          dual_map.indices()[vtxdist[p + 1]] - dual_map.indices()[vtxdist[p]];
      const auto offset = dual_map.indices()[vtxdist[p]];
      for (std::size_t j = 0; j < xadj.size(); ++j) {
        xadj[j] = dual_map.indices()[j + vtxdist[p]] - offset;
      }
      mpi::send(xadj, p);
      mpi::send(adjncy_size, p);
      mpi::send(&dual_map.data()[offset], adjncy_size, p);
    }

    // build local crs map for self
    xadj.assign(
        dual_map.indices().begin(),
        dual_map.indices().begin() + vtxdist[1] + 1);
    adjncy.assign(
        dual_map.data().begin(),
        dual_map.data().begin() + dual_map.indices()[vtxdist[1]]);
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
  std::vector<real_t> tpwgts(ncon * k);
  for (std::size_t i = 0; i < tpwgts.size(); ++i) {
    tpwgts[i] = 1. / static_cast<double>(k);
  }

  // result buffer
  std::vector<index_t> part(vtxdist[rank + 1] - vtxdist[rank]);

  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  index_t edgecut;
  ParMETIS_V3_PartKway(
      vtxdist.data(), xadj.data(), adjncy.data(), nullptr, nullptr, &wgtflag,
      &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &edgecut,
      part.data(), &comm);

  return {part.begin(), part.end()};
}

template <typename MeshType>
typename ParmetisAgglomeration<MeshType>::IndVec
ParmetisAgglomeration<MeshType>::bisectSubGraph(
    const MeshType& mesh, const IndVec& subgraph) {
  return splitSubsetKWay(mesh, 2, subgraph);
}

template <typename MeshType>
std::vector<MeshType> ParmetisAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh,
    MethodType method_type,
    ParamType params,
    bool return_hierarchy,
    const std::string& segregated_tag,
    const IndVec& subset) {
  //-------------------
  // Set up
  //------------------------
  this->m_dual_map = internal::cast<ClassIndexType>(mesh.getDualMap());

  //-------------------
  // Method call
  //------------------------
  Profiler::start("agg::invokeMethod");
  const auto labels_hierarchy =
      this->invokeMethod(mesh, method_type, params, segregated_tag, subset);
  Profiler::stop("agg::invokeMethod");
  std::vector<MeshType> meshes;
  const auto start_label = return_hierarchy ? 0 : labels_hierarchy.size() - 1;
  for (std::size_t i = start_label; i < labels_hierarchy.size(); ++i) {
    const std::vector<MeshIndexType> labels_t(
        labels_hierarchy[i].begin(), labels_hierarchy[i].end());
    meshes.push_back(mesh.agglomerate(labels_t));
  }
  return meshes;
}

template <typename MeshType>
void ParmetisAgglomeration<MeshType>::directKWay(
    const MeshType& mesh,
    std::size_t n_groups,
    IndexTrackerType& indicator,
    const std::vector<bool>& agglomerate) {
  assert(
      static_cast<std::size_t>(*std::max_element(
          indicator.getValues().begin(), indicator.getValues().end())) <
      agglomerate.size());

  const ClassIndexType n_starting_cls = agglomerate.size();
  ClassIndexType max_id = agglomerate.size();
  // apply k way to each initial class present in indicator
  for (ClassIndexType cl_id = 0; cl_id < n_starting_cls; ++cl_id) {
    if (!agglomerate[cl_id]) {
      continue;
    }
    const auto subset_ids = indicator.indicesOf(cl_id);
    auto labels = splitSubsetKWay(mesh, n_groups, subset_ids);
    const auto n_groups_real = internal::removeEmptySets(labels);
    // update indicator, map local id to global id
    std::vector<ClassIndexType> sub_classes = {cl_id};
    for (ClassIndexType i = 1; i < n_groups_real; ++i) {
      sub_classes.push_back(max_id++);
    }
    for (size_t i = 0; i < labels.size(); ++i) {
      indicator[subset_ids[i]] = sub_classes[labels[i]];
    }

    // check created agglomeration class is connected
    for (auto sub_cl : sub_classes) {
      const auto cl = indicator.indicesOf(sub_cl);
      const auto max_id_old = max_id;
      this->connectedComponents(cl, indicator, max_id);
      if (max_id > max_id_old) {
        std::cout << "WARNING: parmetis created non connected components. "
                     "Probably the number of classes you asked for is too "
                     "large. As a rule of thumb the number of agglomerates "
                     "should be lower than 1/10 of the total cells."
                  << std::endl;
      }
    }
  }
}

template class ParmetisAgglomeration<Mesh2D<double, int32_t>>;
template class ParmetisAgglomeration<Mesh3D<double, int32_t>>;

}  // namespace geometry
}  // namespace vulpes
