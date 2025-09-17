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

#include "vulpes/geometry/agglomeration/kmeans_agglomeration.hpp"

#include <iostream>
#include <string>
#include <vector>

#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/utils/eigen.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
std::vector<MeshType> KMeansAgglomeration<MeshType>::agglomerate(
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

  std::vector<CellType> cell_v;
  MeshIndexType n_cells = mesh.numCells();

  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }
  m_barycenters_mat.resize(dim, n_cells);

  for (size_t i = 0; i < n_cells; i++) {
    m_barycenters_mat.col(i) =
        cell_v[i].barycenter().template cast<ClassFloatType>();
  }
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
};

template <typename MeshType>
typename KMeansAgglomeration<MeshType>::IndVec
KMeansAgglomeration<MeshType>::bisectSubGraph(
    const MeshType& mesh, const IndVec& subgraph) {
  return splitSubsetKWay(mesh, 2, subgraph);
}

template <typename MeshType>
typename KMeansAgglomeration<MeshType>::IndVec
KMeansAgglomeration<MeshType>::splitSubsetKWay(
    const MeshType& mesh, std::size_t k, const IndVec& subset) {
  const MatType barycenters =
      m_barycenters_mat(Eigen::placeholders::all, subset);

  std::vector<size_t> labels;
  if (m_alg_t == KMeansAlgType::Parallel) {
    ParallelKMeansElkan<ClassFloatType, dim> kmeans(
        barycenters, k, m_max_iter, m_tol, m_seed);
    kmeans.fit();
    labels = kmeans.getGlobalLabels();
  } else if (m_alg_t == KMeansAlgType::Base) {
    KMeansNaive<ClassFloatType, dim> kmeans_naive(
        EigenVulpes::toConstMap(barycenters), k, m_max_iter, m_tol, m_seed);
    kmeans_naive.fit();
    labels = kmeans_naive.getLabels();
  } else {
    std::cout << "ERROR: unknown KMeaks type" << std::endl;
  }

  return {labels.begin(), labels.end()};
}

template <typename MeshType>
void KMeansAgglomeration<MeshType>::directKWay(
    const MeshType& mesh,
    std::size_t n_groups,
    IndexTrackerType& indicator,
    const std::vector<bool>& agglomerate) {
  assert(
      *std::max_element(
          indicator.getValues().begin(), indicator.getValues().end()) ==
      agglomerate.size() - 1);

  const ClassIndexType n_starting_cls = agglomerate.size();
  ClassIndexType max_id = agglomerate.size();
  // apply k way to each initial class present in indicator
  for (ClassIndexType cl_id = 0; cl_id < n_starting_cls; ++cl_id) {
    const auto subset_ids = indicator.indicesOf(cl_id);
    auto labels = splitSubsetKWay(mesh, n_groups, subset_ids);
    const auto n_groups_real = internal::removeEmptySets(labels);
    // update indicator, map local id to global id
    std::vector<ClassIndexType> sub_classes = {indicator[subset_ids[0]]};
    for (ClassIndexType i = 1; i < n_groups_real; ++i) {
      sub_classes.push_back(max_id++);
    }
    for (size_t i = 0; i < labels.size(); ++i) {
      indicator[subset_ids[i]] = sub_classes[labels[i]];
    }
    // check created agglomeration class is connected
    for (auto sub_cl : sub_classes) {
      const auto cl = indicator.indicesOf(sub_cl);
      this->connectedComponents(cl, indicator, max_id);
    }
  }
}

template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
// template class KMeansAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
