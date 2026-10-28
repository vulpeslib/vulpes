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

#include "vulpes/geometry/agglomeration/gnn_graph.hpp"

namespace vulpes {
namespace geometry {

GNNGraph GNNGraph::getSubGraph(const IndVec& subset_idxs) {
  const index_t n_subset_idxs = subset_idxs.size();
  const auto subset_idxs_tensor = torch::from_blob(
      const_cast<index_t*>(subset_idxs.data()), {n_subset_idxs},
      tensor_index_t);

  return GNNGraph{
      m_feature_tensor.index_select(0, subset_idxs_tensor),
      internal::buildSubDual<index_t>(this->m_dual_map, subset_idxs)};
}

void GNNGraph::buildEdgeTensor() {
  const index_t n_edges = m_dual_map.data().size();
  m_edge_index = torch::empty({2, n_edges}, tensor_index_t);
  using ViewType = Eigen::Matrix<index_t, 2, -1, Eigen::RowMajor>;
  Eigen::Map<ViewType> edge_index_view(
      m_edge_index.data_ptr<index_t>(), 2, n_edges);
  index_t edge_id = 0;
  for (index_t cid = 0; cid < m_dual_map.size(); ++cid) {
    for (const auto neigh_cid : m_dual_map[cid]) {
      edge_index_view(0, edge_id) = cid;
      edge_index_view(1, edge_id) = neigh_cid;
      edge_id++;
    }
  }
}

}  // namespace geometry
}  // namespace vulpes
