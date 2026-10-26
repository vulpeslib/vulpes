// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

#ifndef VULPES_GEOMETRY_AGGLOMERATION_GNN_GRAPH_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_GNN_GRAPH_HPP_

#include <torch/torch.h>

#include <algorithm>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/agglomeration/abs_agg_model.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief Graph wrapper with Torch tensors for features and edges.
 *
 * @details
 * Assumes SAGEConv-compatible dtypes (float32 features, int64 indices).
 * The topology is stored as a compressed sparse row map (CRS), and a
 * 2 x nnz @c edge_index tensor is built for Torch models.
 */
class GNNGraph {
 public:
  // SAGEconv models assume the following datatypes
  using float_t = float;
  using index_t = int64_t;
  static inline constexpr auto tensor_index_t = torch::kInt64;
  static inline constexpr auto tensor_float_t = torch::kFloat32;

  using IndVec = std::vector<index_t>;
  using IndMap = datastructure::CrsMap<index_t, index_t>;

  GNNGraph() = default;

  /**
   * @brief Construct from feature tensor and (typed) dual graph.
   *
   * Copies/casts the input CRS map to @c index_t and verifies basic
   * consistency, then builds the Torch @c edge_index tensor.
   *
   * @tparam IndexType  Integral type of the input map (e.g., int32_t/int64_t).
   * @param feature_tensor  Node features with shape [num_nodes, num_features]
   *                        and dtype @c tensor_float_t.
   * @param dual_map        Dual graph in CRS form (any integral IndexType).
   *
   * @pre feature_tensor.dtype() == tensor_float_t.
   * @pre feature_tensor.size(0) == dual_map.size() (nodes count).
   */
  template <typename IndexType>
  GNNGraph(
      const torch::Tensor& feature_tensor,
      const datastructure::CrsMap<IndexType, IndexType>& dual_map)
      : m_dual_map(internal::cast<index_t>(dual_map)),
        m_feature_tensor(feature_tensor),
        m_n_nodes(m_feature_tensor.size(0)) {
    assert(m_n_nodes == m_dual_map.size());
    assert(feature_tensor.dtype() == tensor_float_t);
    buildEdgeTensor();
  }

  /**
   * @brief Induced subgraph on a set of node indices.
   *
   * Builds a new @c GNNGraph containing only nodes in @p subset_idxs,
   * with features row-selected, edges filtered to pairs fully inside
   * the subset, and node ids reindexed densely from 0..m-1 (preserving
   * the order of @p subset_idxs).
   *
   * @param subset_idxs Node ids to keep (global indices).
   * @return A new @c GNNGraph restricted to the subset.
   */

  GNNGraph getSubGraph(const IndVec& subset_idxs);

  const auto& getFeatureTensor() const { return m_feature_tensor; }
  const auto& getEdgeIndexTensor() const { return m_edge_index; }
  const auto& getDualMap() const { return m_dual_map; }

 private:
  /**
   * @brief Build the Torch COO edge tensor from the CRS map.
   *
   * Produces a 2 x nnz @c int64 tensor listing directed edges (u,v).
   * Implementations typically expand the CSR rows and, if needed,
   * symmetrize the adjacency to match the GNN's expectations.
   */

  void buildEdgeTensor();

  IndMap m_dual_map;               ///< Dual-graph adjacency (CRS).
  torch::Tensor m_feature_tensor;  ///< Node features [N, F].
  index_t m_n_nodes = -1;          ///< Number of nodes.
  index_t m_n_features = -1;       ///< Number of features per node.
  torch::Tensor m_edge_index;      ///< Edge list [2, nnz] (COO, int64).

  std::vector<IndVec> m_connected_components;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_GNN_GRAPH_HPP_
