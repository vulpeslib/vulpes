#ifndef VULPES_GEOMETRY_GNN_GRAPH_HPP_
#define VULPES_GEOMETRY_GNN_GRAPH_HPP_

#include <torch/torch.h>

#include <algorithm>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/agglomeration/abs_agg_model.hpp"

namespace vulpes {
namespace geometry {

class GNNGraph {
 public:
  // SAGEconv models assume the following datatypes
  using float_t = float;
  using index_t = int64_t;
  static inline constexpr auto tensor_index_t = torch::kInt64;
  static inline constexpr auto tensor_float_t = torch::kFloat32;

  using IndVec = std::vector<index_t>;
  //------------------------------------------------
  // NOTE: the map should be stored in compressed format
  using IndMap = datastructure::CrsMap<index_t, index_t>;
  //-----------------------------------------------
  // NOTE: use `default` for the default constructor
  GNNGraph() = default;

  // NOTE: this is pratically a copy constructor, I think it is redundant
  //       it is better to create this class from a dual graph
  // GNNGraph(const torch::Tensor& feat_tens, const torch::Tensor& edge_ind)

  // Do i have to bring this template alsso in cpp?
  template <typename IndexType>
  GNNGraph(
      const torch::Tensor& feature_tensor,
      const datastructure::CrsMap<IndexType, IndexType>& dual_map)
      : m_feature_tensor(feature_tensor),
        m_n_nodes(m_feature_tensor.size(0)),
        m_dual_map(internal::cast<index_t>(dual_map)) {
    assert(m_n_nodes == m_dual_map.size());
    assert(feature_tensor.dtype() == tensor_float_t);
    buildEdgeTensor();
  }

  GNNGraph getSubGraph(const IndVec& subset_idxs);

  const auto& getFeatureTensor() const { return m_feature_tensor; }
  const auto& getEdgeIndexTensor() const { return m_edge_index; }
  const auto& getDualMap() const { return m_dual_map; }

 private:
  void buildEdgeTensor();

  IndMap m_dual_map;
  torch::Tensor m_feature_tensor;
  index_t m_n_nodes;
  index_t m_n_features;
  torch::Tensor m_edge_index;

  std::vector<IndVec> m_connected_components;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_GNN_GRAPH_HPP_
