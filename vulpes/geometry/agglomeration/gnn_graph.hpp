#ifndef VULPES_GEOMETRY_GNN_GRAPH_HPP_
#define VULPES_GEOMETRY_GNN_GRAPH_HPP_

#include <torch/torch.h>

#include <algorithm>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"

namespace vulpes {
namespace geometry {

// TODO: split into hpp and cpp

// NOTE:
// the basic idea of this class to encapsulate the graph as needed by a GNN is
// very good. Overall I am happy, however, it has some shortcomings: some from a
// software engineering point of view, some from implementation details. I took
// the liberty to change it a little bit to show what I mean. The
// implementations mistakes are the following (you will see also comments below)
//--------------------------------------------------------------------------------
// - do not use std::queue, for the depth-first search we need, it suffices an
//   std::vector, which is much faster
//-----------------------------------------------------------------------------------
// - cache computations: some methods made the same computations twice, without
//   caching the results if the user is not carefull
//-------------------------------------------------------------------------------------
// - avoid copies returned by getters. this is also connected with the point
//   above, but in general be careful in not returning copies (see the std pair
//   below)
// The mistakes for a software engineering point of view are the following:
// ------------------------------------------------
// - the constructor GNNGraph(const torch::Tensor& feat_tens, const
//   torch::Tensor& edge_ind) is basically a copy constructor, the edge indexes
//   should be computed by this class from the dual map
//-------------------------------------------------------
// - the dual map in crs format is a very usefull object, which is also rather
//   lightweight, always have an up to date copy available. it is also fast to
//   compute the subgraph in compressed format, avoid using the uncompressed
//   format if possible.
//-------------------------------------------------------------------------
// - it seems to me that the two versions of connectedComponents() are a bit
//   redundat. the latter is just a call to the former once the subgraph is
//   extracted

namespace internal {
template <typename Dst, typename Src>
auto cast(const datastructure::CrsMap<Src, Src>& map) {
  if constexpr (std::is_same_v<Dst, Src>) {
    return map;
  } else {
    using Vec = std::vector<Dst>;
    return datastructure::CrsMap<Dst, Dst>(
        Vec{map.data().begin(), map.data().end()},
        Vec{map.indices().begin(), map.indices().end()});
  }
}
}  // namespace internal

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
  IndMap buildSubDual(const IndVec& subset_idxs) const;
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
