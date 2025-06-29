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
// - do not use std::queue, for the depth-first search we need, it suffices an
//   std::vector, which is much faster
// - cache computations: some methods made the same computations twice, without
//   caching the results if the user is not carefull
// - avoid copies returned by getters. this is also connected with the point
//   above, but in general be careful in not returning copies (see the std pair
//   below)
// The mistakes for a software engineering point of view are the following:
// - the constructor GNNGraph(const torch::Tensor& feat_tens, const
//   torch::Tensor& edge_ind) is basically a copy constructor, the edge indexes
//   should be computed by this class from the dual map
// - the dual map in crs format is a very usefull object, which is also rather
//   lightweight, always have an up to date copy available. it is also fast to
//   compute the subgraph in compressed format, avoid using the uncompressed
//   format if possible.
// - it seems to me that the two versions of connectedComponents() are a bit
//   redundat. the latter is just a call to the former once the subgraph is
//   extracted

namespace internal {
template <typename Dts, typename Src>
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
  // NOTE: the map should be stored in compressed format
  using IndMap = datastructure::CrsMap<index_t, index_t>;

  // NOTE: use `default` for the default constructor
  GNNGraph() = default;

  // NOTE: this is pratically a copy constructor, I think it is redundant
  //       it is better to create this class from a dual graph
  // GNNGraph(const torch::Tensor& feat_tens, const torch::Tensor& edge_ind)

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

  GNNGraph getSubGraph(const IndVec& subset_idxs) {
    // NOTE: avoid memory copy
    const index_t n_subset_idxs = subset_idxs.size();
    const auto subset_idxs_tensor = torch::from_blob(
        const_cast<index_t*>(subset_idxs.data()), {n_subset_idxs},
        tensor_index_t);

    return GNNGraph{
        m_feature_tensor.index_select(0, subset_idxs_tensor),
        buildSubDual(subset_idxs)};
  }

  const auto& getFeatureTensor() const { return m_feature_tensor; }
  const auto& getEdgeIndexTensor() const { return m_edge_index; }
  const auto& getDualMap() const { return m_dual_map; }

  // NOTE: this getter forces returns of copy, which is wastefull
  // std::pair<torch::Tensor, torch::Tensor> getData() const

  // NOTE: this method is not stictly needed, use the `connectedComponents()`
  // method after extracting the subgraph std::vector<IndVec>
  // connectedComponents(const IndVec& subset)

  // NOTE: cache computations
  const std::vector<IndVec>& connectedComponents() {
    if (!m_connected_components.empty()) {
      return m_connected_components;
    }

    IndVec current_comp;
    std::vector<bool> is_node_visited(m_n_nodes, false);
    assert(m_n_nodes == m_dual_map.size());

    // NOTE: a vector is more efficient, we do not really need a queue
    std::vector<index_t> node_queue;

    for (index_t i = 0; i < m_dual_map.size(); i++) {
      if (!is_node_visited[i]) {
        node_queue.push_back(i);
        is_node_visited[i] = true;
        current_comp.push_back(i);

        while (!node_queue.empty()) {
          auto node = node_queue.back();
          node_queue.resize(node_queue.size() - 1);
          for (auto next_node : m_dual_map[node]) {
            if (!is_node_visited[next_node]) {
              node_queue.push_back(next_node);
              is_node_visited[next_node] = true;
              current_comp.push_back(next_node);
            }
          }
        }
        m_connected_components.push_back(current_comp);
        current_comp.clear();
      }
    }

    return m_connected_components;
  };

 private:
  IndMap buildSubDual(const IndVec& subset_idxs) const {
    // sort subset_idxs
    IndVec tmp;
    const IndVec* subset_idxs_sorted = &subset_idxs;
    if (!std::is_sorted(subset_idxs.begin(), subset_idxs.end())) {
      tmp = subset_idxs;
      std::sort(tmp.begin(), tmp.end());
      subset_idxs_sorted = &tmp;
    }

    // compute the old to new cell id map
    IndVec old_to_new(m_n_nodes, -1);
    const index_t n_subset_idxs = subset_idxs.size();
    for (index_t new_id = 0; new_id < n_subset_idxs; ++new_id) {
      old_to_new[(*subset_idxs_sorted)[new_id]] = new_id;
    }

    // extract the dual map of the subset directly in compressed form!
    IndMap sub_dual_map;
    sub_dual_map.data().resize(0);
    sub_dual_map.indices().resize(0);
    sub_dual_map.indices().push_back(0);
    for (index_t ncid = 0; ncid < n_subset_idxs; ++ncid) {
      const auto ocid = (*subset_idxs_sorted)[ncid];
      for (const auto neigh_ocid : m_dual_map[ocid]) {
        const auto it = std::lower_bound(
            (*subset_idxs_sorted).begin(), (*subset_idxs_sorted).end(),
            neigh_ocid);
        if (it != (*subset_idxs_sorted).end()) {
          sub_dual_map.data().push_back(old_to_new[neigh_ocid]);
        }
      }
      sub_dual_map.indices().push_back(sub_dual_map.data().size());
    }
  };

  void buildEdgeTensor() {
    const index_t n_edges = m_dual_map.data().size();
    m_edge_index = torch::empty({2, n_edges}, tensor_index_t);
    using ViewType = Eigen::Matrix<float_t, 2, -1, Eigen::RowMajor>;
    Eigen::Map<ViewType> edge_index_view(
        m_edge_index.data_ptr<float_t>(), 2, n_edges);
    index_t edge_id = 0;
    for (index_t cid = 0; cid < m_dual_map.size(); ++cid) {
      for (const auto neigh_cid : m_dual_map[cid]) {
        edge_index_view(0, edge_id) = cid;
        edge_index_view(1, edge_id) = neigh_cid;
        edge_id++;
      }
    }
  }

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
