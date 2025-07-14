
#include "vulpes/geometry/agglomeration/gnn_graph.hpp"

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

GNNGraph GNNGraph::getSubGraph(const IndVec& subset_idxs) {
  // NOTE: avoid memory copy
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
