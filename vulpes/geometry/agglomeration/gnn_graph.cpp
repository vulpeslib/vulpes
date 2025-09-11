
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
