#ifndef VULPES_GEOMETRY_GNN_GRAPH_HPP_
#define VULPES_GEOMETRY_GNN_GRAPH_HPP_

#include <torch/torch.h>

#include <algorithm>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"

class GNNGraph {
 public:
  // SAGEconv models assume the following datatypes
  using float_t = float;
  using index_t = int64_t;

  using IndVec = std::vector<index_t>;
  using IndMap = vulpes::datastructure::CrsMapUncompressed<index_t, 10>;

  GNNGraph() {};

  GNNGraph(const torch::Tensor& feat_tens, const torch::Tensor& edge_ind)
      : m_feature_tensor(feat_tens),
        m_n_nodes(m_feature_tensor.size(0)),
        m_edge_index(edge_ind) {};

  GNNGraph getSubGraph(const IndVec& subset) {
    IndVec old_to_new(m_n_nodes, -1);
    index_t next_label = 0;

    for (auto elem : subset) {
      old_to_new[elem] = next_label;
      next_label++;
    }

    //-------------------------------------
    // Sub Feature tensor extraction
    //-------------------------------------
    auto indices =
        torch::tensor(subset, torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor sub_tensor = m_feature_tensor.index_select(0, indices);

    //----------------------------
    // Sub edge_index extraction
    //------------------------------

    torch::Tensor sub_edge_index = torch::empty(
        {2, m_edge_index.size(1)}, torch::TensorOptions().dtype(torch::kInt64));
    index_t next_sub_edge = 0;

    std::set<index_t> subset_s(subset.begin(), subset.end());

    for (index_t i = 0; i < m_edge_index.size(1); i++) {
      if (subset_s.contains(m_edge_index.index({0, i}).item<index_t>())) {
        if (subset_s.contains(m_edge_index.index({1, i}).item<index_t>())) {
          sub_edge_index.index({0, next_sub_edge}) =
              old_to_new[m_edge_index.index({0, i}).item<index_t>()];
          sub_edge_index.index({1, next_sub_edge}) =
              old_to_new[m_edge_index.index({1, i}).item<index_t>()];
          next_sub_edge++;
        }
      }
    }

    torch::Tensor inds = torch::arange(
        0, next_sub_edge, torch::TensorOptions().dtype(torch::kInt64));
    sub_edge_index = sub_edge_index.index({"...", inds});

    IndVec new_to_old;
    for (int i = 0; i < subset.size(); i++) {
      new_to_old.push_back(subset[i]);
    }

    return {sub_tensor, sub_edge_index};
  }

  std::pair<torch::Tensor, torch::Tensor> getData() const {
    return {m_feature_tensor, m_edge_index};
  }

  std::vector<IndVec> connectedComponents(const IndVec& subset) {
    // std::cout << "Before subgraph" << std::endl;
    auto sub_graph = getSubGraph(subset);
    // std::cout << "After subgraph" << std::endl;

    auto [x, e] = sub_graph.getData();

    // std::cout << "x\n" << x << std::endl;
    // std::cout << "ed\n" << e << std::endl;

    // std::cout << "A1" << std::endl;
    auto new_ind_comps = sub_graph.connectedComponents();
    index_t curr_comp = 0;

    // std::cout << "A2" << std::endl;
    std::vector<IndVec> old_ind_comps(new_ind_comps.size());

    for (auto& vec : new_ind_comps) {
      for (auto& new_ind : vec) {
        old_ind_comps[curr_comp].push_back(subset[new_ind]);
      }
      curr_comp++;
    }
    return old_ind_comps;
  }

  std::vector<IndVec> connectedComponents() {
    std::vector<IndVec> comps;
    IndVec current_comp;
    std::vector<bool> is_node_visited(m_n_nodes, false);

    buildDual();

    assert(m_n_nodes == m_dual_map.size());

    std::queue<index_t> node_queue;

    for (int32_t i = 0; i < m_dual_map.size(); i++) {
      if (!is_node_visited[i]) {
        node_queue.push(i);
        is_node_visited[i] = true;
        current_comp.push_back(i);

        while (!node_queue.empty()) {
          auto node = node_queue.front();
          node_queue.pop();

          for (int j = 0; j < m_dual_map[node].size(); j++) {
            auto next_node = m_dual_map[node][j];

            if (!is_node_visited[next_node]) {
              node_queue.push(next_node);
              is_node_visited[next_node] = true;
              current_comp.push_back(next_node);
            }
          }
        }
        comps.push_back(current_comp);
        current_comp.clear();
      }
    }

    return comps;
  };

  void buildDual() {

    m_dual_map = IndMap();  // We need an erase() method;
    m_dual_map.resize(m_n_nodes);
    for (int j = 0; j < m_edge_index.size(1); j++) {
      m_dual_map.getRow(m_edge_index.index({0, j}).item<index_t>())
          .push_back(m_edge_index.index({1, j}).item<index_t>());
    }
  };

 private:
  IndMap m_dual_map;
  torch::Tensor m_feature_tensor;
  index_t m_n_nodes;
  index_t m_n_features;
  torch::Tensor m_edge_index;
};

#endif  // VULPES_GEOMETRY_GNN_GRAPH_HPP_
