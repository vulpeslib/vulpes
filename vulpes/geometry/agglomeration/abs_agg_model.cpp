#include "abs_agg_model.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::bisectNRef(
    const index_t n_ref,
    const AbstractAgglomerationModel::MapType& dual_map,
    std::vector<AbstractAgglomerationModel::IndVec> subset) {
  //------------------------------------
  // New label computation
  //----------------------------------

  assert(n_ref > 0);

  index_t n_cells = dual_map.size();

  if (subset.empty()) {
    std::vector<index_t> all_inds(n_cells);
    for (index_t i = 0; i < n_cells; i++) {
      all_inds[i] = i;
    }
    subset.push_back(all_inds);
  }

  std::vector<IndVec> new_classes;
  for (auto& part : subset) {
    auto part_new_classes = bisectNRefRecursive(n_ref, dual_map, part);
    new_classes.insert(
        new_classes.end(), part_new_classes.begin(), part_new_classes.end());
  }

  //---------------------------
  // Agglomeration step
  //------------------------------
  // If one or more subsets is specified the bisection process is applied only
  // on those elements The remaining one from the mess will be left unchanged
  // The final label vector will be agglomerated labels + unchaged labels

  std::vector<index_t> old_to_new_cell(n_cells);
  std::set<index_t> used_indices;
  index_t new_label = 0;

  for (index_t i = 0; i < new_classes.size(); i++) {
    for (index_t j = 0; j < new_classes[i].size(); j++) {
      old_to_new_cell[new_classes[i][j]] = new_label;
      used_indices.insert(new_classes[i][j]);
    }
    new_label++;
  }
  std::set<index_t> all_indices;
  for (index_t i = 0; i < n_cells; i++) {
    all_indices.insert(i);
  }

  IndVec unused_indices;
  std::set_difference(
      all_indices.begin(), all_indices.end(), used_indices.begin(),
      used_indices.end(), std::back_inserter(unused_indices));

  for (auto elem : unused_indices) {
    old_to_new_cell[elem] = new_label;
    new_label++;
  }

  return old_to_new_cell;
}

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::bisectNRefRecursive(
    const index_t n_ref,
    const AbstractAgglomerationModel::MapType& dual_map,
    const IndVec& subset) {
  //----------------------------------
  // Recursive step
  //---------------------------------------

  if (n_ref > 0 && subset.size() > 1) {
    std::vector<IndVec> dichotomy_classes = bisectSubGraph(subset);

    auto first_half_classes =
        bisectNRefRecursive(n_ref - 1, dual_map, dichotomy_classes[0]);
    auto second_half_classes =
        bisectNRefRecursive(n_ref - 1, dual_map, dichotomy_classes[1]);

    std::vector<IndVec> result(first_half_classes);

    result.insert(
        result.end(), second_half_classes.begin(), second_half_classes.end());
    return result;
  }

  //--------------------
  // Base case
  //---------------------

  return connectedComponents(dual_map, subset);
};

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::connectedComponents(
    const AbstractAgglomerationModel::MapType& dual_map,
    const AbstractAgglomerationModel::IndVec& subset) {
  IndVec node_queue;
  IndVec current_comp;
  std::vector<IndVec> connected_comps;
  std::vector<bool> visited(subset.size(), false);

  const IndVec* sorted_subset = &subset;

  IndVec tmp;
  if (!std::is_sorted(subset.begin(), subset.end())) {
    tmp = subset;
    std::sort(tmp.begin(), tmp.end());
    sorted_subset = &tmp;
  }

  for (index_t cid = 0; cid < sorted_subset->size(); cid++) {
    if (!visited[cid]) {
      visited[cid] = true;
      node_queue.push_back((*sorted_subset)[cid]);
      current_comp.push_back((*sorted_subset)[cid]);

      while (!node_queue.empty()) {
        auto node = node_queue.back();
        node_queue.resize(node_queue.size() - 1);

        for (index_t j = 0; j < dual_map[node].size(); j++) {
          auto next_node = dual_map[node][j];
          auto it = std::lower_bound(
              sorted_subset->begin(), sorted_subset->end(), next_node);
          if ((it != sorted_subset->end() && (*it == next_node))) {
            auto dist = std::distance(sorted_subset->begin(), it);
            if (!visited[dist]) {
              node_queue.push_back(next_node);
              visited[dist] = true;
              current_comp.push_back(next_node);
            }
          }
        }
      }
      connected_comps.push_back(current_comp);
      current_comp.clear();
    }
  }

  return connected_comps;
}

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::invokeMethod(
    const MapType& dual_map, MethodType method_type, ParamType params) {
  switch (method_type) {
    case MethodType::BisectNRef:
      return bisectNRef(std::get<index_t>(params), dual_map);
      break;
    case MethodType::DirectKWay:
      return directKWay(std::get<index_t>(params), dual_map);
      break;
    default:
      std::cerr << "No method selected" << std::endl;
      return {};
      break;
  }
}

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::multFactor(
    const float_t mult_fact, const MapType& dual_map, const IndVec& subset) {
  return {};
}

template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes
