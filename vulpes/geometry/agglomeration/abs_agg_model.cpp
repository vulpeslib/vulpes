#include "abs_agg_model.hpp"

namespace vulpes {
namespace geometry {

namespace internal {

// TODO: add an early stop, we do not need to actually compute all the distances
template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::float_t
maxVtxToVtxSquaredDistance(
    std::vector<typename MeshType::SelfPoint> vertexes,
    const typename AbstractAgglomerationModel<MeshType>::IndVec& subset = {},
    float_t early_stop = std::numeric_limits<float_t>::infinity()) {
  using float_t = AbstractAgglomerationModel<MeshType>::float_t;
  using index_t = AbstractAgglomerationModel<MeshType>::index_t;

  float_t max_dist_squared = std::numeric_limits<float_t>::min();
  index_t n_vtxs = vertexes.size();

  // NOTE: avoid copy of subset
  const std::vector<index_t>* subset_ptr = &subset;
  std::vector<index_t> buffer;
  if (subset.empty()) {
    buffer.resize(n_vtxs);
    std::iota(buffer.begin(), buffer.end(), 0);
    subset_ptr = &buffer;
  }

  for (auto idx_i : *subset_ptr) {
    for (auto idx_j : *subset_ptr) {
      auto dist_squared = (vertexes[idx_i] - vertexes[idx_j]).squaredNorm();
      if (dist_squared > max_dist_squared) {
        max_dist_squared = dist_squared;
        if (max_dist_squared > early_stop) {
          return max_dist_squared;
        }
      }
    }
  }
  return max_dist_squared;
}

// std::vector<index_t> extractIndexes(
//     const std::vector<index_t>& indicator, index_t id) {
//   std::vector<index_t> result;
//   for (ocid = 0; ocid < indicator.size(); ++ocid) {
//     if (indicator[ocid] == cell_to_refine) {
//       fine_cell_to_refine.push_back(ocid);
//     }
//   }
//   return result;
// }

}  // namespace internal

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::invokeMethod(
    const MeshType& mesh, MethodType method_type, ParamType param) {
  // If we already constructed the dual map we can skipt it
  if (m_dual_map.size() <= 0) {
    m_dual_map = internal::cast<index_t>(mesh.getDualMap());
  }

  switch (method_type) {
    case MethodType::BisectNRef:
      assert(std::holds_alternative<index_t>(param));
      return bisectNRef(mesh, std::get<index_t>(param));
      break;

    case MethodType::DirectKWay:
      assert(std::holds_alternative<index_t>(param));
      return directKWay(mesh, std::get<index_t>(param));
      break;

    case MethodType::MultFactor:
      assert(std::holds_alternative<float_t>(param));
      return multFactor(mesh, std::get<float_t>(param));

    case MethodType::SegregateBisection:
      assert(std::holds_alternative<float_t>(param));
      return bisectSegregated(mesh, std::get<float_t>(param));

    default:
      std::cerr << "No method selected" << std::endl;
      return {};
      break;
  }
}

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::bisectNRef(
    const MeshType& mesh,
    const index_t n_ref,
    std::vector<AbstractAgglomerationModel::IndVec> subset) {
  //------------------------------------
  // New label computation
  //----------------------------------

  assert(n_ref > 0);
  index_t n_cells = m_dual_map.size();

  if (subset.empty()) {
    std::vector<index_t> all_inds(n_cells);
    for (index_t i = 0; i < n_cells; i++) {
      all_inds[i] = i;
    }
    subset.push_back(all_inds);
  }

  std::vector<IndVec> new_classes;
  for (auto& part : subset) {
    auto part_new_classes = bisectNRefRecursive(mesh, n_ref, part);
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
    const MeshType& mesh, const index_t n_ref, const IndVec& subset) {
  // // NOTE: TODO: pseudo code of new bisectSubGraph
  // std::vector<index_t> indicator(mesh.numCells(), 0);
  // index_t max_id = 0;
  // bisectNRefRecursive(mesh, n_ref, subset, indicator, max_id);

  // // other method
  // // bisectNRefRecursiveImpl

  // if (n_ref > 0 && subset.size() > 1) {
  //   const index_t id0 = indicator[subset[0]];
  //   bisectSubGraph(mesh, subset, indicator, ++max_id);
  //   const index_t id1 = max_id;
  //   std::vector<index_t> class_0 = internal::extractIndexes(indicator, id0);
  //   std::vector<index_t> class_1 = internal::extractIndexes(indicator, id1);
  //   bisectNRefRecursive(mesh, n_ref - 1, class_0, indicator, max_id);
  //   bisectNRefRecursive(mesh, n_ref - 1, class_1, indicator, max_id);
  // } else {
  //   connectedComponents(subset, indicator, max_id);
  // }

  //////////////////////////////////////////////////////////////////////////

  //----------------------------------
  // Recursive step
  //---------------------------------------

  if (n_ref > 0 && subset.size() > 1) {
    std::vector<IndVec> dichotomy_classes = bisectSubGraph(mesh, subset);

    auto first_half_classes =
        bisectNRefRecursive(mesh, n_ref - 1, dichotomy_classes[0]);
    auto second_half_classes =
        bisectNRefRecursive(mesh, n_ref - 1, dichotomy_classes[1]);

    std::vector<IndVec> result(first_half_classes);

    result.insert(
        result.end(), second_half_classes.begin(), second_half_classes.end());
    return result;
  }

  //--------------------
  // Base case
  //---------------------

  return connectedComponents(subset);
};

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::connectedComponents(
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

        for (index_t j = 0; j < m_dual_map[node].size(); j++) {
          auto next_node = m_dual_map[node][j];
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
AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::multFactor(
    const MeshType& mesh,
    const float_t mult_fact,
    std::vector<IndVec> subsets) {
  // Check that mult fact has a valid value
  assert(mult_fact > 0 && mult_fact < 1);

  auto n_cells = mesh.numCells();
  auto& vertexes = mesh.getVertexes();

  float_t target_h_squared =
      internal::maxVtxToVtxSquaredDistance<MeshType>(vertexes) * mult_fact *
      mult_fact;

  std::vector<IndVec> new_sets;
  std::vector<IndVec> output_parts;

  // NOTE: TODO: pseudo code with the new bisect
  // std::vector<index_t> indicator(mesh.numCells(), 0);
  // std::vector<index_t> to_refine = {0};
  // index_t max_id = 0;
  // while(!to_refine.empty()) {
  //   for(auto cell_to_refine : to_refine) {
  //     std::vector<index_t> fine_cell_to_refine =
  //     internal::extractIndexes(indicator, cell_to_refine);
  //     if(fine_cell_to_refine.size() > 1 && vtxt2vtx > threshold) {
  //       bisectSubGraph(mesh, fine_cell_to_refine, indicator, ++max_id);
  //     }
  //   }
  // }

  //----------
  // Partition initialization
  //------------------

  if (subsets.empty()) {
    IndVec all_inds(n_cells);
    for (index_t i = 0; i < n_cells; i++) {
      all_inds[i] = i;
    }
    subsets.push_back(all_inds);
  }

  while (!subsets.empty()) {
    new_sets.clear();

    for (auto& part : subsets) {
      if (part.size() > 1) {
        // NOTE: TODO: part indicates cells, not vertices
        // here you should use as vertices the barycenters of the cells
        // (max_ij{barycenter i j + half diam i + half diam j} is a good
        // approximation of the diameter of the agglomerate) or you extract
        // the vertexes you are interested in using the cell to vtx map
        // (this is expensive, since you also should remove possible duplicates,
        // and I do not suggest this)
        if (internal::maxVtxToVtxSquaredDistance<MeshType>(
                vertexes, part, target_h_squared) > target_h_squared) {
          auto tmp = bisectSubGraph(mesh, part);
          new_sets.insert(new_sets.end(), tmp.begin(), tmp.end());

        } else {
          auto connected_parts = connectedComponents(part);
          output_parts.insert(
              output_parts.end(), connected_parts.begin(),
              connected_parts.end());
        }
      } else {
        output_parts.push_back(part);
      }
    }

    subsets = new_sets;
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

  for (index_t i = 0; i < output_parts.size(); i++) {
    for (index_t j = 0; j < output_parts[i].size(); j++) {
      old_to_new_cell[output_parts[i][j]] = new_label;
      used_indices.insert(output_parts[i][j]);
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
std::vector<MeshType> AbstractAgglomerationModel<MeshType>::agglomerateDataSet(
    const std::vector<MeshType>& meshes,
    MethodType method_type,
    ParamType params) {
  std::vector<MeshType> agglomerated_meshes;

  for (const auto& mesh : meshes) {
    agglomerated_meshes.emplace_back(
        this->agglomerate(mesh, method_type, params));
  }

  return std::move(agglomerated_meshes);
}

/*

template <typename MeshType>
MeshType AbstractAgglomerationModel<MeshType>::coarsen(
    const std::vector<MeshType>& meshes,
    MethodType method_type,
    ParamType params,
    IndVec subset) {

      auto labels =


}


*/

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::bisectSegregated(
    const MeshType& mesh, float_t mult_fact) {
  //--------------
  // Extract tags from mesh
  //-----------------
  auto cell_tags = mesh.getMeshTags().tags[dim];

  assert(cell_tags.size() == 1);  // Mesh must have one physical attribute

  auto it = cell_tags.begin();
  std::vector<size_t> phys_tags = it->second;

  //--------------
  // Create parts vector with cid
  //-------------------
  auto n_phys_attributes =
      *std::max_element(phys_tags.begin(), phys_tags.end());
  std::vector<IndVec> parts(n_phys_attributes);

  for (index_t cid = 0; cid < mesh.numCells(); cid++) {
    parts[phys_tags[cid]].push_back(cid);
  }

  //------------------------
  // Compute connected parts
  //------------------------------
  std::vector<IndVec> connected_parts;
  for (const auto& part : parts) {
    auto tmp = this->connectedComponents(part);
    connected_parts.insert(connected_parts.end(), tmp.begin(), tmp.end());
  }
  //------------------
  // Get labels
  //--------------------
  return this->multFactor(mesh, mult_fact, connected_parts);
}

template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes
