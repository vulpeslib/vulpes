#include "abs_agg_model.hpp"

namespace vulpes {
namespace geometry {

namespace internal {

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

template <typename index_t>
datastructure::CrsMap<index_t, index_t> buildSubDual(
    const datastructure::CrsMap<index_t, index_t>& dual_map,
    const std::vector<index_t>& subset_idxs) {
  using IndMap = datastructure::CrsMap<index_t, index_t>;
  using IndVec = std::vector<index_t>;

  // sort subset_idxs
  IndVec tmp;
  const IndVec* subset_idxs_sorted = &subset_idxs;
  if (!std::is_sorted(subset_idxs.begin(), subset_idxs.end())) {
    tmp = subset_idxs;
    std::sort(tmp.begin(), tmp.end());
    subset_idxs_sorted = &tmp;
  }

  // compute the old to new cell id map
  index_t n_nodes = dual_map.size();
  IndVec old_to_new(n_nodes, -1);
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
    for (const auto neigh_ocid : dual_map[ocid]) {
      const auto it = std::lower_bound(
          (*subset_idxs_sorted).begin(), (*subset_idxs_sorted).end(),
          neigh_ocid);
      if (it != (*subset_idxs_sorted).end() && (*it) == neigh_ocid) {
        sub_dual_map.data().push_back(old_to_new[neigh_ocid]);
      }
    }
    sub_dual_map.indices().push_back(sub_dual_map.data().size());
  }
  return sub_dual_map;
};

template <typename index_t>
void removeEmptySets(std::vector<index_t>& labels) {
  auto npos = static_cast<index_t>(-1);

  std::vector<index_t> old_to_new(labels.size(), npos);
  index_t new_id = 0;

  for (index_t i = 0; i < labels.size(); i++) {
    if (old_to_new[labels[i]] == npos) {
      old_to_new[labels[i]] = new_id++;
    }
    labels[i] = old_to_new[labels[i]];
  }
}

}  // namespace internal

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::invokeMethod(
    const MeshType& mesh,
    MethodType method_type,
    ParamType param,
    const IndVec& subset) {
  // If we already constructed the dual map we can skipt it
  if (m_dual_map.size() <= 0) {
    m_dual_map = internal::cast<index_t>(mesh.getDualMap());
  }

  switch (method_type) {
    case MethodType::BisectNRef:
      assert(std::holds_alternative<index_t>(param));
      return bisectNRef(
          mesh, std::get<index_t>(param),
          subset.empty() ? std::vector<IndVec>{} : std::vector<IndVec>{subset});
      break;

    case MethodType::DirectKWay:
      assert(std::holds_alternative<index_t>(param));
      return directKWay(mesh, std::get<index_t>(param), subset);
      break;

    case MethodType::MultFactor:
      assert(std::holds_alternative<float_t>(param));
      return multFactor(
          mesh, std::get<float_t>(param),
          subset.empty() ? std::vector<IndVec>{} : std::vector<IndVec>{subset});
      break;
    case MethodType::SegregateBisection:
      assert(std::holds_alternative<float_t>(param));
      return bisectSegregated(mesh, std::get<float_t>(param));
      break;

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
  assert(n_ref > 0);
  index_t n_cells = m_dual_map.size();

  if (subset.empty()) {
    std::vector<index_t> all_inds(n_cells);
    for (index_t i = 0; i < n_cells; i++) {
      all_inds[i] = i;
    }
    subset.push_back(all_inds);
  }

  IndexTrackerType indicator(IndVec(n_cells, 0));
  index_t max_id = 0;

  for (auto& part : subset) {
    bisectNRefRecursive(mesh, n_ref, part, indicator, max_id);
  }

  return indicator.getValues();
}

template <typename MeshType>
void AbstractAgglomerationModel<MeshType>::bisectNRefRecursive(
    const MeshType& mesh,
    const index_t n_ref,
    const IndVec& subset,
    IndexTrackerType& indicator,
    index_t& max_id) {
  if (n_ref > 0 && subset.size() > 1) {
    //----------------------------------
    // Recursive step
    //---------------------------------------
    const index_t id0 = indicator[subset[0]];
    bisectSubGraph(mesh, subset, indicator, ++max_id);
    const index_t id1 = max_id;

    IndVec class_0 = indicator.indicesOf(id0);
    IndVec class_1 = indicator.indicesOf(id1);

    bisectNRefRecursive(mesh, n_ref - 1, class_0, indicator, max_id);
    bisectNRefRecursive(mesh, n_ref - 1, class_1, indicator, max_id);
  } else {
    //--------------------
    // Base case
    //---------------------
    connectedComponents(subset, indicator, max_id);
  }
};

template <typename MeshType>
void AbstractAgglomerationModel<MeshType>::connectedComponents(
    const AbstractAgglomerationModel<MeshType>::IndVec& subset,
    AbstractAgglomerationModel<MeshType>::IndexTrackerType& indicator,
    AbstractAgglomerationModel<MeshType>::index_t& max_id) {
  IndVec node_queue;
  std::vector<bool> visited(subset.size(), false);

  const IndVec* sorted_subset = &subset;
  bool first_walk = true;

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
      if (!first_walk) {
        indicator[subset[cid]] = ++max_id;
      }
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
              if (!first_walk) {
                indicator[next_node] = max_id;
              }
            }
          }
        }
      }
      if (first_walk) {
        first_walk = false;
      }
    }
  }
}

template <typename MeshType>
AbstractAgglomerationModel<MeshType>::IndVec
AbstractAgglomerationModel<MeshType>::multFactor(
    const MeshType& mesh,
    const float_t mult_fact,
    std::vector<IndVec> subsets,
    IndexTrackerType* indicator) {
  // Check that mult fact has a valid value
  assert(mult_fact > 0 && mult_fact < 1);

  auto n_cells = mesh.numCells();
  auto& vertexes = mesh.getVertexes();
  const auto& cell_to_vtx = mesh.getCellToVtxMap();

  IndexTrackerType aux;
  index_t max_id;

  if (indicator == nullptr) {
    aux = IndexTrackerType(IndVec(n_cells, 0));
    indicator = &aux;
    max_id = 0;
  } else {
    auto tmp = indicator->getValues();
    max_id = *std::max_element(tmp.begin(), tmp.end());
  }

  float_t target_h_squared =
      internal::maxVtxToVtxSquaredDistance<MeshType>(vertexes) * mult_fact *
      mult_fact;

  std::vector<IndVec> new_sets;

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

  //----------
  // New labels computation
  //------------------
  while (!subsets.empty()) {
    new_sets.clear();
    for (auto& part : subsets) {
      if (part.size() > 1) {
        IndVec vtxs_ids;
        for (auto cid : part) {
          for (auto vtx_id : cell_to_vtx.getRow(cid)) {
            vtxs_ids.push_back(vtx_id);
          }
        }
        if (internal::maxVtxToVtxSquaredDistance<MeshType>(
                vertexes, vtxs_ids, target_h_squared) > target_h_squared) {
          index_t id0 = (*indicator)[part[0]];
          bisectSubGraph(mesh, part, *indicator, ++max_id);
          index_t id1 = max_id;
          new_sets.push_back(indicator->indicesOf(id0));
          new_sets.push_back(indicator->indicesOf(id1));

        } else {
          connectedComponents(part, *indicator, max_id);
        }
      }
    }

    subsets = new_sets;
  }
  return indicator->getValues();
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
  IndVec phys_tags(it->second.begin(), it->second.end());
  IndexTrackerType indicator(phys_tags);

  //--------------
  // Compute number of physical attributes
  //-------------------
  index_t n_phys_attributes =
      *std::max_element(phys_tags.begin(), phys_tags.end());

  //------------------------
  // Compute connected parts
  //------------------------------

  index_t max_id = n_phys_attributes;

  for (index_t id = 0; id <= n_phys_attributes; id++) {
    IndVec subset = indicator.indicesOf(id);
    connectedComponents(subset, indicator, max_id);
  }
  std::vector<IndVec> connected_parts(max_id + 1);
  for (index_t id = 0; id <= max_id; id++) {
    connected_parts[id] = indicator.indicesOf(id);
  }

  //------------------
  // Get labels
  //--------------------
  return multFactor(mesh, mult_fact, std::move(connected_parts), &indicator);
}

template <typename MeshType>
void AbstractAgglomerationModel<MeshType>::groupToBisection(
    const IndVec& subset,
    const IndVec& classes,
    IndexTrackerType& indicator,
    index_t new_id) {
  index_t id0 = indicator[subset[0]];

  //---------------------
  // Apply new labels
  //-----------------------
  for (index_t id = 0; id < subset.size(); id++) {
    if (classes[id] == 1) {
      indicator[subset[id]] = new_id;
    }
  }
  //---------------------------
  // We now find which are the outliers and assign them to the other label in
  // the bisection
  //--------------------------------------

  std::array<index_t, 2> ids = {id0, new_id};

  for (auto id : ids) {
    auto id_subset = indicator.indicesOf(id);
    auto max_id = new_id;

    connectedComponents(id_subset, indicator, new_id);

    std::vector<index_t> new_ids{id};
    for (index_t i = 1; i <= new_id - max_id; i++) {
      new_ids.push_back(max_id + i);
    }

    std::vector<std::vector<index_t>> loc_to_old(new_ids.size());
    std::vector<index_t> sizes(new_ids.size());
    std::vector<index_t> loc_idx(new_ids.size());

    for (index_t i = 0; i < new_ids.size(); i++) {
      loc_to_old[i] = indicator.indicesOf(new_ids[i]);
      sizes[i] = loc_to_old[i].size();
      loc_idx[i] = i;
    }

    std::sort(loc_idx.begin(), loc_idx.end(), [&sizes](index_t a, index_t b) {
      return sizes[a] > sizes[b];
    });
    index_t n_ids_to_agg = new_ids.size() > 0 ? new_ids.size() - 1 : 0;
    std::vector<index_t> ids_to_agglomerate(n_ids_to_agg);
    for (index_t i = 0; i < n_ids_to_agg; i++) {
      ids_to_agglomerate[i] = new_ids[loc_idx[i + 1]];
    }

    for (auto id_to_merge : ids_to_agglomerate) {
      auto old_ids_to_merge = indicator.indicesOf(id_to_merge);
      auto target_id = (id == id0)
                           ? max_id
                           : id0;  // We flip the assigned label to the outliers
      for (auto old_id : old_ids_to_merge) {
        indicator[old_id] = target_id;
      }
    }

    // We need to fix the label of the one that survived
    auto id_biggest = new_ids[loc_idx[0]];
    if (id_biggest != id) {
      auto id_big_subset = indicator.indicesOf(id_biggest);
      for (auto elem : id_big_subset) {
        indicator[elem] = id;
      }
    }
  }
}

template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

template datastructure::CrsMap<int32_t, int32_t>
internal::buildSubDual<int32_t>(
    const datastructure::CrsMap<int32_t, int32_t>&,
    const std::vector<int32_t>&);

template datastructure::CrsMap<int64_t, int64_t>
internal::buildSubDual<int64_t>(
    const datastructure::CrsMap<int64_t, int64_t>&,
    const std::vector<int64_t>&);

template void internal::removeEmptySets<int32_t>(std::vector<int32_t>& labels);

template void internal::removeEmptySets<int64_t>(std::vector<int64_t>& labels);

}  // namespace geometry
}  // namespace vulpes
