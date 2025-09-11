// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include "abs_agg_model.hpp"

#include <deque>

#include <boost/unordered/unordered_flat_set.hpp>

#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

namespace internal {

template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::float_t
maxVtxToVtxSquaredDistance(
    std::vector<typename MeshType::SelfPoint> vertexes,
    const typename AbstractAgglomerationModel<MeshType>::IndVec& subset,
    float_t early_stop = std::numeric_limits<float_t>::infinity()) {
  using float_t = AbstractAgglomerationModel<MeshType>::float_t;
  using index_t = AbstractAgglomerationModel<MeshType>::index_t;

  float_t max_dist_squared = std::numeric_limits<float_t>::min();

  for (size_t i = 0; i < subset.size(); ++i) {
    const auto idx_i = subset[i];
    for (size_t j = 0; j < i; ++j) {
      const auto idx_j = subset[j];
      const auto dist_squared =
          (vertexes[idx_i] - vertexes[idx_j]).squaredNorm();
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
index_t removeEmptySets(std::vector<index_t>& labels) {
  constexpr auto npos = static_cast<index_t>(-1);
  // NOTE: we need much less memory than labels.size()
  // we assume that few labels are missing
  const index_t max_label_id = *std::max_element(labels.begin(), labels.end());
  std::vector<index_t> old_to_new(max_label_id + 1, npos);
  index_t new_id = 0;
  for (index_t i = 0; i < labels.size(); i++) {
    if (old_to_new[labels[i]] == npos) {
      old_to_new[labels[i]] = new_id++;
    }
    labels[i] = old_to_new[labels[i]];
  }
  return new_id;
}

}  // namespace internal

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::invokeMethod(
    const MeshType& mesh,
    MethodType method_type,
    ParamType param,
    const std::string& segregation_tag,
    const IndVec& subset) {
  // If we already constructed the dual map we can skipt it
  if (m_dual_map.size() <= 0) {
    m_dual_map = internal::cast<index_t>(mesh.getDualMap());
  }

  // intialize indicator and subsets to agglomerate
  std::unique_ptr<IndexTrackerType> indicator;
  std::vector<bool> agglomerate(1, true);
  {
    IndVec tmp_indicator(m_dual_map.size(), 0);
    if (!subset.empty()) {
      for (const auto id : subset) {
        tmp_indicator[id] = 1;
      }
      agglomerate.resize(2, true);
    }
    // force segregation on all the cells in subset
    if (!segregation_tag.empty()) {
      auto segregation_ids =
          mesh.getMeshTags().tags[MeshType::CellEnty].at(segregation_tag);
      const auto n_class = internal::removeEmptySets(segregation_ids);
      assert(segregation_ids.size() == tmp_indicator.size());
      if (agglomerate.size() > 1) {
        for (std::size_t i = 0; i < segregation_ids.size(); ++i) {
          tmp_indicator[i] *= segregation_ids[i] + 1;
        }
      } else {
        for (std::size_t i = 0; i < segregation_ids.size(); ++i) {
          tmp_indicator[i] = segregation_ids[i];
        }
      }
      agglomerate.resize(n_class + agglomerate.size() - 1, true);
    }
    if (agglomerate.size() > 1) {
      agglomerate[0] = false;
    }
    indicator = std::make_unique<IndexTrackerType>(tmp_indicator);
  }

  // check indicator is of connected cells
  index_t max_id = agglomerate.size();
  for (std::size_t agg_id = 0; agg_id < agglomerate.size(); ++agg_id) {
    if (!agglomerate[agg_id]) {
      continue;
    }
    connectedComponents(indicator->indicesOf(agg_id), *indicator, max_id);
  }
  agglomerate.resize(max_id, true);

  // call method
  switch (method_type) {
    case MethodType::BisectNRef:
      assert(std::holds_alternative<index_t>(param));
      return bisectNRef(
          mesh, std::get<index_t>(param), *indicator, agglomerate);
    case MethodType::DirectKWay:
      assert(std::holds_alternative<index_t>(param));
      directKWay(mesh, std::get<index_t>(param), *indicator, agglomerate);
      return std::vector<IndVec>{indicator->getValues()};
    case MethodType::MultFactor:
      assert(std::holds_alternative<float_t>(param));
      return multFactor(
          mesh, std::get<float_t>(param), *indicator, agglomerate);
    default:
      std::cerr << "ERROR: No agglomeration method matches the requested!"
                << std::endl;
      return {};
  }
}

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::bisectNRef(
    const MeshType& mesh,
    const index_t n_ref,
    AbstractAgglomerationModel<MeshType>::IndexTrackerType& indicator,
    const std::vector<bool>& agglomerate) {
  assert(n_ref > 0);

  const index_t max_id = *std::max_element(
      indicator.getValues().begin(), indicator.getValues().end());
  assert(max_id + 1 == agglomerate.size());
  index_t new_id = max_id + 1;

  std::vector<IndVec> hierarchy = {indicator.getValues()};

  // initialize recursion queue (BFS)
  using QueueLevel = std::pair<IndVec, index_t>;
  using RecursionQueue = std::deque<QueueLevel>;
  RecursionQueue queue;
  index_t curr_lvl = n_ref;
  for (index_t cls_id = 0; cls_id < new_id; ++cls_id) {
    if (!agglomerate[cls_id]) {
      continue;
    }
    queue.emplace_back(indicator.indicesOf(cls_id), n_ref);
  }

  // recursive bisection
  while (!queue.empty()) {
    const auto& [subset, lvl] = queue.front();
    // save level
    if (lvl < curr_lvl) {
      hierarchy.push_back(indicator.getValues());
      curr_lvl--;
    }
    // if single cell, nothing to do
    if (subset.size() > 1) {
      if (lvl >= 1) {
        const index_t id0 = indicator[subset[0]];
        const index_t id1 = new_id;
        const auto labels = bisectSubGraph(mesh, subset);
        assert(labels.size() == subset.size());
        groupToBisection(subset, labels, indicator, new_id++);
        queue.emplace_back(indicator.indicesOf(id0), lvl - 1);
        queue.emplace_back(indicator.indicesOf(id1), lvl - 1);
      } else {
        connectedComponents(subset, indicator, new_id);
      }
    }
    queue.pop_front();
  }
  return hierarchy;
}

template <typename MeshType>
void AbstractAgglomerationModel<MeshType>::connectedComponents(
    const AbstractAgglomerationModel<MeshType>::IndVec& sorted_subset,
    AbstractAgglomerationModel<MeshType>::IndexTrackerType& indicator,
    AbstractAgglomerationModel<MeshType>::index_t& max_id) {
  assert(
      *std::max_element(
          indicator.getValues().begin(), indicator.getValues().end()) ==
      max_id - 1);
  IndVec node_queue;
  bool first_walk = true;
  std::vector<bool> visited(sorted_subset.size(), false);
  for (index_t cid = 0; cid < sorted_subset.size(); cid++) {
    if (!visited[cid]) {
      visited[cid] = true;
      node_queue.push_back(sorted_subset[cid]);
      if (!first_walk) {
        indicator[sorted_subset[cid]] = max_id;
      }
      while (!node_queue.empty()) {
        const auto node = node_queue.back();
        node_queue.resize(node_queue.size() - 1);

        for (index_t j = 0; j < m_dual_map[node].size(); j++) {
          const auto next_node = m_dual_map[node][j];
          const auto it = std::lower_bound(
              sorted_subset.begin(), sorted_subset.end(), next_node);
          if ((it != sorted_subset.end() && (*it == next_node))) {
            const auto dist = std::distance(sorted_subset.begin(), it);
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
      max_id += !first_walk;
      first_walk = false;
    }
  }
}

template <typename MeshType>
std::vector<typename AbstractAgglomerationModel<MeshType>::IndVec>
AbstractAgglomerationModel<MeshType>::multFactor(
    const MeshType& mesh,
    const float_t target_h,
    AbstractAgglomerationModel<MeshType>::IndexTrackerType& indicator,
    const std::vector<bool>& agglomerate) {
  // Check that mult fact has a valid value
  const auto n_cells = mesh.numCells();
  const auto& vertexes = mesh.getVertexes();
  const auto& cell_to_vtx = mesh.getCellToVtxMap();

  index_t max_id = *std::max_element(
      indicator.getValues().begin(), indicator.getValues().end());
  max_id++;

  const float_t target_h_squared = target_h * target_h;

  // cache the diameter of each agglomerated cell
  std::vector<float_t> cls_h_squared;
  for (index_t cls_id = 0; cls_id < max_id; ++cls_id) {
    cls_h_squared.push_back(std::numeric_limits<float_t>::max());
    if (!agglomerate[cls_id]) {
      cls_h_squared[cls_id] = 0;
    }
  }

  // bisection loop
  std::vector<IndVec> hierarchy = {indicator.getValues()};
  float_t max_class_diam_squared = std::numeric_limits<float_t>::max();
  while (max_class_diam_squared > target_h_squared) {
    const auto n_cls_curr_lvl = max_id;
    for (index_t cls_id = 0; cls_id < n_cls_curr_lvl; ++cls_id) {
      if (cls_h_squared[cls_id] < target_h_squared) {
        continue;
      }
      // compute cell idxs
      const auto indxs = indicator.indicesOf(cls_id);
      if (indxs.size() == 1) {
        cls_h_squared[cls_id] = 0;
        continue;
      }
      // compute diameter
      IndVec vtxs_ids;
      for (auto cid : indxs) {
        for (auto vtx_id : cell_to_vtx[cid]) {
          vtxs_ids.push_back(vtx_id);
        }
      }
      cls_h_squared[cls_id] = internal::maxVtxToVtxSquaredDistance<MeshType>(
          vertexes, vtxs_ids, target_h_squared);
      // bisect if needed
      if (cls_h_squared[cls_id] < target_h_squared) {
        connectedComponents(indxs, indicator, max_id);
      } else {
        const auto labels = bisectSubGraph(mesh, indxs);
        assert(labels.size() == indxs.size());
        groupToBisection(indxs, labels, indicator, max_id++);
        cls_h_squared.push_back(std::numeric_limits<float_t>::max());
      }
    }
    hierarchy.push_back(indicator.getValues());
    max_class_diam_squared =
        *std::max_element(cls_h_squared.begin(), cls_h_squared.end());
  }
  return hierarchy;
}

template <typename MeshType>
void AbstractAgglomerationModel<MeshType>::groupToBisection(
    const IndVec& subset,
    const IndVec& classes,
    IndexTrackerType& indicator,
    index_t new_id) {
  // make the class enumeration zero based and contiguous
  assert(subset.size() == classes.size());
  auto clean_classes = classes;
  const auto n_clean_classes = internal::removeEmptySets(clean_classes);
  const auto initial_new_id = new_id;
  // Apply new labels
  // we assume that all indicator[subset[i]] are equal
  // that is, the subset we have to split is one cell
  const index_t id0 = indicator[subset[0]];
  for (std::size_t lcid = 0; lcid < subset.size(); ++lcid) {
    assert(indicator[subset[lcid]] == id0);
    if (clean_classes[lcid] > 0) {
      indicator[subset[lcid]] = new_id + clean_classes[lcid] - 1;
    }
  }

  if (n_clean_classes == 1) {
    std::cout << "WARNING: bisection produced only one class" << std::endl;
    return;
  }

  // we have added `n_clean_classes - 1` new classes
  new_id += n_clean_classes - 1;
  // make sure the new classes are connected
  connectedComponents(indicator.indicesOf(id0), indicator, new_id);
  for (index_t i = 0; i < n_clean_classes; ++i) {
    connectedComponents(
        indicator.indicesOf(initial_new_id + i), indicator, new_id);
  }

  // if everything went well, that is
  // - n_clean_classes == 2
  // - connectedComponents found no new component
  // we are done
  if (initial_new_id + 1 == new_id) {
    return;
  }

  // list the classes that make this bisection step
  std::vector<index_t> new_classes;
  new_classes.push_back(id0);
  for (index_t i = initial_new_id; i < new_id; ++i) {
    new_classes.push_back(i);
  }

  // we need to agglomerate the classes until we have two classes
  while (initial_new_id + 1 != new_id) {
    using SizeAndConnections =
        std::pair<size_t, boost::unordered_flat_set<index_t>>;
    std::vector<SizeAndConnections> size_and_connections(new_classes.size());
    // compute the size and the connections (wrt other classes) of each class
    for (std::size_t loc_class_id = 0; loc_class_id < new_classes.size();
         ++loc_class_id) {
      const auto class_id = new_classes[loc_class_id];
      const auto indxs = indicator.indicesOf(class_id);
      size_and_connections[loc_class_id].first = indxs.size();
      for (auto cid : indxs) {
        for (auto ncid : m_dual_map[cid]) {
          size_and_connections[loc_class_id].second.insert(indicator[ncid]);
        }
      }
    }

    // find the best pair to agglomerate
    // that is the two connected classes that have smallest combined size
    // and that are connected
    std::array<index_t, 2> best_pair_to_agglomerate = {};
    std::size_t min_agg_size = std::numeric_limits<std::size_t>::max();
    std::size_t best_to_agglomerate_cls1_idx = -1;
    for (std::size_t lclsid1 = 0; lclsid1 < new_classes.size(); ++lclsid1) {
      const auto cls1 = new_classes[lclsid1];
      for (std::size_t lclsid2 = 0; lclsid2 < lclsid1; ++lclsid2) {
        const auto cls2 = new_classes[lclsid2];
        if (size_and_connections[lclsid1].second.contains(cls2)) {
          assert(size_and_connections[lclsid2].second.contains(cls1));
          const auto agg_size = size_and_connections[lclsid1].first +
                                size_and_connections[lclsid2].first;
          if (agg_size < min_agg_size) {
            min_agg_size = agg_size;
            best_pair_to_agglomerate = {cls2, cls1};
            best_to_agglomerate_cls1_idx = lclsid1;
          }
        }
      }
    }

    // apply the agglomeration
    const auto idxs = indicator.indicesOf(best_pair_to_agglomerate[1]);
    for (const auto idx : idxs) {
      indicator[idx] = best_pair_to_agglomerate[0];
    }
    new_classes.erase(new_classes.begin() + best_to_agglomerate_cls1_idx);
    new_id--;
  }

  // remove possible empty spaces in the enumeration (created during
  // agglomeration)
  assert(new_classes.size() == 2);
  bool first = true;
  for (auto cls : new_classes) {
    const auto idxs = indicator.indicesOf(cls);
    for (const auto idx : idxs) {
      indicator[idx] = first ? id0 : initial_new_id;
    }
    first = false;
  }

#ifndef NDEBUG
  // sanity check: connected components does nothing and we have two classes
  connectedComponents(indicator.indicesOf(id0), indicator, new_id);
  connectedComponents(indicator.indicesOf(initial_new_id), indicator, new_id);
  const auto max_id = *std::max_element(
      indicator.getValues().begin(), indicator.getValues().end());
  assert(max_id == initial_new_id);
  assert(new_id - 1 == initial_new_id);
#endif
}

/// \cond DO_NOT_DOCUMENT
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

template int32_t internal::removeEmptySets<int32_t>(
    std::vector<int32_t>& labels);

template int64_t internal::removeEmptySets<int64_t>(
    std::vector<int64_t>& labels);
/// \endcond

}  // namespace geometry
}  // namespace vulpes
