#ifndef VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
#define VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_

#include <algorithm>
#include <set>
#include <stdexcept>
#include <vector>
#include <memory>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/index_tracker.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum MethodType { BisectNRef, MultFactor, DirectKWay, SegregateBisection };

template <typename MeshType>
class AbstractAgglomerationModel;

namespace internal {
template <typename Dst, typename Src>
inline constexpr auto cast(const datastructure::CrsMap<Src, Src>& map) {
  if constexpr (std::is_same_v<Dst, Src>) {
    return map;
  } else {
    using Vec = std::vector<Dst>;
    return datastructure::CrsMap<Dst, Dst>(
        Vec{map.data().begin(), map.data().end()},
        Vec{map.indices().begin(), map.indices().end()});
  }
}

// Temp extract indexes
template <typename index_t>
std::vector<index_t> extractIndexes(
    const std::vector<index_t>& indicator, index_t id) {
  std::vector<index_t> result;

  for (index_t ocid = 0; ocid < indicator.size(); ++ocid) {
    if (indicator[ocid] == id) {
      result.push_back(ocid);
    }
  }
  return result;
}

template <typename VecType>
void checkEmptySets(const VecType& labels, size_t k) {
  bool empty_exists = false;
  for (size_t i = 0; i < k; i++) {
    bool visited = false;
    for (size_t j = 0; j < labels.size(); j++) {
      if (labels[j] == i) {
        visited = true;
      }
    }
    if (!visited) {
      empty_exists = true;
    }
  }
  if (empty_exists) {
    std::cerr << "WARNING: There are some empty labels" << std::endl;
  }
}

template <typename index_t>
datastructure::CrsMap<index_t, index_t> buildSubDual(
    const datastructure::CrsMap<index_t, index_t>& dual_map,
    const std::vector<index_t>& subset_idxs);

template <typename index_t>
void removeEmptySets(std::vector<index_t>& labels);

}  // namespace internal

template <typename MeshType>
class AbstractAgglomerationModel {
 public:
  using float_t = double;
  using index_t = int64_t;

  using IndVec = std::vector<index_t>;
  using MapType = datastructure::CrsMap<index_t, index_t>;
  using ParamType = std::variant<index_t, float_t>;
  using IndexTrackerType = datastructure::IndexTracker<index_t>;

  static constexpr index_t dim = MeshType::self_dim;

  virtual MeshType agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {}) = 0;

  std::vector<MeshType> agglomerateDataSet(
      const std::vector<MeshType>& meshes,
      MethodType method_type,
      ParamType params);

 protected:
  IndVec bisectSegregated(const MeshType& mesh, float_t mult_fact);

  IndVec invokeMethod(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {});  // Ref here

  virtual IndVec directKWay(
      const MeshType& mesh, const index_t k, const IndVec& subset = {}) = 0;

  IndVec multFactor(
      const MeshType& mesh,
      const float_t mult_fact,
      std::vector<IndVec>& parts,  // Ref here
      std::unique_ptr<IndexTrackerType> indicator = nullptr);

  IndVec bisectNRef(
      const MeshType& mesh,
      const index_t n_refs,
      const std::vector<IndVec>& parts);

  void bisectNRefRecursive(
      const MeshType& mesh,
      const index_t n_ref,
      const IndVec& subset,
      IndexTrackerType& indicator,
      index_t& max_id);

  virtual void bisectSubGraph(
      const MeshType& mesh,
      const IndVec& subgraph,
      IndexTrackerType& indicator,
      index_t new_id) = 0;

  void connectedComponents(
      const IndVec& subset, IndexTrackerType& indicator, index_t& max_id);

  void groupToBisection(
      const IndVec& subset,
      const IndVec& classes,
      IndexTrackerType& indicator,
      index_t new_id);

 protected:
  MapType m_dual_map;
};

extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

// A lot of writing ! Do i just put it somewhere else?
extern template datastructure::CrsMap<int32_t, int32_t>
internal::buildSubDual<int32_t>(
    const datastructure::CrsMap<int32_t, int32_t>&,
    const std::vector<int32_t>&);
extern template datastructure::CrsMap<int64_t, int64_t>
internal::buildSubDual<int64_t>(
    const datastructure::CrsMap<int64_t, int64_t>&,
    const std::vector<int64_t>&);

extern template void internal::removeEmptySets<int32_t>(
    std::vector<int32_t>& labels);

extern template void internal::removeEmptySets<int64_t>(
    std::vector<int64_t>& labels);
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_