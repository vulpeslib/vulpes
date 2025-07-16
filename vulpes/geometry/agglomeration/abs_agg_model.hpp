#ifndef VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
#define VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_

#include <algorithm>
#include <set>
#include <stdexcept>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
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
template <typename MeshType>
typename AbstractAgglomerationModel<MeshType>::IndVec extractIndexes(
    const typename AbstractAgglomerationModel<MeshType>::IndVec& indicator,
    typename AbstractAgglomerationModel<MeshType>::index_t id) {
  using index_t = typename AbstractAgglomerationModel<MeshType>::index_t;
  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;

  IndVec result;

  for (index_t ocid = 0; ocid < indicator.size(); ++ocid) {
    if (indicator[ocid] == id) {
      result.push_back(ocid);
    }
  }
  return result;
}

template <typename index_t>
datastructure::CrsMap<index_t, index_t> buildSubDual(
    const datastructure::CrsMap<index_t, index_t>& dual_map,
    const std::vector<index_t>& subset_idxs);

}  // namespace internal

template <typename MeshType>
class AbstractAgglomerationModel {
 public:
  using float_t = double;
  using index_t = int64_t;

  using IndVec = std::vector<index_t>;
  using MapType = datastructure::CrsMap<index_t, index_t>;
  using ParamType = std::variant<index_t, float_t>;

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
      const IndVec& subset = {});

  virtual IndVec directKWay(
      const MeshType& mesh, const index_t k, const IndVec& subset = {}) = 0;

  IndVec multFactor(
      const MeshType& mesh,
      const float_t mult_fact,
      std::vector<IndVec> subset = {},
      const IndVec& start_indicator = {});

  IndVec bisectNRef(
      const MeshType& mesh,
      const index_t n_refs,
      std::vector<IndVec> subset = {});

  void bisectNRefRecursive(
      const MeshType& mesh,
      const index_t n_ref,
      const IndVec& subset,
      IndVec& indicator,
      index_t& max_id);

  virtual void bisectSubGraph(
      const MeshType& mesh,
      const IndVec& subgraph,
      IndVec& indicator,
      index_t new_id) = 0;

  void connectedComponents(
      const IndVec& subset, IndVec& indicator, index_t& max_id);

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

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
