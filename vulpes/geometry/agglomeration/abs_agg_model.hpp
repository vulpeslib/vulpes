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

namespace internal {
template <typename Dst, typename Src>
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
      const MeshType& mesh, MethodType method_type, ParamType params) = 0;

  std::vector<MeshType> agglomerateDataSet(
      const std::vector<MeshType>& meshes,
      MethodType method_type,
      ParamType params);
  /*
    MeshType coarsen(
        const MeshType& mesh,
        MethodType method_type,
        ParamType params,
        IndVec subset);
  */

  MeshType bisectSegregated(const MeshType& mesh, float_t mult_fact);

 protected:
  IndVec invokeMethod(
      const MeshType& mesh, MethodType method_type, ParamType params);

  virtual IndVec directKWay(const MeshType& mesh, const index_t k) = 0;

  IndVec multFactor(
      const MeshType& mesh,
      const float_t mult_fact,
      std::vector<IndVec> subset = {});

  IndVec bisectNRef(
      const MeshType& mesh,
      const index_t n_refs,
      std::vector<IndVec> subset = {});

  std::vector<IndVec> bisectNRefRecursive(
      const MeshType& mesh, const index_t n_ref, const IndVec& subset);

  std::vector<IndVec> connectedComponents(const IndVec& subset);

  virtual std::vector<IndVec> bisectSubGraph(
      const MeshType& mesh, const IndVec& subgraph) = 0;

 protected:
  MapType m_dual_map;
};

extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
