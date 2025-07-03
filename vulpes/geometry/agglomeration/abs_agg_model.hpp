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

  IndVec bisectNRef(
      const index_t n_refs,
      const MapType& dual_map,
      std::vector<IndVec> subset = {});

  std::vector<IndVec> multFactor(
      const float_t mult_fact, const MapType& dual_map, const IndVec& subset);

  virtual IndVec directKWay(const index_t k, const MapType& dual_map) = 0;

  // Forse rendere questa funzione pure virtual ha senso per mantere la lista di
  // parametri uniforme
  virtual MeshType agglomerate(
      const MeshType& mesh, MethodType method_type, ParamType params) = 0;

 protected:
  IndVec invokeMethod(
      const MapType& dual_map, MethodType method_type, ParamType params);

  std::vector<IndVec> bisectNRefRecursive(
      const index_t n_ref, const MapType& dual_map, const IndVec& subset);

  std::vector<IndVec> connectedComponents(
      const MapType& dual_map, const IndVec& subset);
  //Protrei aggiungere dual map all'interfaccia di bisect
  virtual std::vector<IndVec> bisectSubGraph(const IndVec& subgraph) = 0;
};

extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
