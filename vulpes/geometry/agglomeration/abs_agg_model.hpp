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

 protected:
  IndVec bisectSegregated(const MeshType& mesh, float_t mult_fact);
  IndVec invokeMethod(
      const MeshType& mesh, MethodType method_type, ParamType params);

  // NOTE: TODO: directKWay must use connected components to assure
  // everything is connected (either here or in the child class)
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

  // --------------------------------------------------------------------------------
  // NOTE: this is exactly the MAGNET signature and implementation
  // it is fine but by reading the code I think we can do better!
  // Namely, I would like to suggest the following signature/implementation

  // virtual void bisectSubGraph(
  //   const MeshType& mesh, const IndVec& subgraph, IndVec& indicator,
  //   index_t new_id) = 0;

  // Here `indicator` is the old_to_new cell map,
  // it must have a size equal to the number of cells of the mesh
  // and it is the output of the method.
  // The idea is that is starts as a vector of zeros (one cell equal to the
  // mesh), then at each iteration we bisect the cell. In particular,
  // the cells indicated by `subgraph` must have all the same index each time
  // -- we do not actually check this but it should be a pre-requisite --
  // then these are split into two: one keep the old index, the other recive
  // as index `new_id` (which should be max_element(indicator) + 1)
  // we do not compute this, nor check it (since it is expensive), but it is
  // easy to keep track of it

  // Finally, for `indicator`, instead of `IndVec`
  // try to benchmark/profile also the new class `datastructure::IndexTracker`
  // it should be cheaper to extract elements with same index
  // however do this just as a second step.
  virtual std::vector<IndVec> bisectSubGraph(
      const MeshType& mesh, const IndVec& subgraph) = 0;

  // NOTE: TODO: see the above comment, this change accomdates for the one above
  // void connectedComponents(const IndVec& subset, IndVec &indicator, index_t
  // &new_id) `indicator` and `new_id` to write on in case components are not
  // connected
  std::vector<IndVec> connectedComponents(const IndVec& subset);

 protected:
  MapType m_dual_map;
};

extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
