#ifndef VULPES_GEOMETRY_AGGLOMERATION_PARMETIS_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_PARMETIS_HPP_

#include <parmetis.h>

#include <stdexcept>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/agglomeration/abs_agg_model.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
class ParmetisAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using ClassFloatType = typename AbstractAgglomerationModel<MeshType>::float_t;
  using ClassIndexType = typename AbstractAgglomerationModel<MeshType>::index_t;
  using MapType = typename AbstractAgglomerationModel<MeshType>::MapType;

  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;
  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using IndexTrackerType =
      typename AbstractAgglomerationModel<MeshType>::IndexTrackerType;

  using ParamType = typename AbstractAgglomerationModel<MeshType>::ParamType;

  static constexpr ClassIndexType dim = MeshType::self_dim;

  ParmetisAgglomeration() = default;

  MeshType agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {}) override;

 private:
  IndVec directKWay(
      const MeshType& mesh,
      const ClassIndexType k,
      const IndVec& subset = {}) override;

  void bisectSubGraph(
      const MeshType& mesh,
      const IndVec& subset,
      IndexTrackerType& indicator,
      ClassIndexType new_id) override;

 private:
  bool m_compute_connected = false;
};

extern template class ParmetisAgglomeration<Mesh2D<double, int32_t>>;
// extern template class ParmetisAgglomeration<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_PARMETIS_HPP_
