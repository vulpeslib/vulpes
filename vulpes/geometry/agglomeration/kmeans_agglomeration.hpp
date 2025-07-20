#ifndef VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_

#include <iostream>
#include <variant>
#include <vector>

#include <Eigen/Dense>

#include "abs_agg_model.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum class KMeansAlgType : u_int32_t { Base, Parallel };

template <typename MeshType>
class KMeansAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using ClassFloatType = typename AbstractAgglomerationModel<MeshType>::float_t;
  using ClassIndexType = typename AbstractAgglomerationModel<MeshType>::index_t;
  using MapType = typename AbstractAgglomerationModel<MeshType>::MapType;

  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;

  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using MatType =
      Eigen::Matrix<ClassFloatType, MeshType::self_dim, Eigen::Dynamic>;
  using IndexTrackerType =
      typename AbstractAgglomerationModel<MeshType>::IndexTrackerType;

  using ParamType = typename AbstractAgglomerationModel<MeshType>::ParamType;

  static constexpr ClassIndexType dim = MeshType::self_dim;

  KMeansAgglomeration(
      KMeansAlgType alg_t = KMeansAlgType::Parallel,
      size_t max_iter = 10e6,
      ClassFloatType tol = 10e-6,
      size_t seed = 0)
      : m_alg_t(alg_t), m_max_iter(max_iter), m_tol(tol), m_seed(seed) {};

  MeshType agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {}) override;

 private:
  void bisectSubGraph(
      const MeshType& mesh,
      const IndVec& subset,
      IndexTrackerType& indicator,
      ClassIndexType new_id) override;

  IndVec directKWay(
      const MeshType& mesh,
      const ClassIndexType k,
      const IndVec& subset = {}) override;

 private:
  bool m_compute_connected;
  MatType m_barycenters_mat;
  KMeansAlgType m_alg_t;
  size_t m_max_iter;
  float_t m_tol;
  size_t m_seed;
};

extern template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
// extern template class KMeansAgglomeration<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
