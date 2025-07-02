#ifndef VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_

#include <variant>
#include <vector>

#include <Eigen/Dense>

#include "abs_agg_model.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"




namespace vulpes {
namespace geometry {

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




enum class KMeansAlgType : u_int32_t { Base, Parallel };

template <typename MeshType>
class KMeansAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using ClassFloatType = typename AbstractAgglomerationModel<MeshType>::float_t;
  using ClassIndextType =
      typename AbstractAgglomerationModel<MeshType>::index_t;
  using MapType = typename AbstractAgglomerationModel<MeshType>::MapType;


  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;

  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using MatType =
      Eigen::Matrix<ClassFloatType, MeshType::self_dim, Eigen::Dynamic>;

    using ParamType = typename AbstractAgglomerationModel<MeshType>::ParamType;

  static constexpr ClassIndextType dim = MeshType::self_dim;

  KMeansAgglomeration(
      KMeansAlgType alg_t = KMeansAlgType::Parallel,
      size_t max_iter = 10e6,
      ClassFloatType tol = 10e-6,
      size_t seed = 0)
      : m_alg_t(alg_t), m_max_iter(max_iter), m_tol(tol), m_seed(seed) {};

  std::vector<IndVec> bisectSubGraph(const IndVec& subset) override;

  MeshType agglomerate(const MeshType& mesh, MethodType method_type, ParamType params) override;
  IndVec directKWay(const ClassIndextType k) override;

 private:
  MatType m_barycenters_mat;
  // std::variant<std::monostate, KMeansNaive<ClassFloatType, dim>,
  // ParallelKmeansElkan<ClassFloatType, dim>> m_kmeans;
  KMeansAlgType m_alg_t;
  size_t m_max_iter;
  float_t m_tol;
  size_t m_seed;
};


extern template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
//extern template class KMeansAgglomeration<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
