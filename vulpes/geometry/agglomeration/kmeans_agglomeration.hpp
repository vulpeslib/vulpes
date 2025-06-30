#ifndef VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_

#include <vector>

#include <Eigen/Dense>

#include "abs_agg_model.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum class AlgType : u_int32_t { Base, Parallel};

template <typename MeshType, AlgType Alg_t = AlgType::Base>
class KMeansAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using float_t = typename AbstractAgglomerationModel<MeshType>::float_t;
  using index_t = typename AbstractAgglomerationModel<MeshType>::index_t;

  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using MatType = Eigen::Matrix<float_t, MeshType::self_dim, Eigen::Dynamic>;

  static constexpr index_t dim = MeshType::self_dim;

  KMeansAgglomeration(
      size_t max_iter = 10e6,
      typename MeshType::float_t tol = 10e-6,
      size_t seed = 0)
      : m_max_iter(max_iter), m_tol(tol), m_seed(seed) {};

  std::vector<IndVec> bisectSubGraph(const IndVec& subset) override;
  void loadMesh(const MeshType& mesh) override;
  // std::vector<IndVec> directKWay(size_t k) override;

 private:
  Eigen::Matrix<float_t, dim, Eigen::Dynamic> m_barycenters_mat;
  size_t m_max_iter;
  float_t m_tol;
  size_t m_seed;
};

extern template class KMeansAgglomeration<Mesh2D<double, int32_t>, AlgType::Base>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
