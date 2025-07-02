#ifndef VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_

#include <vector>

#include <Eigen/Dense>

#include "abs_agg_model.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum class AlgType : u_int32_t { Base, Parallel };

class KMeansAgglomeration : public AbstractAgglomerationModel {
 public:
  using ClassFloatType = AbstractAgglomerationModel::float_t;
  using ClassIndextType = AbstractAgglomerationModel::index_t;

  using IndVec = AbstractAgglomerationModel::IndVec;
  using MatType = Eigen::Matrix<ClassFloatType, Eigen::Dynamic, Eigen::Dynamic>;

  KMeansAgglomeration(
      size_t max_iter = 10e6, ClassFloatType tol = 10e-6, size_t seed = 0)
      : m_max_iter(max_iter), m_tol(tol), m_seed(seed) {};


  std::vector<IndVec> bisectSubGraph(const IndVec& subset) override;

  template <typename MeshType, AlgType Alg_t>
  MeshType agglomerate(const MeshType& mesh);
  // std::vector<IndVec> directKWay(size_t k) override;

 private:
  Eigen::Matrix<ClassFloatType, Eigen::Dynamic, Eigen::Dynamic>
      m_barycenters_mat;
  size_t m_max_iter;
  float_t m_tol;
  size_t m_seed;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
