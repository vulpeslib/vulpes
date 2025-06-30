#ifndef VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
#define VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_

#include <algorithm>
#include <set>
#include <stdexcept>
#include <vector>

#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum MethodType { BisectNRef };

template <typename MeshType>
class AbstractAgglomerationModel {
 public:
  using float_t = typename MeshType::float_t;
  using index_t = typename MeshType::index_t;

  using IndVec = std::vector<index_t>;
  using MapType = typename MeshType::DualMap;

  static constexpr index_t dim = MeshType::self_dim;

  MeshType& agglomerate(const MethodType& method, index_t n_ref);
  IndVec bisectNRef(const index_t n_refs, std::vector<IndVec> subset = {});

  /*
    Implementare
    - bisect
    - bisectMultFact
    - direct k way??
    - agglomerate database?
  */

 protected:
  std::vector<IndVec> bisectNRefRecursive(index_t n_ref, IndVec subset);
  std::vector<IndVec> connectedComponents(IndVec subset);

  virtual void loadMesh(const MeshType& mesh);
  // virtual void loadMeshDatabase(const MeshType& meshes);

  //TODO const qualifier with the const cast
  virtual std::vector<IndVec> bisectSubGraph(IndVec& subgraph) = 0;

 protected:
  MeshType m_mesh;
  MeshType m_agg_mesh;

  index_t m_n_cells;
  MapType m_dual_map;
  // const std::vector<MeshType>& m_mesh_database;
};

/*
  float_t -> float, double
  index_t -> int32_t, int64_t
  mesh_dim -> 2, 3
*/

// extern template class AbstractAgglomerationModel<Mesh2D<float,int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<float,int64_t>>;

extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double,int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
