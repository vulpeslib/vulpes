#ifndef VULPES_GEOMETRY_MESH_METRICS_HPP_
#define VULPES_GEOMETRY_MESH_METRICS_HPP_

#include <cmath>
#include <numbers>
#include <vector>

#include "cell.hpp"
#include "mesh.hpp"

namespace vulpes {
namespace geometry {

enum class MetricInitOption : u_int32_t {
  CircleRatio,
  AreaPerimeterRatio,
  UniformityFactor,
  VolumeDifference
};

template <typename MeshType>
class MeshMetrics {
 public:
  using float_t = typename MeshType::float_t;
  using index_t = typename MeshType::index_t;

  using MetricsVec = std::vector<float_t>;
  using CellType = std::conditional_t<MeshType::self_dim == 2, Cell2D<float_t, index_t>, Cell3D<float_t, index_t>>;

  static constexpr index_t dim = MeshType::self_dim;

  MeshMetrics(const MeshType& mesh)
      : m_mesh(mesh), m_n_cells(mesh.numCells()) {};

  MetricsVec getCircleRatios() const;
  MetricsVec getAreaToPerimeterRatios() const;
  MetricsVec getUniformityFactors() const;
  MetricsVec getVolumeDifferences() const;
  std::vector<MetricsVec> getMetrics() const;

 private:
  const MeshType& m_mesh;
  const index_t m_n_cells;
};

//MeshType -> Mesh2D, Mesh3D
//float -> float, double
//index -> int32_t, int64_t, u_int_32_t, u_int64_t

//extern template class MeshMetrics<Mesh2D<float, int32_t>>;
//extern template class MeshMetrics<Mesh2D<float, int64_t>>;

extern template class MeshMetrics<Mesh2D<double, int32_t>>;
//extern template class MeshMetrics<Mesh2D<double, int64_t>>;

//extern template class MeshMetrics<Mesh3D<float, int32_t>>;
//extern template class MeshMetrics<Mesh3D<float, int64_t>>;

//extern template class MeshMetrics<Mesh3D<double, int32_t>>;
//extern template class MeshMetrics<Mesh3D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_METRICS_HPP_
