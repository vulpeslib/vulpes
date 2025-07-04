#ifndef VULPES_GEOMETRY_MESH_METRICS_HPP_
#define VULPES_GEOMETRY_MESH_METRICS_HPP_

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "cell.hpp"
#include "mesh.hpp"

namespace vulpes {
namespace geometry {

enum MetricId : uint32_t {
  CircleRatioID = 0ULL,
  AreaPerimeterRatioID,
  UniformityFactorID,
  VolumeDifferenceID,
};

enum MetricsInitOptions : uint32_t {
  CircleRatio = (1ULL << CircleRatioID),
  AreaPerimeterRatio = (1ULL << AreaPerimeterRatioID),
  UniformityFactor = (1ULL << UniformityFactorID),
  VolumeDifference = (1ULL << VolumeDifferenceID),
  AllMetrics = 0xFFFFFFFFUL
};

template <typename MeshType>
class MeshMetrics {
 public:
  using float_t = typename MeshType::float_t;
  using index_t = typename MeshType::index_t;

  using MetricsVec = std::vector<float_t>;
  using CellType = Cell<MeshType::self_dim, float_t, index_t>;

  static constexpr index_t dim = MeshType::self_dim;

  MeshMetrics(
      const MeshType& mesh,
      MetricsInitOptions options = MetricsInitOptions::AllMetrics);

  const MetricsVec& getCircleRatios() const;
  const MetricsVec& getAreaToPerimeterRatios() const;
  const MetricsVec& getUniformityFactors() const;
  const MetricsVec& getVolumeDifferences() const;

  const std::array<MetricsVec, 4>& getMetrics() const;

  void computeCircleRatios();
  void computeAreaToPerimeterRatios();
  void computeUniformityFactors();
  void computeVolumeDifferences();

 private:
  const MeshType& m_mesh;
  const MetricsInitOptions m_options;

  const index_t m_n_cells;
  std::vector<CellType> m_cells;

  std::array<MetricsVec, 4> m_all_metrics;
};

// MeshType -> Mesh2D, Mesh3D
// float -> float, double
// index -> int32_t, int64_t, u_int_32_t, u_int64_t

// extern template class MeshMetrics<Mesh2D<float, int32_t>>;
// extern template class MeshMetrics<Mesh2D<float, int64_t>>;

extern template class MeshMetrics<Mesh2D<double, int32_t>>;
// extern template class MeshMetrics<Mesh2D<double, int64_t>>;

// extern template class MeshMetrics<Mesh3D<float, int32_t>>;
// extern template class MeshMetrics<Mesh3D<float, int64_t>>;

// extern template class MeshMetrics<Mesh3D<double, int32_t>>;
// extern template class MeshMetrics<Mesh3D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_METRICS_HPP_
