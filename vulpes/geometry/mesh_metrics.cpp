#include "vulpes/geometry/mesh_metrics.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
typename MeshMetrics<MeshType>::MetricsVec
MeshMetrics<MeshType>::getCircleRatios() const {
  constexpr auto options = CellInitDiameter | CellInitInscribedDiameter;
  MetricsVec circle_ratios;

  for (index_t i = 0; i < m_n_cells; i++) {
    // Costruct the i-th cell
    CellType cell(m_mesh, i, options);

    // Get the circumscribed circonference diameter
    float_t circum_circle_diam = cell.diameter();

    // Get the inscribed circonference diameter
    float_t inscribed_circle_diam = cell.inscribedDiameter();
    std::cout << "diam: " << circum_circle_diam << "\n inscr"
              << inscribed_circle_diam << "\n ratio "
              << inscribed_circle_diam / circum_circle_diam << std::endl;
    // Push back the ratio
    circle_ratios.push_back(inscribed_circle_diam / circum_circle_diam);
  }
  return circle_ratios;
};

template <typename MeshType>
typename MeshMetrics<MeshType>::MetricsVec
MeshMetrics<MeshType>::getAreaToPerimeterRatios() const {
  MetricsVec areas_to_perim_ratios;
  constexpr auto options = CellInitMeasure | CellInitFrontierMeasure;

  for (index_t i = 0; i < m_n_cells; i++) {
    CellType cell(m_mesh, i, options);

    float_t frontier_measure = cell.frontierMeasure();
    float_t measure = cell.measure();

    if constexpr (dim == 2) {
      areas_to_perim_ratios.push_back(
          (4 * std::numbers::pi * measure) /
          (frontier_measure * frontier_measure));
    } else if constexpr (dim == 3) {
      areas_to_perim_ratios.push_back(
          std::cbrt(
              (36 * std::numbers::pi * measure * measure) / frontier_measure));
    }
  }

  return areas_to_perim_ratios;
}

template <typename MeshType>
typename MeshMetrics<MeshType>::MetricsVec
MeshMetrics<MeshType>::getUniformityFactors() const {
  MetricsVec uniformity_ratios;
  constexpr CellInitOptions options = CellInitDiameter;

  for (index_t i = 0; i < m_n_cells; i++) {
    CellType cell(m_mesh, i, options);
    uniformity_ratios.push_back(cell.diameter());
  }

  float_t max_diameter =
      *(std::max_element(uniformity_ratios.begin(), uniformity_ratios.end()));

  std::transform(
      uniformity_ratios.begin(), uniformity_ratios.end(),
      uniformity_ratios.begin(),
      [max_diameter](float_t elem) { return elem / max_diameter; });

  return uniformity_ratios;
}

template <typename MeshType>
typename MeshMetrics<MeshType>::MetricsVec
MeshMetrics<MeshType>::getVolumeDifferences() const {
  MetricsVec volumes;
  constexpr CellInitOptions options = CellInitMeasure;

  for (index_t i = 0; i < m_n_cells; i++) {
    CellType cell(m_mesh, i, options);
    volumes.push_back(cell.measure());
  }

  float_t volume_hat =
      std::accumulate(volumes.begin(), volumes.end(), 0.0) / m_n_cells;

  std::transform(
      volumes.begin(), volumes.end(), volumes.begin(),
      [volume_hat](float_t elem) {
        return 1 / (1 + (std::abs(elem - volume_hat) / volume_hat));
      });

  return volumes;
}

template <typename MeshType>
std::vector<typename MeshMetrics<MeshType>::MetricsVec>
MeshMetrics<MeshType>::getMetrics() const {
  std::vector<MetricsVec> all_metrics;

  all_metrics.push_back(getCircleRatios());
  all_metrics.push_back(getAreaToPerimeterRatios());
  all_metrics.push_back(getUniformityFactors());
  all_metrics.push_back(getVolumeDifferences());

  return all_metrics;
}

// MeshType -> Mesh2D, Mesh3D
// float -> float, double
// index -> int32_t, int64_t, u_int_32_t, u_int64_t

// template class MeshMetrics<Mesh2D<float, int32_t>>;
// template class MeshMetrics<Mesh2D<float, int64_t>>;

template class MeshMetrics<Mesh2D<double, int32_t>>;
// template class MeshMetrics<Mesh2D<double, int64_t>>;

// template class MeshMetrics<Mesh3D<float, int32_t>>;
// template class MeshMetrics<Mesh3D<float, int64_t>>;

// template class MeshMetrics<Mesh3D<double, int32_t>>;
// template class MeshMetrics<Mesh3D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes
