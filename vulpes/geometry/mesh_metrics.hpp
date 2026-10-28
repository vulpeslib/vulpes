// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_GEOMETRY_MESH_METRICS_HPP_
#define VULPES_GEOMETRY_MESH_METRICS_HPP_

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief An enum that definies the indexes of various metrics in the global
 * metrics array.
 *
 */

enum MetricId : uint32_t {
  CircleRatioID = 0ULL,
  AreaPerimeterRatioID,
  UniformityFactorID,
  VolumeDifferenceID,
};

/**
 * @brief An enum that can be used to specify the metrics that we desire to be
 * computed
 *
 * This enum can be used with the bitwise operator to specify the metrics we
 * want the MeshMetrics object to compute. If we want to compute all the metrics
 * we can use the AllMetrics value
 *
 */

enum MetricsInitOptions : uint32_t {
  CircleRatio = (1ULL << CircleRatioID),
  AreaPerimeterRatio = (1ULL << AreaPerimeterRatioID),
  UniformityFactor = (1ULL << UniformityFactorID),
  VolumeDifference = (1ULL << VolumeDifferenceID),
  AllMetrics = 0xFFFFFFFFUL
};

using MetricsInitOptionsType = std::underlying_type_t<MetricsInitOptions>;

/**
 * @brief A class template that can be used to compute various mesh metrics
 * (CircleRatio, AreaToPerimeterRatio, UniformityRatio, VolumeDifference)
 *
 * The MeshMetrics class template provides methods to compute and access various
 * geometric quality metrics for each cell in a mesh, such as circle ratio,
 * area-to-perimeter ratio, uniformity factor, and volume difference.
 * The metrics to be computed can be selected on construction via the
 * MetricsInitOptions enum, allowing flexible and efficient analysis of mesh
 * quality. Metrics are computed using the cell class and are stored
 * internally for fast access. The class supports both 2D and 3D meshes, and is
 * compatible with different floating-point and index types.
 *
 * @tparam MeshType The particular mesh type on which the metrics have to be
 * computed on (e.g. Mesh2D<double, int32_t>, etc.)
 */

template <typename MeshType>
class MeshMetrics {
 public:
  using float_t = typename MeshType::float_t;
  using index_t = typename MeshType::index_t;

  using MetricsVec = std::vector<float_t>;
  using CellType = Cell<MeshType::self_dim, float_t, index_t>;

  static constexpr index_t dim = MeshType::self_dim;

  /**
   * @brief Construct a new Mesh Metrics object
   *
   * @param mesh A reference to the mesh we want to compute the metrics on
   * @param options A parameter that specifies the metrics we want initialized
   * on construction. If not specified it has value AllMetrics
   */
  explicit MeshMetrics(
      const MeshType& mesh,
      MetricsInitOptionsType options = MetricsInitOptions::AllMetrics);
  /**
   * @brief Getter for the vector of the cells' circle ratios
   */
  const MetricsVec& getCircleRatios() const;
  /**
   * @brief Getter for the vector of the cells' area to perimeter ratios
   */
  const MetricsVec& getAreaToPerimeterRatios() const;
  /**
   * @brief Getter for the vector of the cells' uniformity factors
   */
  const MetricsVec& getUniformityFactors() const;
  /**
   * @brief Getter for the vector of the cells' volume difference
   */
  const MetricsVec& getVolumeDifferences() const;
  /**
   * @brief Getter for the array of all the metrics
   */
  const std::array<MetricsVec, 4>& getMetrics() const;

  /**
   * @brief method used to compute the mesh circle ratios
   */

  void computeCircleRatios();
  /**
   * @brief method used to compute the mesh area to perimeter ratios
   */
  void computeAreaToPerimeterRatios();
  /**
   * @brief method used to compute the mesh uniformity factors
   */
  void computeUniformityFactors();
  /**
   * @brief method used to compute the mesh volume differences
   */
  void computeVolumeDifferences();

 private:
  const MeshType& m_mesh;
  const MetricsInitOptionsType m_options;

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
