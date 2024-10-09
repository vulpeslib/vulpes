// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#ifndef VULPES_GEOMETRY_MESH_QUALITY_HPP_
#define VULPES_GEOMETRY_MESH_QUALITY_HPP_

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>

#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

namespace {
template <typename FloatType>
struct Statistics {
  FloatType mean;
  FloatType median;
  FloatType min;
  FloatType max;
  FloatType std_dev;
};

template <typename FloatType>
std::ostream& operator<<(std::ostream& os, const Statistics<FloatType>& stats) {
  os << "Min:    " << stats.min << "\n"
     << "Median: " << stats.median << "\n"
     << "Max:    " << stats.max << "\n"
     << "Mean:   " << stats.mean << "\n"
     << "StdDev: " << stats.std_dev << "\n";
  return os;
}

template <typename FloatType>
Statistics<FloatType> calculateStatistics(std::vector<FloatType> data) {
  constexpr FloatType nan = std::numeric_limits<FloatType>::quiet_NaN();
  Statistics<FloatType> stats = {
      .mean = nan, .median = nan, .min = nan, .max = nan, .std_dev = nan};

  if (data.empty()) {
    return stats;
  }

  FloatType sum = 0.0;
  stats.min = data[0];
  stats.max = data[0];

  // Calculate mean, min, and max in one pass
  for (const FloatType& value : data) {
    sum += value;
    if (value < stats.min) stats.min = value;
    if (value > stats.max) stats.max = value;
  }

  stats.mean = sum / data.size();

  // Find the median (need copy to change data order)
  size_t size = data.size();
  std::nth_element(data.begin(), data.begin() + size / 2, data.end());

  if (size % 2 == 0) {
    std::nth_element(data.begin(), data.begin() + size / 2 - 1, data.end());
    stats.median = (data[size / 2] + data[size / 2 - 1]) / 2.0;
  } else {
    stats.median = data[size / 2];
  }

  // Calculate standard deviation
  FloatType variance_sum = 0.0;
  for (const FloatType& value : data) {
    variance_sum += (value - stats.mean) * (value - stats.mean);
  }
  stats.std_dev = std::sqrt(variance_sum / data.size());

  return stats;
}
}  // namespace

template <typename FloatType>
struct MeshQuality {
  explicit MeshQuality(const std::vector<FloatType>& cell_facet_discrepancy,
                       const std::vector<FloatType>& facet_measure,
                       const std::vector<FloatType>& volume_measure,
                       const std::vector<FloatType>& centroid_distance_ratio)
      : cell_facet_discrepancy_stats(
            calculateStatistics(cell_facet_discrepancy)),
        facet_measure_stats(calculateStatistics(facet_measure)),
        volume_measure_stats(calculateStatistics(volume_measure)),
        centroid_distance_ratio_stats(
            calculateStatistics(centroid_distance_ratio)) {}

  const Statistics<FloatType> cell_facet_discrepancy_stats;
  const Statistics<FloatType> facet_measure_stats;
  const Statistics<FloatType> volume_measure_stats;
  const Statistics<FloatType> centroid_distance_ratio_stats;
};

template <typename FloatType>
std::ostream& operator<<(std::ostream& os,
                         const MeshQuality<FloatType>& stats) {
  os << "Facets discrepancy (in cell):\n";
  os << stats.cell_facet_discrepancy_stats;
  os << "------------------------------------\n";
  os << "Facets measure:\n";
  os << stats.facet_measure_stats;
  os << "------------------------------------\n";
  os << "Cell measure:\n";
  os << stats.volume_measure_stats;
  os << "------------------------------------\n";
  os << "Centroid distance ratio:\n";
  os << stats.centroid_distance_ratio_stats;
  os << "------------------------------------\n";
  return os;
}

// template <typename FloatType, typename IndexType, IndexType Dim,
//           typename MeshType>
// MeshQuality<FloatType> computeMeshQuality(
//     const MeshBase<FloatType, IndexType, Dim, Dim, MeshType>& mesh) {
//   std::vector<FloatType> facet_measures;
//   std::vector<FloatType> volume_measures;
//   std::vector<FloatType> cell_facet_discrepancy;
//   std::vector<FloatType> centroid_distance_ratio;

//   for (IndexType ci = 0; ci < mesh.ncells(); ++ci) {
//     if constexpr (Dim == 2) {
//     } else {
//       static_assert(false);
//     }
//   }

//   return MeshQuality(cell_facet_discrepancy, facet_measures, volume_measures,
//                      centroid_distance_ratio);
// }

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_QUALITY_HPP_