// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/geometry/mesh_metrics.hpp"

#include <utility>

namespace vulpes {
namespace geometry {

template <typename MeshType>
MeshMetrics<MeshType>::MeshMetrics(
    const MeshType& mesh, MetricsInitOptionsType options)
    : m_mesh(mesh), m_options(options), m_n_cells(mesh.numCells()) {
  //-----------------------------------
  // Compute the necessary celle metrics
  //---------------------------------

  CellInitOptionsType cell_init_opt = 0ULL;

  if (options & MetricsInitOptions::CircleRatio) {
    cell_init_opt |= CellInitOptions::CellInitDiameter |
                     CellInitOptions::CellInitInscribedDiameter;
  }
  if (options & MetricsInitOptions::AreaPerimeterRatio) {
    cell_init_opt = cell_init_opt | CellInitOptions::CellInitMeasure;
  }
  if (options & MetricsInitOptions::UniformityFactor) {
    cell_init_opt = cell_init_opt | CellInitOptions::CellInitDiameter;
  }
  if (options & MetricsInitOptions::VolumeDifference) {
    cell_init_opt = cell_init_opt | CellInitOptions::CellInitMeasure;
  }

  //-------------------
  // Cell vector creation
  //----------------------

  for (index_t i = 0; i < m_n_cells; i++) {
    m_cells.emplace_back(m_mesh, i, cell_init_opt);
  }

  //----------------------
  // Metrics computation
  //------------------------

  if (options & MetricsInitOptions::CircleRatio) {
    computeCircleRatios();
  }
  if (options & MetricsInitOptions::AreaPerimeterRatio) {
    computeAreaToPerimeterRatios();
  }
  if (options & MetricsInitOptions::UniformityFactor) {
    computeUniformityFactors();
  }
  if (options & MetricsInitOptions::VolumeDifference) {
    computeVolumeDifferences();
  }
};

template <typename MeshType>
const typename MeshMetrics<MeshType>::MetricsVec&
MeshMetrics<MeshType>::getCircleRatios() const {
  assert(!m_all_metrics[MetricId::CircleRatioID].empty());
  // Should we fall back on computeCircleRatios??
  return m_all_metrics[MetricId::CircleRatioID];
};

template <typename MeshType>
void MeshMetrics<MeshType>::computeCircleRatios() {
  MetricsVec circle_ratios;

  if (!(m_options & MetricsInitOptions::CircleRatio)) {
    for (auto& cell : m_cells) {
      cell.computeMeasure(true);
      cell.computeCellDiameter();
      cell.computeInscribedDiameter();
    }
  }

  for (index_t i = 0; i < m_n_cells; i++) {
    float_t circum_circle_diam = m_cells[i].diameter();
    float_t inscribed_circle_diam = m_cells[i].inscribedDiameter();
    circle_ratios.push_back(inscribed_circle_diam / circum_circle_diam);
  }
  m_all_metrics[MetricId::CircleRatioID] = std::move(circle_ratios);
};

template <typename MeshType>
const typename MeshMetrics<MeshType>::MetricsVec&
MeshMetrics<MeshType>::getAreaToPerimeterRatios() const {
  assert(!m_all_metrics[MetricId::AreaPerimeterRatioID].empty());
  return m_all_metrics[MetricId::AreaPerimeterRatioID];
}

template <typename MeshType>
void MeshMetrics<MeshType>::computeAreaToPerimeterRatios() {
  MetricsVec areas_to_perim_ratios;

  if (!(m_options & MetricsInitOptions::AreaPerimeterRatio)) {
    for (auto& cell : m_cells) {
      cell.computeMeasure(false);
    }
  }

  for (index_t i = 0; i < m_n_cells; i++) {
    float_t frontier_measure = m_cells[i].frontierMeasure();
    float_t measure = m_cells[i].measure();

    if constexpr (dim == 2) {
      areas_to_perim_ratios.push_back(
          (4 * std::numbers::pi * measure) /
          (frontier_measure * frontier_measure));
    } else if constexpr (dim == 3) {
      areas_to_perim_ratios.push_back(std::cbrt(
          (36 * std::numbers::pi * measure * measure) / frontier_measure));
    }
  }

  m_all_metrics[MetricId::AreaPerimeterRatioID] =
      std::move(areas_to_perim_ratios);
}

template <typename MeshType>
const typename MeshMetrics<MeshType>::MetricsVec&
MeshMetrics<MeshType>::getUniformityFactors() const {
  assert(!m_all_metrics[MetricId::UniformityFactorID].empty());
  return m_all_metrics[MetricId::UniformityFactorID];
}

template <typename MeshType>
void MeshMetrics<MeshType>::computeUniformityFactors() {
  MetricsVec uniformity_ratios;

  if (!(m_options & MetricsInitOptions::UniformityFactor)) {
    for (auto& cell : m_cells) {
      cell.computeCellDiameter();
    }
  }

  for (index_t i = 0; i < m_n_cells; i++) {
    uniformity_ratios.push_back(m_cells[i].diameter());
  }

  float_t max_diameter =
      *(std::max_element(uniformity_ratios.begin(), uniformity_ratios.end()));

  std::transform(
      uniformity_ratios.begin(), uniformity_ratios.end(),
      uniformity_ratios.begin(),
      [max_diameter](float_t elem) { return elem / max_diameter; });

  m_all_metrics[MetricId::UniformityFactorID] = std::move(uniformity_ratios);
}

template <typename MeshType>
const typename MeshMetrics<MeshType>::MetricsVec&
MeshMetrics<MeshType>::getVolumeDifferences() const {
  assert(!m_all_metrics[MetricId::VolumeDifferenceID].empty());
  return m_all_metrics[MetricId::VolumeDifferenceID];
}

template <typename MeshType>
void MeshMetrics<MeshType>::computeVolumeDifferences() {
  MetricsVec volumes;

  if (!(m_options & MetricsInitOptions::VolumeDifference)) {
    for (auto& cell : m_cells) {
      cell.computeMeasure(false);
    }
  }

  for (index_t i = 0; i < m_n_cells; i++) {
    volumes.push_back(m_cells[i].measure());
  }

  float_t volume_hat =
      std::accumulate(volumes.begin(), volumes.end(), 0.0) / m_n_cells;

  std::transform(
      volumes.begin(), volumes.end(), volumes.begin(),
      [volume_hat](float_t elem) {
        return 1 / (1 + (std::abs(elem - volume_hat) / volume_hat));
      });

  m_all_metrics[MetricId::VolumeDifferenceID] = std::move(volumes);
};

template <typename MeshType>
const std::array<typename MeshMetrics<MeshType>::MetricsVec, 4>&
MeshMetrics<MeshType>::getMetrics() const {
  assert(
      !m_all_metrics[0].empty() && !m_all_metrics[1].empty() &&
      !m_all_metrics[2].empty() && !m_all_metrics[3].empty());
  return m_all_metrics;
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
