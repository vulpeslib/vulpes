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

#ifndef VULPES_GEOMETRY_VORONOI_HPP_
#define VULPES_GEOMETRY_VORONOI_HPP_

#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <vector>

#include "voro++.hh"
#include "voro++_2d.hh"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

void voronoi2D(
    const std::array<Point<double, 2>, 2>& bbox,
    const std::vector<Point<double, 2>>& points,
    const std::function<void(const voro::voronoicell_neighbor_2d& cell,
                             int32_t id)>& cell_callback) {
  constexpr int32_t particles_per_block = 16;
  const int32_t n =
      std::round(std::sqrt((double)points.size() / particles_per_block));
  voro::container_2d voro_container(bbox[0][0], bbox[1][0], bbox[0][1],
                                    bbox[1][1], n, n, false, false,
                                    particles_per_block);

  for (size_t i = 0; i < points.size(); i++) {
    voro_container.put(i, points[i][0], points[i][1]);
  }

  voro::c_loop_all_2d vl(voro_container);
  voro::voronoicell_neighbor_2d cell;
  if (vl.start()) {
    do
      if (voro_container.compute_cell(cell, vl)) {
        const int32_t id = voro_container.id[vl.ij][vl.q];
        cell_callback(cell, id);
      }
    while (vl.inc());
  }
}

void voronoi3D(const std::array<Point<double, 3>, 2>& bbox,
               const std::vector<Point<double, 3>>& points,
               const std::function<void(voro::voronoicell_neighbor& cell,
                                        int32_t id)>& cell_callback) {
  constexpr int32_t particles_per_block = 8;
  const int32_t n =
      std::round(std::cbrt((double)points.size() / particles_per_block));
  voro::container voro_container(bbox[0][0], bbox[1][0], bbox[0][1], bbox[1][1],
                                 bbox[0][2], bbox[1][2], n, n, n, false, false,
                                 false, particles_per_block);

  for (size_t i = 0; i < points.size(); i++) {
    voro_container.put(i, points[i][0], points[i][1], points[i][2]);
  }

  voro::c_loop_all vl(voro_container);
  voro::voronoicell_neighbor cell;
  if (vl.start()) {
    do
      if (voro_container.compute_cell(cell, vl)) {
        const int32_t id = voro_container.id[vl.ijk][vl.q];
        cell_callback(cell, id);
      }
    while (vl.inc());
  }
}

template <int32_t Dim, typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using VoronoiCell = std::conditional_t<Dim == 2, voro::voronoicell_neighbor_2d,
                                       voro::voronoicell_neighbor>;

template <int32_t Dim, typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
void voronoi(const std::array<Point<double, Dim>, 2>& bbox,
             std::vector<Point<double, Dim>>& points,
             const std::function<void(VoronoiCell<Dim>& cell,
                                      int32_t id)>& cell_callback) {
  if constexpr (Dim == 2) {
    voronoi2D(bbox, points, cell_callback);
  } else {
    voronoi3D(bbox, points, cell_callback);
  }
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_VORONOI_HPP_