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
#include <cstdint>
#include <functional>
#include <vector>

#include "voro++.hh"
#include "voro++_2d.hh"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief Computes a 2D Voronoi tessellation for a given set of points within a
 * bounding box.
 *
 * This function utilizes the Voro++ library to generate Voronoi cells in a 2D
 * space. Each generated Voronoi cell is passed to the provided callback
 * function for further processing.
 *
 * @param bbox A bounding box defined by two corner points. The array should
 * contain two `Point<double, 2>` values representing the lower-left and
 * upper-right corners.
 * @param points A vector of `Point<double, 2>` representing the coordinates of
 * the points for which the Voronoi diagram is to be computed.
 * @param cell_callback A function callback that is invoked for each generated
 * Voronoi cell. The callback function takes two parameters: the generated
 * `voro::voronoicell_neighbor_2d` and an integer representing the ID of the
 * cell.
 */
void voronoi2D(const std::array<Point<double, 2>, 2>& bbox,
               const std::vector<Point<double, 2>>& points,
               const std::function<void(voro::voronoicell_neighbor_2d& cell,
                                        int32_t id)>& cell_callback);

/**
 * @brief Computes a 3D Voronoi tessellation for a given set of points within a
 * bounding box.
 *
 * This function utilizes the Voro++ library to generate Voronoi cells in a 3D
 * space. Each generated Voronoi cell is passed to the provided callback
 * function for further processing.
 *
 * @param bbox A bounding box defined by two corner points. The array should
 * contain two `Point<double, 3>` values representing the lower-front-left and
 * upper-back-right corners.
 * @param points A vector of `Point<double, 3>` representing the coordinates of
 * the points for which the Voronoi diagram is to be computed.
 * @param cell_callback A function callback that is invoked for each generated
 * Voronoi cell. The callback function takes two parameters: the generated
 * `voro::voronoicell_neighbor` and an integer representing the ID of the cell.
 */
void voronoi3D(const std::array<Point<double, 3>, 2>& bbox,
               const std::vector<Point<double, 3>>& points,
               const std::function<void(voro::voronoicell_neighbor& cell,
                                        int32_t id)>& cell_callback);

/**
 * @brief Alias for the Voronoi cell type based on the dimensionality (2D or
 * 3D).
 *
 * This template alias defines the appropriate type of Voronoi cell (either 2D
 * or 3D) based on the provided dimensionality `Dim`. For `Dim == 2`, it
 * resolves to `voro::voronoicell_neighbor_2d`, and for `Dim == 3`, it resolves
 * to `voro::voronoicell_neighbor`.
 *
 * @tparam Dim Dimensionality of the Voronoi tessellation. Must be either 2
 * or 3.
 */
template <int32_t Dim, typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using VoronoiCell = std::conditional_t<Dim == 2, voro::voronoicell_neighbor_2d,
                                       voro::voronoicell_neighbor>;

/**
 * @brief Computes a Voronoi tessellation in either 2D or 3D space.
 *
 * This function is a general wrapper that selects between 2D and 3D Voronoi
 * tessellation based on the template parameter `Dim`. It calls either
 * `voronoi2D` or `voronoi3D` internally.
 *
 * @tparam Dim Dimensionality of the Voronoi tessellation. Must be either 2
 * or 3.
 * @param bbox A bounding box defined by two corner points. The array should
 * contain two `Point<double, Dim>` values representing the corners of the
 * bounding box.
 * @param points A vector of `Point<double, Dim>` representing the coordinates
 * of the points for which the Voronoi diagram is to be computed.
 * @param cell_callback A function callback that is invoked for each generated
 * Voronoi cell. The callback function takes two parameters: the generated
 * `VoronoiCell<Dim>` and an integer representing the ID of the cell.
 */
template <int32_t Dim, typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
void voronoi(const std::array<Point<double, Dim>, 2>& bbox,
             std::vector<Point<double, Dim>>& points,
             const std::function<void(VoronoiCell<Dim>& cell, int32_t id)>&
                 cell_callback) {
  if constexpr (Dim == 2) {
    voronoi2D(bbox, points, cell_callback);
  } else {
    voronoi3D(bbox, points, cell_callback);
  }
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_VORONOI_HPP_