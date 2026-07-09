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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

#ifndef TEST_SERIAL_GEOMETRY_VTK_OUTPUT_TEST_MESH_HPP_
#define TEST_SERIAL_GEOMETRY_VTK_OUTPUT_TEST_MESH_HPP_

#include <cstddef>
#include <cstdint>

#include "vulpes/geometry/mesh.hpp"

namespace vulpes::test::vtk_output {

using BaselineMesh = geometry::Mesh2D<double, int32_t>;

inline constexpr int kRequiredMpiSize = 2;
inline constexpr std::size_t kMinSubmeshElements = 4;
inline constexpr double kCoordinateTolerance = 1.0e-12;

inline BaselineMesh makeMesh() {
  return geometry::mesh2d::rectangle<double, int32_t>(
      {0.0, 0.0}, {2.0, 1.0}, {4, 2}, false);
}

inline BaselineMesh makePeriodicMesh() {
  return geometry::mesh2d::rectangle_periodic<double, int32_t>(
      {0.0, 0.0}, {2.0, 2.0}, {4, 4}, false);
}

}  // namespace vulpes::test::vtk_output

#endif  // TEST_SERIAL_GEOMETRY_VTK_OUTPUT_TEST_MESH_HPP_
