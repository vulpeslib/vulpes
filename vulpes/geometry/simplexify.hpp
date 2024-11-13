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

#ifndef VULPES_GEOMETRY_SIMPLEXIFY_HPP_
#define VULPES_GEOMETRY_SIMPLEXIFY_HPP_

#include <tetgen.h>
#include <triangle.h>

#include <Eigen/Core>
#include <memory>

#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

class Triangulation {
 public:
  using float_t = triangle::REAL;
  static constexpr int static_buffer_size = 256;

  explicit Triangulation(const geometry::Cell2D<float_t> &cell);
  ~Triangulation();

  int getNumTriangles() const { return m_out.numberoftriangles; }
  int getNumPoints() const { return m_out.numberofpoints; }
  const Eigen::Map<const Eigen::Matrix2Xd> &getPointList() const {
    return *m_point_list;
  }
  const Eigen::Map<const Eigen::Matrix3Xi> &getTriangleList() const {
    return *m_triangle_list;
  }

 protected:
  const geometry::Cell2D<float_t> &m_cell;

  struct triangle::triangulateio m_in;
  struct triangle::triangulateio m_out;

  std::vector<int> m_segmentlist;
  static int s_segmentlist[static_buffer_size];
  static bool s_behavior_init;

  std::unique_ptr<Eigen::Map<const Eigen::Matrix2Xd>> m_point_list;
  std::unique_ptr<Eigen::Map<const Eigen::Matrix3Xi>> m_triangle_list;
};

class Tetrahedralization {
 public:
  using float_t = tetgen::REAL;
  static constexpr int static_buffer_size = 256;

  explicit Tetrahedralization(const geometry::Cell3D<float_t, int> &cell);

  int getNumPoints() const { return m_out.numberofpoints; }
  int getNumTetrahedra() const { return m_out.numberoftetrahedra; }
  const Eigen::Map<const Eigen::Matrix3Xd> &getPointList() const {
    return *m_point_list;
  }
  const Eigen::Map<const Eigen::Matrix4Xi> &getTetrahedronList() const {
    return *m_tetrahedra_list;
  }

 protected:
  const geometry::Cell3D<float_t, int> &m_cell;

  tetgen::tetgenio m_in;
  tetgen::tetgenio m_out;

  std::vector<tetgen::tetgenio::facet> m_facelist;
  std::vector<tetgen::tetgenio::polygon> m_polygons;
  static tetgen::tetgenio::facet s_facelist[static_buffer_size];
  static tetgen::tetgenio::polygon s_polygons[static_buffer_size];

  std::unique_ptr<Eigen::Map<const Eigen::Matrix3Xd>> m_point_list;
  std::unique_ptr<Eigen::Map<const Eigen::Matrix4Xi>> m_tetrahedra_list;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_SIMPLEXIFY_HPP_
