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

namespace vulpes {
namespace geometry {

class Triangulation {
 public:
  using float_t = triangle::REAL;
  explicit Triangulation(const qfree::Cell2D<float_t> &cell);
  ~Triangulation();

  int getNumTriangles() const { return m_out.numberoftriangles; }
  int getNumPoints() const { return m_out.numberofpoints; }
  const Eigen::Map<Eigen::Matrix2Xd> &getPointList() const {
    return *m_point_list;
  }
  const Eigen::Map<Eigen::Matrix3Xi> &getTriangleList() const {
    return *m_triangle_list;
  }

 protected:
  std::vector<int> m_segmentlist;
  const qfree::Cell2D<float_t> &m_cell;
  struct triangle::triangulateio m_in;
  struct triangle::triangulateio m_out;
  std::unique_ptr<Eigen::Map<Eigen::Matrix2Xd>> m_point_list;
  std::unique_ptr<Eigen::Map<Eigen::Matrix3Xi>> m_triangle_list;

  static bool s_behavior_init;
  static int s_segmentlist[256];
};

class Tetrahedralization {
 public:
  using float_t = tetgen::REAL;
  explicit Tetrahedralization(const qfree::Cell3D<float_t, int> &cell)
      : m_cell(cell) {
    m_in.firstnumber = 0;
    m_in.numberofpoints = cell.coords.size();
    // by tetgen manual, this should be const
    m_in.pointlist = const_cast<double *>(cell.coords[0].data());

    m_in.numberoffacets = cell.faces.size();

    tetgen::tetgenio::facet *f;
    tetgen::tetgenio::polygon *p;
    m_facelist.resize(m_in.numberoffacets);
    m_polygons.resize(m_in.numberoffacets);
    m_in.facetlist = m_facelist.data();
    m_in.facetmarkerlist = nullptr;

    for (int i = 0; i < m_in.numberoffacets; ++i) {
      f = &m_in.facetlist[i];
      f->numberofpolygons = 1;
      f->polygonlist = &m_polygons[i];
      f->numberofholes = 0;
      f->holelist = nullptr;
      p = &f->polygonlist[0];
      p->numberofvertices = cell.faces[i].size();
      p->vertexlist = const_cast<int *>(cell.faces[i].data());
    }

    tetgen::tetgenbehavior options;
    options.plc = 1;                 // -p
    options.zeroindex = 1;           // -z
    options.quality = 1;             // -q
    options.minratio = 2.0;          // -q#, 0.0.
    options.mindihedral = 3.5;       // -q/#, 5.0.
    options.opt_max_flip_level = 3;  // -O#, 3.
    options.opt_scheme = 7;          // -O/#, 7.
    options.opt_iterations = 3;      // -O//#, 3.
    tetgen::tetrahedralize(&options, &m_in, &m_out);
  }

 protected:
  const qfree::Cell3D<double, int> &m_cell;

  std::vector<tetgen::tetgenio::facet> m_facelist;
  std::vector<tetgen::tetgenio::polygon> m_polygons;

  tetgen::tetgenio m_in;
  tetgen::tetgenio m_out;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_SIMPLEXIFY_HPP_
