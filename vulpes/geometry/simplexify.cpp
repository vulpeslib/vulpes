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

#include "vulpes/geometry/simplexify.hpp"

#include <iostream>

namespace vulpes {
namespace geometry {

bool Triangulation::s_behavior_init = false;

Triangulation::Triangulation(
    const geometry::Cell2D<Triangulation::float_t>& cell)
    : m_cell(cell) {
  // initialization of data structure
  m_in.numberofpoints = cell.vtxs().cols();
  const int32_t npts = m_in.numberofpoints;
  m_in.numberofpointattributes = 0;
  // by triangle manual, this should be const
  m_in.pointlist = const_cast<Triangulation::float_t*>(cell.vtxs().data());
  m_in.pointattributelist = nullptr;
  m_in.pointmarkerlist = nullptr;
  m_in.segmentmarkerlist = nullptr;
  m_in.numberofsegments = m_in.numberofpoints;
  m_in.numberofholes = 0;
  m_in.numberofregions = 0;
  m_in.regionlist = nullptr;
  // if we have few points, avoid dynamic allocation and use static buffer
  if (npts * 2 < s_buffer_size) {
    m_static_segmentlist[npts * 2 - 1] = 0;
    m_in.segmentlist = m_static_segmentlist;
  } else {
    m_segmentlist.reserve(npts * 2);
    m_segmentlist.push_back(0);
    for (int32_t i = 1; i < npts; ++i) {
      m_segmentlist.push_back(i);
      m_segmentlist.push_back(i);
    }
    m_segmentlist.push_back(0);
    m_in.segmentlist = m_segmentlist.data();
  }

  m_out.pointlist = nullptr;
  m_out.pointattributelist = nullptr;
  m_out.pointmarkerlist = nullptr;
  m_out.trianglelist = nullptr;
  m_out.triangleattributelist = nullptr;
  m_out.neighborlist = nullptr;
  m_out.segmentlist = nullptr;
  m_out.segmentmarkerlist = nullptr;
  m_out.edgelist = nullptr;
  m_out.edgemarkerlist = nullptr;

  // set triangulation options
  static struct triangle::behavior b;
  if (!s_behavior_init) {
    // hacky workaround to set the options once
    // since in the C code `triangle::behavior` is not initialized
    //
    // triangulations options, refer to triangle manual for details
    // https://www.cs.cmu.edu/~quake/triangle.html
    const char* options[] = {"pzeqQ"};
    triangle::parsecommandline(1, options, &b);
    s_behavior_init = true;
  }

  // actual triangulation
  triangle::triangulate(b, &m_in, &m_out, nullptr);

  // build structured view to the triangle output
  m_point_list = std::make_unique<PointsViewType>(m_out.pointlist, 2,
                                                  m_out.numberofpoints);
  m_triangle_list = std::make_unique<SimplexesViewType>(
      m_out.trianglelist, 3, m_out.numberoftriangles);
  m_surface_segment_list = std::make_unique<SubsimplexesViewType>(
      m_in.segmentlist, 2, m_in.numberofpoints);
}

Triangulation::~Triangulation() {
  if (m_out.pointlist) {
    triangle::trifree(m_out.pointlist);
  }
  if (m_out.trianglelist) {
    triangle::trifree(m_out.trianglelist);
  }
  if (m_out.segmentlist) {
    triangle::trifree(m_out.segmentlist);
  }
  if (m_out.edgelist) {
    triangle::trifree(m_out.edgelist);
  }
  if (m_out.edgemarkerlist) {
    triangle::trifree(m_out.edgemarkerlist);
  }
  if (m_out.segmentmarkerlist) {
    triangle::trifree(m_out.segmentmarkerlist);
  }
  if (m_out.pointmarkerlist) {
    triangle::trifree(m_out.pointmarkerlist);
  }
  assert(!m_out.neighborlist);
}

tetgen::tetgenio::facet Tetrahedralization::s_facelist[] = {};
tetgen::tetgenio::polygon Tetrahedralization::s_polygons[] = {};

Tetrahedralization::Tetrahedralization(
    const geometry::Cell3D<float_t, int>& cell)
    : m_cell(cell),
      m_in(false) /*input does not own the memory, this class owns it*/ {
  // initialize input structure
  m_in.firstnumber = 0;
  m_in.numberofpoints = cell.vtxs().cols();
  // by tetgen manual, this should be const
  m_in.pointlist = const_cast<float_t*>(cell.vtxs().data());
  m_in.numberoffacets = cell.faces().size();
  tetgen::tetgenio::polygon* polygon_buffer = nullptr;
  // if we have few points, avoid dynamic allocation and use static buffer
  if (m_in.numberoffacets < s_static_buffer_size) {
    // WARNING: this is not thread-safe
    m_in.facetlist = s_facelist;
    polygon_buffer = s_polygons;
  } else {
    m_facelist.resize(m_in.numberoffacets);
    m_polygons.resize(m_in.numberoffacets);
    m_in.facetlist = m_facelist.data();
    polygon_buffer = m_polygons.data();
  }
  m_in.facetmarkerlist = nullptr;
  for (int32_t i = 0; i < m_in.numberoffacets; ++i) {
    tetgen::tetgenio::facet* f = &m_in.facetlist[i];
    f->numberofpolygons = 1;
    f->polygonlist = &polygon_buffer[i];
    f->numberofholes = 0;
    f->holelist = nullptr;
    tetgen::tetgenio::polygon* p = &f->polygonlist[0];
    p->numberofvertices = cell.faces()[i].size();
    // by tetgen manual, this should be const
    p->vertexlist = const_cast<int*>(cell.faces()[i].data());
  }

  // set options
  // see: https://wias-berlin.de/software/index.jsp?id=TetGen&lang=1
  tetgen::tetgenbehavior options;
  options.plc = 1;                 // -p
  options.zeroindex = 1;           // -z
  options.quality = 1;             // -q
  options.minratio = 2.0;          // -q#, 0.0.
  options.mindihedral = 3.5;       // -q/#, 5.0.
  options.opt_max_flip_level = 3;  // -O#, 3.
  options.opt_scheme = 7;          // -O/#, 7.
  options.opt_iterations = 3;      // -O//#, 3.

  // run tetrahedralize
  tetgen::tetrahedralize(&options, &m_in, &m_out);

  // map raw buffers to eigen
  m_point_list = std::make_unique<PointsViewType>(m_out.pointlist, 3,
                                                  m_out.numberofpoints);
  m_tetrahedra_list = std::make_unique<SimplexesViewType>(
      m_out.tetrahedronlist, 4, m_out.numberoftetrahedra);

  m_surface_triangle_list = std::make_unique<SubsimplexesViewType>(
      m_out.trifacelist, 3, m_out.numberoftrifaces);
}

}  // namespace geometry
}  // namespace vulpes
