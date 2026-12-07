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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/geometry/simplexify.hpp"

#include <memory>
#include <vector>

#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

// triangulations options, refer to triangle manual for details
// https://www.cs.cmu.edu/~quake/triangle.html
// pzeqQ
const triangle::behavior Triangulation::s_triangle_default_options = []() {
  triangle::behavior options{};
  options.poly = 1;
  options.quality = 1;
  options.firstnumber = 0;
  options.edgesout = 1;
  options.quiet = 1;
  return options;
}();

Triangulation::Triangulation(
    const geometry::Cell2D<Triangulation::float_t>& cell,
    triangle::behavior options)
    : m_cell(cell), m_in(), m_out() {
  // initialization of data structure
  m_in.numberofpoints = static_cast<int>(cell.vtxs().cols());
  const int32_t npts = m_in.numberofpoints;
  const int32_t npts2 = 2 * npts;
  m_in.numberofpointattributes = 0;
  // by triangle manual, this should be const
  // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
  m_in.pointlist = const_cast<Triangulation::float_t*>(cell.vtxs().data());
  // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
  m_in.pointattributelist = nullptr;
  m_in.pointmarkerlist = nullptr;
  m_in.segmentmarkerlist = nullptr;
  m_in.numberofsegments = m_in.numberofpoints;
  m_in.numberofholes = 0;
  m_in.numberofregions = 0;
  m_in.regionlist = nullptr;
  // if we have few points, avoid dynamic allocation and use static buffer
  if (npts2 < s_buffer_size) {
    m_static_segmentlist[npts2 - 1] = 0;
    m_in.segmentlist = m_static_segmentlist;
  } else {
    m_segmentlist.reserve(npts2);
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

  const bool is_triangle = (m_in.numberofpoints == 3);

  // if it is a triangle we do not sub-triangulate it
  if (is_triangle) {
    m_point_list = std::make_unique<PointsViewType>(
        m_in.pointlist, 2, m_in.numberofpoints);
    // we use malloc to match the `free` done by the triangle library
    m_out.trianglelist = static_cast<int32_t*>(malloc(3 * sizeof(int32_t)));
    m_out.trianglelist[0] = 0;
    m_out.trianglelist[1] = 1;
    m_out.trianglelist[2] = 2;
    m_triangle_list =
        std::make_unique<SimplexesViewType>(m_out.trianglelist, 3, 1);
    m_surface_segment_list = std::make_unique<SubsimplexesViewType>(
        m_in.segmentlist, 2, m_in.numberofpoints);
    m_out.numberofpoints = 3;
    m_out.numberoftriangles = 1;
  } else {
    // actual triangulation
    triangle::triangulate(options, &m_in, &m_out, nullptr);

    // build structured view to the triangle output
    m_point_list = std::make_unique<PointsViewType>(
        m_out.pointlist, 2, m_out.numberofpoints);
    m_triangle_list = std::make_unique<SimplexesViewType>(
        m_out.trianglelist, 3, m_out.numberoftriangles);
    m_surface_segment_list = std::make_unique<SubsimplexesViewType>(
        m_in.segmentlist, 2, m_in.numberofpoints);

#ifndef NDEBUG
    // this property is used for boundary reconstruction
    // it is not guaranteed by the manual but seems experimentally true
    for (int32_t i = 0; i < m_in.numberofpoints * 2; ++i) {
      assert(m_in.pointlist[i] == m_out.pointlist[i]);
    }
#endif
  }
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
// set options
// see: https://wias-berlin.de/software/index.jsp?id=TetGen&lang=1
const tetgen::tetgenbehavior Tetrahedralization::s_tetgen_default_options =
    []() {
      tetgen::tetgenbehavior options;
      options.plc = 1;                 // -p
      options.zeroindex = 1;           // -z
      options.quality = 1;             // -q
      options.minratio = 2.0;          // -q#, 0.0.
      options.mindihedral = 3.5;       // -q/#, 5.0.
      options.opt_max_flip_level = 3;  // -O#, 3.
      options.opt_scheme = 7;          // -O/#, 7.
      options.opt_iterations = 3;      // -O//#, 3.
      options.quiet = 1;               // -Q
      return options;
    }();

Tetrahedralization::Tetrahedralization(
    const geometry::Cell3D<float_t, int>& cell,
    bool reconstruct_boundary,
    tetgen::tetgenbehavior options)
    : m_cell(cell),
      m_in(false) /*input does not own the memory, this class owns it*/ {
  // initialize input structure
  m_in.firstnumber = 0;
  m_in.numberofpoints = static_cast<int32_t>(cell.vtxs().cols());
  // by tetgen manual, this should be const
  // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
  m_in.pointlist = const_cast<float_t*>(cell.vtxs().data());
  // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
  m_in.numberoffacets = static_cast<int32_t>(cell.nfaces());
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
  if (reconstruct_boundary) {
    m_facetmarkerlist.resize(m_in.numberoffacets);
    std::iota(m_facetmarkerlist.begin(), m_facetmarkerlist.end(), 0);
    m_in.facetmarkerlist = m_facetmarkerlist.data();
  } else {
    m_in.facetmarkerlist = nullptr;
  }
  for (int32_t i = 0; i < m_in.numberoffacets; ++i) {
    tetgen::tetgenio::facet* f = &m_in.facetlist[i];
    f->numberofpolygons = 1;
    f->polygonlist = &polygon_buffer[i];
    f->numberofholes = 0;
    f->holelist = nullptr;
    tetgen::tetgenio::polygon* p = &f->polygonlist[0];
    p->numberofvertices = cell.faces()[i].size();
    // by tetgen manual, this should be const
    // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
    p->vertexlist = const_cast<int*>(cell.faces()[i].data());
    // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
  }

  const bool is_tetrahedra = (m_in.numberofpoints == 4);

  if (is_tetrahedra) {
    m_point_list = std::make_unique<PointsViewType>(m_in.pointlist, 3, 4);
    static const int32_t s_tetrahedronlist[] = {0, 1, 2, 3};
    m_tetrahedra_list =
        std::make_unique<SimplexesViewType>(s_tetrahedronlist, 4, 1);
    m_out.numberofpoints = 4;
    m_out.numberoftetrahedra = 1;
  } else {
    // run tetrahedralize
    tetgen::tetrahedralize(&options, &m_in, &m_out);

    // map raw buffers to eigen
    m_point_list = std::make_unique<PointsViewType>(
        m_out.pointlist, 3, m_out.numberofpoints);
    m_tetrahedra_list = std::make_unique<SimplexesViewType>(
        m_out.tetrahedronlist, 4, m_out.numberoftetrahedra);
  }

  if (reconstruct_boundary) {
    PROFILE(reconstructBoundaries());
  }
}

// reconstruct the triangulation of each face independently
void Tetrahedralization::reconstructBoundaries() {
  const bool is_tetrahedra = (m_in.numberofpoints == 4);
  if (is_tetrahedra) {
    m_num_subfaces_per_face.resize(4, 1);
    m_faces_subsimplexes =
        decltype(m_faces_subsimplexes)::Map(m_cell.faces().data().data(), 3, 4);

    m_num_subfaces_per_face_cumsum.resize(5);
    std::iota(
        m_num_subfaces_per_face_cumsum.begin(),
        m_num_subfaces_per_face_cumsum.end(), 0);
  } else {
    const int32_t n_faces = m_cell.nfaces();
    m_num_subfaces_per_face.resize(n_faces);
    m_faces_subsimplexes.resize(3, m_out.numberoftrifaces);

    // build the cumsum vector
    m_num_subfaces_per_face_cumsum.resize(m_num_subfaces_per_face.size() + 1);
    m_num_subfaces_per_face_cumsum[0] = 0;
    for (int32_t triface_id = 0; triface_id < m_out.numberoftrifaces;
         ++triface_id) {
      const auto face_id = m_out.trifacemarkerlist[triface_id];
      m_num_subfaces_per_face[face_id]++;
    }
    for (std::size_t i = 0; i < m_num_subfaces_per_face.size(); ++i) {
      m_num_subfaces_per_face_cumsum[i + 1] =
          m_num_subfaces_per_face_cumsum[i] + m_num_subfaces_per_face[i];
    }

    // build m_faces_subsimplexes in **output** enumeration
    // using the face markers
    std::vector<int32_t> curr_number_of_trifaces_in_face(n_faces, 0);
    for (int32_t triface_id = 0; triface_id < m_out.numberoftrifaces;
         ++triface_id) {
      const auto face_id = m_out.trifacemarkerlist[triface_id];
      for (int32_t d = 0; d < 3; ++d) {
        const auto offset = m_num_subfaces_per_face_cumsum[face_id] +
                            curr_number_of_trifaces_in_face[face_id];
        m_faces_subsimplexes(d, offset) = m_out.trifacelist[3 * triface_id + d];
      }
      curr_number_of_trifaces_in_face[face_id]++;
    }
  }
}

}  // namespace geometry
}  // namespace vulpes
