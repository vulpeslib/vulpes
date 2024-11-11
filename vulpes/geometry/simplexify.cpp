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
int Triangulation::s_segmentlist[] = {
    0,   1,   1,   2,   2,   3,   3,   4,   4,   5,   5,   6,   6,   7,   7,
    8,   8,   9,   9,   10,  10,  11,  11,  12,  12,  13,  13,  14,  14,  15,
    15,  16,  16,  17,  17,  18,  18,  19,  19,  20,  20,  21,  21,  22,  22,
    23,  23,  24,  24,  25,  25,  26,  26,  27,  27,  28,  28,  29,  29,  30,
    30,  31,  31,  32,  32,  33,  33,  34,  34,  35,  35,  36,  36,  37,  37,
    38,  38,  39,  39,  40,  40,  41,  41,  42,  42,  43,  43,  44,  44,  45,
    45,  46,  46,  47,  47,  48,  48,  49,  49,  50,  50,  51,  51,  52,  52,
    53,  53,  54,  54,  55,  55,  56,  56,  57,  57,  58,  58,  59,  59,  60,
    60,  61,  61,  62,  62,  63,  63,  64,  64,  65,  65,  66,  66,  67,  67,
    68,  68,  69,  69,  70,  70,  71,  71,  72,  72,  73,  73,  74,  74,  75,
    75,  76,  76,  77,  77,  78,  78,  79,  79,  80,  80,  81,  81,  82,  82,
    83,  83,  84,  84,  85,  85,  86,  86,  87,  87,  88,  88,  89,  89,  90,
    90,  91,  91,  92,  92,  93,  93,  94,  94,  95,  95,  96,  96,  97,  97,
    98,  98,  99,  99,  100, 100, 101, 101, 102, 102, 103, 103, 104, 104, 105,
    105, 106, 106, 107, 107, 108, 108, 109, 109, 110, 110, 111, 111, 112, 112,
    113, 113, 114, 114, 115, 115, 116, 116, 117, 117, 118, 118, 119, 119, 120,
    120, 121, 121, 122, 122, 123, 123, 124, 124, 125, 125, 126, 126, 127, 127,
    0};

Triangulation::Triangulation(const qfree::Cell2D<Triangulation::float_t> &cell)
    : m_cell(cell) {
  m_in.numberofpoints = cell.vtxs.cols();
  m_in.numberofpointattributes = 0;
  // by triangle manual, this should be const
  m_in.pointlist = const_cast<Triangulation::float_t *>(cell.vtxs.data());
  m_in.pointattributelist = nullptr;
  m_in.pointmarkerlist = nullptr;
  m_in.segmentmarkerlist = nullptr;
  m_in.numberofsegments = m_in.numberofpoints;
  m_in.numberofholes = 0;
  m_in.numberofregions = 0;
  m_in.regionlist = nullptr;
  if (m_in.numberofpoints * 2 < sizeof(s_segmentlist)) {
    s_segmentlist[m_in.numberofpoints * 2 - 1] = 0;
    m_in.segmentlist = s_segmentlist;
  } else {
    m_segmentlist.reserve(m_in.numberofpoints * 2);
    m_segmentlist.push_back(0);
    for (int i = 1; i < m_in.numberofpoints; ++i) {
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

  const char *options[] = {"pzeqQ"};
  struct triangle::behavior b;
  if (!s_behavior_init) {
    // hacky workaround, in the C code the behavior is not initialized
    triangle::parsecommandline(1, options, &b);
    s_behavior_init = true;
  }
  triangle::triangulate(b, &m_in, &m_out, nullptr);

  m_point_list = std::make_unique<Eigen::Map<Eigen::Matrix2Xd>>(
      m_out.pointlist, 2, m_out.numberofpoints);
  m_triangle_list = std::make_unique<Eigen::Map<Eigen::Matrix3Xi>>(
      m_out.trianglelist, 3, m_out.numberoftriangles);
}

Triangulation::~Triangulation() {
  const auto size = m_in.numberofpoints;
  if (size * 2 < sizeof(s_segmentlist)) {
    s_segmentlist[size * 2 - 1] = size;
  }
  if (m_out.pointlist) triangle::trifree(m_out.pointlist);
  if (m_out.trianglelist) triangle::trifree(m_out.trianglelist);
  if (m_out.segmentlist) triangle::trifree(m_out.segmentlist);
  if (m_out.edgelist) triangle::trifree(m_out.edgelist);
  if (m_out.edgemarkerlist) triangle::trifree(m_out.edgemarkerlist);
  if (m_out.segmentmarkerlist) triangle::trifree(m_out.segmentmarkerlist);
  if (m_out.pointmarkerlist) triangle::trifree(m_out.pointmarkerlist);
  assert(!m_out.neighborlist);
}

}  // namespace geometry
}  // namespace vulpes