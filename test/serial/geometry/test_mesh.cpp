// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <gtest/gtest.h>

#include <vector>

#include <boost/archive/text_iarchive.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <boost/serialization/array.hpp>
#include <boost/serialization/serialization.hpp>
#include <boost/serialization/vector.hpp>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, Mesh2D_OutputVTK) {
  datastructure::CrsMapUncompressed<int32_t> cell_vertices;
  cell_vertices.getRow(0) = {0, 2, 4, 5, 3, 1};
  cell_vertices.getRow(1) = {4, 6, 8, 9, 7, 5};
  const std::vector<Mesh2D<double, int32_t>::SelfPoint> vertices = {
      {0, 2}, {0, 5}, {3, 0}, {3, 7},  {6, 2},
      {6, 5}, {9, 0}, {9, 7}, {12, 2}, {12, 5}};
  const Mesh2D<double, int32_t> mesh(vertices, cell_vertices);
  MeshExporter exporter(mesh);
  exporter.save("test.vtu");
}

TEST(GeometryTest, Mesh2D_Serialize) {
  datastructure::CrsMapUncompressed<int32_t> cell_vertices;
  cell_vertices.getRow(0) = {0, 2, 4, 5, 3, 1};
  cell_vertices.getRow(1) = {4, 6, 8, 9, 7, 5};
  const std::vector<Mesh2D<double, int32_t>::SelfPoint> vertices = {
      {0, 2}, {0, 5}, {3, 0}, {3, 7},  {6, 2},
      {6, 5}, {9, 0}, {9, 7}, {12, 2}, {12, 5}};
  const Mesh2D<double, int32_t> mesh(vertices, cell_vertices);

  // Serialize
  {
    std::ofstream ofs("geometrytest.mesh2dserialize.vulpes", std::ios::binary);
    boost::archive::text_oarchive oa(ofs);
    oa << mesh;
  }

  // Deserialize
  {
    Mesh2D<double, int32_t> mesh_deserialized;
    std::ifstream ifs("geometrytest.mesh2dserialize.vulpes", std::ios::binary);
    boost::archive::text_iarchive ia(ifs);
    ia >> mesh_deserialized;
    EXPECT_EQ(mesh, mesh_deserialized);
  }
}
}  // namespace geometry
}  // namespace vulpes
