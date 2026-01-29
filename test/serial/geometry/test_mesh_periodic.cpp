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

// Author: Pedro Peixoto <ppeixoto@usp.br>

// ----------------------------------------------------------------------
// Test: periodic mesh reader
// mesh read + close/open periodic topology + roundtrip check
// ----------------------------------------------------------------------

#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <string>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace vulpes {
namespace geometry {

TEST(MeshPeriodic, ReadCloseOpenRoundtrip) {
  // use test fixture data under the repository test data folder
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string basepath = parent_path.string() + "/../../data/";
  std::cout << "Basepath: " << basepath << std::endl;

  const std::string path = basepath + "mesh/periodic_mesh_voronoi.vtu";

  // Read mesh (should contain ghosts)
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(path);

  // Basic checks
  const auto& md = mesh.getMetadata();
  EXPECT_TRUE(md.ints.find("NumVertices") != md.ints.end());
  EXPECT_TRUE(md.ints.find("NumCells") != md.ints.end());

  // Ensure point-data Index tag exists on vertices
  const auto& vtx_tags =
      mesh.getMeshTags().tags[Mesh2D<double, int32_t>::VtxEnty];
  EXPECT_TRUE(vtx_tags.find("Index") != vtx_tags.end());
  const auto& index_tag = vtx_tags.at("Index");
  EXPECT_GT(index_tag.size(), 0);

  // Close periodic topology (should remove ghosts from vertex list)
  Mesh2D<double, int32_t> mesh_closed = mesh2d::closePeriodicTopology(mesh);

  // After closing, NumVertices must refer to number without ghosts
  const auto& md_closed = mesh_closed.getMetadata();
  EXPECT_TRUE(md_closed.ints.find("NumVertices") != md_closed.ints.end());
  const int32_t nbase = md_closed.ints.at("NumVertices").front();
  EXPECT_GT(nbase, 0);

  // The closed mesh should have a preserved mapping in cell tags
  const auto& cell_tags =
      mesh_closed.getMeshTags().tags[Mesh2D<double, int32_t>::CellEnty];
  EXPECT_TRUE(
      cell_tags.find("CellToVtxMap_with_ghosts_data") != cell_tags.end());
  EXPECT_TRUE(
      cell_tags.find("CellToVtxMap_with_ghosts_indices") != cell_tags.end());

  // Check that all cells in the closed mesh have positive measures
  for (int32_t cid = 0; cid < mesh_closed.numCells(); ++cid) {
    Cell2D<double, int32_t> cell(mesh_closed, cid, CellInitMeasure);
    const double area = cell.measure();
    EXPECT_GT(area, 0.0) << "Cell " << cid
                         << " has non-positive area: " << area;
  }

  // Re-open the periodic topology
  Mesh2D<double, int32_t> mesh_reopened =
      mesh2d::openPeriodicTopology(mesh_closed);

  // Reopened mesh should have vertex Index tag with size equal to vertex n
  const auto& vtx_tags_re =
      mesh_reopened.getMeshTags().tags[Mesh2D<double, int32_t>::VtxEnty];
  EXPECT_TRUE(vtx_tags_re.find("Index") != vtx_tags_re.end());
  const auto& index_tag_re = vtx_tags_re.at("Index");
  EXPECT_EQ(index_tag_re.size(), mesh_reopened.getVertexes().size());

  // NumVertices in reopened metadata should be number of base vertices
  const auto& md_re = mesh_reopened.getMetadata();
  EXPECT_TRUE(md_re.ints.find("NumVertices") != md_re.ints.end());
  EXPECT_EQ(md_re.ints.at("NumVertices").front(), nbase);

  // The reopened mesh should match the original one
  bool identical =
      (mesh.getVertexes() == mesh_reopened.getVertexes()) &&
      (mesh.getCellToVtxMap() == mesh_reopened.getCellToVtxMap()) &&
      (mesh.getMeshTags().tags == mesh_reopened.getMeshTags().tags);
  EXPECT_TRUE(identical);
}

TEST(MeshPeriodic, ExportAndReload) {
  // use test fixture data under the repository test data folder
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string basepath = parent_path.string() + "/../../data/";
  const std::string path = basepath + "mesh/periodic_mesh_voronoi.vtu";

  // Read original mesh
  Mesh2D<double, int32_t> mesh_original = mesh2d::read<double, int32_t>(path);

  // Export mesh to temporary file
  const std::string export_path = "test_mesh_export.vtu";
  {
    MeshExporter<Mesh2D<double, int32_t>> exporter(mesh_original);
    exporter.save(export_path);
  }

  // Reload exported mesh
  Mesh2D<double, int32_t> mesh_reloaded =
      mesh2d::read<double, int32_t>(export_path);

  // Simple sanity checks
  EXPECT_EQ(
      mesh_original.getVertexes().size(), mesh_reloaded.getVertexes().size());
  EXPECT_EQ(mesh_original.numCells(), mesh_reloaded.numCells());

  // Clean up temporary file
  std::filesystem::remove(export_path);
}

}  // namespace geometry
}  // namespace vulpes

// Register test with gtest main if library uses it; otherwise test runner will
// pick it.
