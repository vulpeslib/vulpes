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
#include <stdexcept>
#include <string>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace vulpes {
namespace geometry {

namespace {
std::string getPeriodicMeshPath() {
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string basepath = parent_path.string() + "/../../data/";
  std::cout << "Basepath: " << basepath << std::endl;
  return basepath + "mesh/periodic_mesh_voronoi.vtu";
}
}  // namespace

TEST(MeshPeriodic, ReadCloseReopen) {
  std::cout << "[TEST] MeshPeriodic.ReadCloseReopen" << std::endl;
  const std::string path = getPeriodicMeshPath();

  // Read mesh (reads open mesh and autocloses)
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(path);

  // Basic checks (autoclosed mesh)
  const auto& md = mesh.getMetadata();
  if (md.ints.find("NumVertices") != md.ints.end() &&
      !md.ints.at("NumVertices").empty()) {
    std::cout << "NumVertices: " << md.ints.at("NumVertices").front()
              << std::endl;
  }
  if (md.ints.find("NumCells") != md.ints.end() &&
      !md.ints.at("NumCells").empty()) {
    std::cout << "NumCells: " << md.ints.at("NumCells").front() << std::endl;
  }
  EXPECT_TRUE(md.ints.find("NumVertices") != md.ints.end());
  EXPECT_TRUE(md.ints.find("NumCells") != md.ints.end());

  // Index tag is expected after reopening; closed meshes may not carry it

  // Check that all cells in the closed mesh have positive measures
  for (int32_t cid = 0; cid < mesh.numCells(); ++cid) {
    Cell2D<double, int32_t> cell(mesh, cid, CellInitMeasure);
    const double area = cell.measure();
    EXPECT_GT(area, 0.0) << "Cell " << cid
                         << " has non-positive area: " << area;
  }

  // Re-open the periodic topology
  Mesh2D<double, int32_t> mesh_reopened = mesh2d::openPeriodicTopology(mesh);

  // Reopened mesh should have vertex Index tag with size equal to vertex n
  const auto& vtx_tags_re =
      mesh_reopened.getMeshTags().tags[Mesh2D<double, int32_t>::VtxEnty];
  EXPECT_TRUE(vtx_tags_re.find("Index") != vtx_tags_re.end());
  const auto& index_tag_re = vtx_tags_re.at("Index");
  std::cout << "Index tag size (reopened): " << index_tag_re.size()
            << ", Vertex count (reopened): "
            << mesh_reopened.getVertexes().size() << std::endl;
  EXPECT_EQ(index_tag_re.size(), mesh_reopened.getVertexes().size());

  std::cout << "[TEST] MeshPeriodic.ReadCloseReopen done" << std::endl;
}

TEST(MeshPeriodic, ExportAndReload) {
  std::cout << "[TEST] MeshPeriodic.ExportAndReload" << std::endl;
  // use test fixture data under the repository test data folder
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string basepath = parent_path.string() + "/../../data/";
  const std::string path = basepath + "mesh/periodic_mesh_voronoi.vtu";

  // Read original mesh
  Mesh2D<double, int32_t> mesh_original = mesh2d::read<double, int32_t>(path);

  // Create a temporary file in the system temp directory
  auto export_path =
      (std::filesystem::temp_directory_path() / "test_mesh_export.vtu")
          .string();

  // RAII guard to ensure cleanup even if assertions fail
  struct FileCleanup {
    std::string path;
    ~FileCleanup() { std::filesystem::remove(path); }
  } cleanup_guard{export_path};

  // Export mesh to temporary file
  {
    MeshExporter<Mesh2D<double, int32_t>> exporter(mesh_original);
    exporter.save(export_path);
  }

  // Reload exported mesh
  Mesh2D<double, int32_t> mesh_reloaded =
      mesh2d::read<double, int32_t>(export_path);

  // Simple sanity checks
  std::cout << "Vertex count (original): " << mesh_original.getVertexes().size()
            << std::endl;
  std::cout << "Vertex count (reloaded): " << mesh_reloaded.getVertexes().size()
            << std::endl;
  EXPECT_EQ(
      mesh_original.getVertexes().size(), mesh_reloaded.getVertexes().size());
  std::cout << "Cell count (original): " << mesh_original.numCells()
            << std::endl;
  std::cout << "Cell count (reloaded): " << mesh_reloaded.numCells()
            << std::endl;
  EXPECT_EQ(mesh_original.numCells(), mesh_reloaded.numCells());

  std::cout << "[TEST] MeshPeriodic.ExportAndReload done" << std::endl;
}

TEST(MeshPeriodic, GenerateRectanglePeriodic) {
  std::cout << "[TEST] MeshPeriodic.GenerateRectanglePeriodic" << std::endl;

  using index_t = int32_t;
  using MeshType = Mesh2D<double, index_t>;

  const index_t n = 3;
  const bool triangular = false;

  // rectangle_periodic now returns a closed periodic mesh ready for use.
  MeshType mesh_closed = mesh2d::rectangle_periodic<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {n, n}, triangular);

  const auto& md = mesh_closed.getMetadata();
  EXPECT_TRUE(md.doubles.find("XPeriod") != md.doubles.end());
  EXPECT_TRUE(md.doubles.find("YPeriod") != md.doubles.end());
  EXPECT_TRUE(md.ints.find("NumVertices") != md.ints.end());
  EXPECT_TRUE(md.ints.find("NumCells") != md.ints.end());
  EXPECT_TRUE(md.ints.find("NumPeriodicGhosts") != md.ints.end());
  EXPECT_TRUE(md.ints.find("MeshPeriodicTopologyClosed") != md.ints.end());

  EXPECT_TRUE(mesh2d::isPeriodic(mesh_closed));
  EXPECT_EQ(md.ints.at("MeshPeriodicTopologyClosed").front(), 1);
  EXPECT_EQ(
      mesh_closed.getVertexes().size(),
      static_cast<std::size_t>(md.ints.at("NumVertices").front()));
  EXPECT_EQ(mesh_closed.numCells(), md.ints.at("NumCells").front());

  MeshType mesh_open = mesh2d::openPeriodicTopology(mesh_closed);
  const auto& md_open = mesh_open.getMetadata();
  EXPECT_EQ(md_open.ints.at("MeshPeriodicTopologyClosed").front(), 0);

  const auto n_base =
      static_cast<std::size_t>(md_open.ints.at("NumVertices").front());
  const auto n_ghost =
      static_cast<std::size_t>(md_open.ints.at("NumPeriodicGhosts").front());
  EXPECT_EQ(mesh_open.getVertexes().size(), n_base + n_ghost);

  const auto& vtx_tags = mesh_open.getMeshTags().tags[MeshType::VtxEnty];
  EXPECT_TRUE(vtx_tags.find("Index") != vtx_tags.end());
  EXPECT_EQ(vtx_tags.at("Index").size(), mesh_open.getVertexes().size());

  std::cout << "[TEST] MeshPeriodic.GenerateRectanglePeriodic done"
            << std::endl;
}

TEST(MeshPeriodic, GenerateRectangleOnePeriodicDirection) {
  using index_t = int32_t;
  using MeshType = Mesh2D<double, index_t>;

  const index_t nx = 4;
  const index_t ny = 3;
  const double lx = 2.0;
  const double ly = 1.0;

  for (const bool triangular : {false, true}) {
    for (const bool x_periodic : {true, false}) {
      const bool y_periodic = !x_periodic;
      const MeshType mesh = mesh2d::rectangle_periodic<double, index_t>(
          {0.0, 0.0}, {lx, ly}, {nx, ny}, triangular, x_periodic, y_periodic);

      const auto& md = mesh.getMetadata();
      EXPECT_TRUE(mesh2d::isPeriodic(mesh));
      EXPECT_EQ(md.doubles.at("XPeriod").front(), x_periodic ? lx : 0.0);
      EXPECT_EQ(md.doubles.at("YPeriod").front(), y_periodic ? ly : 0.0);
      EXPECT_EQ(md.ints.at("MeshPeriodicTopologyClosed").front(), 1);

      // The ghost vertices of the periodic direction are removed
      const index_t n_vertices = x_periodic ? nx * (ny + 1) : (nx + 1) * ny;
      EXPECT_EQ(
          mesh.getVertexes().size(), static_cast<std::size_t>(n_vertices));
      EXPECT_EQ(mesh.numCells(), (triangular ? 2 : 1) * nx * ny);

      // Only the sides of the non-periodic direction keep boundary faces
      index_t n_boundary_faces = 0;
      const auto& facet_to_cell = mesh.getFacetToCellMap();
      const index_t n_facets = facet_to_cell.size();
      for (index_t facet = 0; facet < n_facets; ++facet) {
        const auto& cells = facet_to_cell[facet];
        EXPECT_TRUE(cells[0] != -1 || cells[1] != -1);
        n_boundary_faces += (cells[0] == -1 || cells[1] == -1) ? 1 : 0;
      }
      EXPECT_EQ(n_boundary_faces, 2 * (x_periodic ? nx : ny));

      double area = 0.0;
      for (index_t cid = 0; cid < mesh.numCells(); ++cid) {
        Cell2D<double, index_t> cell(mesh, cid, CellInitMeasure);
        EXPECT_GT(cell.measure(), 0.0);
        area += cell.measure();
      }
      EXPECT_NEAR(area, lx * ly, 1e-12);

      // Opening the topology restores the ghost vertices
      const MeshType mesh_open = mesh2d::openPeriodicTopology(mesh);
      EXPECT_EQ(
          mesh_open.getVertexes().size(),
          static_cast<std::size_t>((nx + 1) * (ny + 1)));
    }
  }
}

TEST(MeshPeriodic, RectanglePeriodicNeedsAPeriodicDirection) {
  EXPECT_THROW(
      (mesh2d::rectangle_periodic<double, int32_t>(
          {0.0, 0.0}, {1.0, 1.0}, {3, 3}, false, false, false)),
      std::invalid_argument);
}

}  // namespace geometry
}  // namespace vulpes

// Register test with gtest main if library uses it; otherwise test runner will
// pick it.
