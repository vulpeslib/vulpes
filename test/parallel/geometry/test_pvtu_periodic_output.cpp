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
// Regression test: periodic ParallelMesh export via MeshExporterSubmesh.
//
// This exercises the export path shallow-water actually uses
// (MeshExporterSubmesh + projectSolutionSubmesh), on a mesh whose serial
// topology is periodic, to check that:
//  (a) periodic metadata (XPeriod/YPeriod/GhostVertices) propagates from
//      rank 0 to every rank's local submesh (ParallelMesh::
//      distributePeriodicMetadata), and
//  (b) every owned cell on every rank still has a positive, non-degenerate
//      area once Cell2D resolves it through the periodic ghost-vertex path
//      (mesh2d::getCellVertexesPeriodic).
//
// It intentionally does NOT cover MeshExporter (the full/shared-vertex
// path): that path is known to skip periodic handling entirely for
// ParallelMesh (mesh_exporter.hpp initializeMeshForExport TODO) and is not
// used by shallow-water's actual output.
// ----------------------------------------------------------------------

#include <gtest/gtest.h>
#include <mpi.h>

#include <filesystem>
#include <string>

#include "test/serial/geometry/vtk_output_compare.hpp"
#include "test/serial/geometry/vtk_output_test_mesh.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes::test::vtk_output {

namespace {

void prepareOutputDirectory(const fs::path& output_dir) {
  if (mpi::root()) {
    fs::create_directories(output_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

}  // namespace

TEST(PvtuPeriodicOutput, PeriodicMetadataPropagatesToEveryRank) {
  ASSERT_EQ(mpi::size(), kRequiredMpiSize)
      << "Run this test with mpiexec -n " << kRequiredMpiSize;

  geometry::ParallelMesh<BaselineMesh> mesh(
      []() { return makePeriodicMesh(); });

  // distributePeriodicMetadata() must make every rank's local submesh
  // report periodic, not just rank 0's original serial mesh.
  EXPECT_TRUE(geometry::mesh2d::isPeriodic(mesh))
      << "Rank " << mpi::rank()
      << " did not receive periodic metadata after ParallelMesh "
         "construction.";

  // A collapsed/mis-wrapped periodic ghost vertex produces a degenerate
  // (zero or negative area) cell; a correctly propagated ghost vertex does
  // not. This directly matches the check used for the serial periodic-mesh
  // regression test (test_mesh_periodic.cpp).
  for (BaselineMesh::index_t cid = 0; cid < mesh.nOwnedCells(); ++cid) {
    geometry::Cell2D<double, int32_t> cell(
        mesh, cid, geometry::CellInitMeasure);
    EXPECT_GT(cell.measure(), 0.0)
        << "Rank " << mpi::rank() << ", owned cell " << cid
        << " has non-positive area: " << cell.measure();
  }
}

TEST(PvtuPeriodicOutput, ParallelPeriodicSubmeshExportSucceeds) {
  ASSERT_EQ(mpi::size(), kRequiredMpiSize)
      << "Run this test with mpiexec -n " << kRequiredMpiSize;

  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / "vtk_output" / "parallel";
  prepareOutputDirectory(output_dir);
  const fs::path actual = output_dir / "parallel_periodic_submesh.pvtu";

  geometry::ParallelMesh<BaselineMesh> mesh(
      []() { return makePeriodicMesh(); });
  geometry::VtuOptions options;
  options.coordinate_precision = geometry::CoordinatePrecision::Float64;
  geometry::MeshExporterSubmesh exporter(mesh, kMinSubmeshElements, options);
  exporter.save(actual.string());

  MPI_Barrier(MPI_COMM_WORLD);
  if (mpi::root()) {
    EXPECT_TRUE(fs::exists(actual))
        << "Periodic submesh export did not produce " << actual;
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// The full (non-submesh) MeshExporter has no periodic-aware geometry
// resolution (unlike MeshExporterSubmesh, which uses Cell2D). Constructing
// it on a periodic ParallelMesh must not silently succeed: it should warn
// on stderr instead (see initializeMeshForExport()).
TEST(PvtuPeriodicOutput, ParallelFullMeshExportWarnsOnPeriodicMesh) {
  ASSERT_EQ(mpi::size(), kRequiredMpiSize)
      << "Run this test with mpiexec -n " << kRequiredMpiSize;

#ifndef NDEBUG
  GTEST_SKIP() << "assert() aborts the whole test binary in debug builds; "
                  "the guard only degrades to a stderr warning in NDEBUG "
                  "(release) builds, which is what this test checks.";
#else
  geometry::ParallelMesh<BaselineMesh> mesh(
      []() { return makePeriodicMesh(); });
  geometry::VtuOptions options;
  options.coordinate_precision = geometry::CoordinatePrecision::Float64;

  testing::internal::CaptureStderr();
  geometry::MeshExporter exporter(mesh, options);
  const std::string stderr_output = testing::internal::GetCapturedStderr();

  EXPECT_NE(
      stderr_output.find("periodic ParallelMesh export"), std::string::npos)
      << "Rank " << mpi::rank()
      << " did not get a warning constructing MeshExporter on a periodic "
         "ParallelMesh. Captured stderr: "
      << stderr_output;
#endif
}

}  // namespace vulpes::test::vtk_output
