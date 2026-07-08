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
// Author: RosNaviGator <borndescalo@gmail.com>

#include <gtest/gtest.h>
#include <mpi.h>

#include <filesystem>
#include <string>

#include "test/serial/geometry/vtk_output_compare.hpp"
#include "test/serial/geometry/vtk_output_test_mesh.hpp"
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

// This regression test and its committed baselines require exactly two ranks.
void prepareOutputDirectory(const fs::path& output_dir) {
  if (mpi::root()) {
    fs::create_directories(output_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

void compareParallelOutput(
    const fs::path& actual, const fs::path& baseline, bool full_mesh) {
  MPI_Barrier(MPI_COMM_WORLD);
  if (mpi::root()) {
    compareFiles(actual, baseline, full_mesh);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

}  // namespace

TEST(PvtuOutput, ParallelFullMeshMatchesBaseline) {
  ASSERT_EQ(mpi::size(), kRequiredMpiSize)
      << "Run this test with mpiexec -n " << kRequiredMpiSize;

  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / "vtk_output" / "parallel";
  prepareOutputDirectory(output_dir);
  const fs::path actual = output_dir / "parallel_full.pvtu";
  const fs::path baseline =
      fs::path(VULPES_SOURCE_DIR) / "test/data/vtk_output/parallel_full.pvtu";

  geometry::ParallelMesh<BaselineMesh> mesh([]() { return makeMesh(); });
  geometry::VtuOptions options;
  options.coordinate_precision = geometry::CoordinatePrecision::Float64;
  geometry::MeshExporter exporter(mesh, options);
  exporter.save(actual.string());

  compareParallelOutput(actual, baseline, true);
}

TEST(PvtuOutput, ParallelSubmeshMatchesBaseline) {
  ASSERT_EQ(mpi::size(), kRequiredMpiSize)
      << "Run this test with mpiexec -n " << kRequiredMpiSize;

  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / "vtk_output" / "parallel";
  prepareOutputDirectory(output_dir);
  const fs::path actual = output_dir / "parallel_submesh.pvtu";
  const fs::path baseline = fs::path(VULPES_SOURCE_DIR) /
                            "test/data/vtk_output/parallel_submesh.pvtu";

  geometry::ParallelMesh<BaselineMesh> mesh([]() { return makeMesh(); });
  geometry::VtuOptions options;
  options.coordinate_precision = geometry::CoordinatePrecision::Float64;
  geometry::MeshExporterSubmesh exporter(mesh, kMinSubmeshElements, options);
  exporter.save(actual.string());

  compareParallelOutput(actual, baseline, false);
}

}  // namespace vulpes::test::vtk_output
