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
#include "test/serial/geometry/vtk_output_solution.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/postprocessing/project_solution.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes::test::vtk_output {

// Solves the same DG Laplacian problem (via the shared solveLaplacianDg()
// in vtk_output_solution.hpp) on a 2-rank ParallelMesh, then compares its
// projected "u_h"/"u_exact" fields against the ones written by the serial
// producer test (SerialLaplacianSolutionExport in
// test/serial/geometry/test_vtu_solution_output.cpp). A CMake DEPENDS
// ordering guarantees the serial test has already run and written its file
// by the time this test executes.
TEST(VtkSolutionOutput, ParallelMatchesSerialSolution) {
  ASSERT_EQ(mpi::size(), kRequiredMpiSize)
      << "Run this test with mpiexec -n " << kRequiredMpiSize;

  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / kSolutionOutputSubdir;
  if (mpi::root()) {
    fs::create_directories(output_dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  const fs::path parallel_actual = output_dir / kParallelSolutionFile;
  const fs::path serial_expected = output_dir / kSerialSolutionFile;

  geometry::ParallelMesh<BaselineMesh> mesh(
      []() { return makeLaplacianMesh(); });
  SolutionFeSpace fe_space(kSolutionOrder);
  dofs::DofHandler dof_handler(mesh);
  assemble::CellManager cell_manager(mesh, fe_space);
  const auto sol = solveLaplacianDg(mesh, fe_space, dof_handler, cell_manager);

  geometry::MeshExporterSubmesh exporter(mesh, kSolutionSubmeshMinElems);
  exporter.attachVertexData(
      "u_h", postprocessing::projectSolutionSubmesh(
                 exporter, dof_handler, cell_manager, sol.u_h));
  exporter.attachVertexData(
      "u_exact", postprocessing::projectSolutionSubmesh(
                     exporter, dof_handler, cell_manager, sol.u_exact));
  exporter.save(parallel_actual.string());

  MPI_Barrier(MPI_COMM_WORLD);
  if (mpi::root()) {
    ASSERT_TRUE(fs::exists(serial_expected))
        << "Expected the serial producer test "
           "(VtkSolutionOutput.SerialLaplacianSolutionExport) to have "
           "already written "
        << serial_expected
        << "; check the CMake DEPENDS ordering for "
           "mpi_test_pvtu_solution_output.";
    compareSolutionFiles(
        parallel_actual, serial_expected, "u_h", kSolutionFieldTolerance);
    compareSolutionFiles(
        parallel_actual, serial_expected, "u_exact", kSolutionFieldTolerance);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

}  // namespace vulpes::test::vtk_output
