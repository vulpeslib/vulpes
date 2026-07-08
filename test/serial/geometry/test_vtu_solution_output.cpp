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

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "test/serial/geometry/vtk_output_compare.hpp"
#include "test/serial/geometry/vtk_output_solution.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/postprocessing/project_solution.hpp"

namespace vulpes::test::vtk_output {

// Solves the DG Laplacian problem on a plain (non-parallel) mesh and writes
// its projected solution to a fixed path. This is the "expected" reference
// consumed by ParallelMatchesSerialSolution in
// test/parallel/geometry/test_pvtu_solution_output.cpp (see the CMake
// DEPENDS ordering in CMakeLists.txt, which runs this test first).
TEST(VtkSolutionOutput, SerialLaplacianSolutionExport) {
  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / kSolutionOutputSubdir;
  fs::create_directories(output_dir);
  const fs::path actual = output_dir / kSerialSolutionFile;

  auto mesh = makeLaplacianMesh();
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
  exporter.save(actual.string());

  EXPECT_TRUE(fs::exists(actual));
}

}  // namespace vulpes::test::vtk_output

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
