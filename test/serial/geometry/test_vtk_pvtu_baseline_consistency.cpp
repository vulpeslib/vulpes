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

#include "test/serial/geometry/vtk_output_compare.hpp"

namespace vulpes::test::vtk_output {

TEST(VtkPvtuBaselineConsistency, FullMesh) {
  const fs::path baseline_dir =
      fs::path(VULPES_SOURCE_DIR) / "test/data/vtk_output";
  compareFiles(
      baseline_dir / "serial_full.vtu", baseline_dir / "parallel_full.pvtu",
      true);
}

TEST(VtkPvtuBaselineConsistency, Submesh) {
  const fs::path baseline_dir =
      fs::path(VULPES_SOURCE_DIR) / "test/data/vtk_output";
  compareFiles(
      baseline_dir / "serial_submesh.vtu",
      baseline_dir / "parallel_submesh.pvtu", false);
}

}  // namespace vulpes::test::vtk_output
