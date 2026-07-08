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
#include "test/serial/geometry/vtk_output_test_mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace vulpes::test::vtk_output {

TEST(VtkOutput, SerialFullMeshMatchesBaseline) {
  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / "vtk_output" / "serial";
  fs::create_directories(output_dir);
  const fs::path actual = output_dir / "serial_full.vtu";
  const fs::path baseline =
      fs::path(VULPES_SOURCE_DIR) / "test/data/vtk_output/serial_full.vtu";

  const auto mesh = makeMesh();
  geometry::VtuOptions options;
  options.coordinate_precision = geometry::CoordinatePrecision::Float64;
  geometry::MeshExporter exporter(mesh, options);
  exporter.save(actual.string());

  compareFiles(actual, baseline, true);
}

TEST(VtkOutput, SerialSubmeshMatchesBaseline) {
  const fs::path output_dir =
      fs::path(VULPES_TEST_OUTPUT_DIR) / "vtk_output" / "serial";
  fs::create_directories(output_dir);
  const fs::path actual = output_dir / "serial_submesh.vtu";
  const fs::path baseline =
      fs::path(VULPES_SOURCE_DIR) / "test/data/vtk_output/serial_submesh.vtu";

  const auto mesh = makeMesh();
  geometry::VtuOptions options;
  options.coordinate_precision = geometry::CoordinatePrecision::Float64;
  geometry::MeshExporterSubmesh exporter(mesh, kMinSubmeshElements, options);
  exporter.save(actual.string());

  compareFiles(actual, baseline, false);
}

}  // namespace vulpes::test::vtk_output
