// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <vtkDoubleArray.h>
#include <vtkFieldData.h>
#include <vtkNew.h>
#include <vtkStringArray.h>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/env.hpp"

using real_t = double;
using index_t = int32_t;

namespace {

std::size_t countOccurrences(
    const std::string& text, const std::string& needle) {
  std::size_t count = 0;
  for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos;
       pos += needle.size()) {
    ++count;
  }
  return count;
}

}  // namespace

template <int Dim>
void testMeshTags() {
  using MeshType = std::conditional_t<
      Dim == 3, vulpes::geometry::Mesh3D<real_t, index_t>,
      vulpes::geometry::Mesh2D<real_t, index_t>>;

  constexpr std::array<index_t, 5> vertex_tag_values = {11, 23, 37, 41, 59};
  constexpr std::array<index_t, 5> vertex_tag_2_values = {
      1011, 1023, 1037, 1041, 1059};
  constexpr std::array<index_t, 5> cell_tag_values = {101, 203, 307, 409, 503};
  constexpr std::array<index_t, 5> cell_tag_2_values = {
      2101, 2203, 2307, 2409, 2503};

  const std::string mesh_path =
      std::string(VULPES_SOURCE_DIR) +
      (Dim == 2 ? "/test/data/mesh/mesh-tag-test/tagged_2d.vtu"
                : "/test/data/mesh/mesh-tag-test/tagged_3d.vtu");

  MeshType mesh = [&]() -> MeshType {
    if constexpr (Dim == 2) {
      return vulpes::geometry::mesh2d::read<real_t, index_t>(
          mesh_path, false, true);
    } else if constexpr (Dim == 3) {
      return vulpes::geometry::mesh3d::readVTU<real_t, index_t>(
          mesh_path, false, true);
    }
  }();

  const auto& mesh_tags = mesh.getMeshTags();
  const auto& vertex_tags = mesh_tags.tags[MeshType::VtxEnty];
  const auto& cell_tags = mesh_tags.tags[MeshType::CellEnty];

  ASSERT_TRUE(vertex_tags.contains("vertex_tag"))
      << "missing PointData tag 'vertex_tag'";
  ASSERT_TRUE(vertex_tags.contains("vertex_tag_2"))
      << "missing PointData tag 'vertex_tag_2'";
  ASSERT_TRUE(cell_tags.contains("cell_tag"))
      << "missing CellData tag 'cell_tag'";
  ASSERT_TRUE(cell_tags.contains("cell_tag_2"))
      << "missing CellData tag 'cell_tag_2'";

  const auto& vertex_tag = vertex_tags.at("vertex_tag");
  const auto& vertex_tag_2 = vertex_tags.at("vertex_tag_2");
  const auto& cell_tag = cell_tags.at("cell_tag");
  const auto& cell_tag_2 = cell_tags.at("cell_tag_2");

  ASSERT_EQ(vertex_tag.size(), mesh.getVertexes().size());
  ASSERT_EQ(vertex_tag_2.size(), mesh.getVertexes().size());
  ASSERT_EQ(cell_tag.size(), static_cast<std::size_t>(mesh.numCells()));
  ASSERT_EQ(cell_tag_2.size(), static_cast<std::size_t>(mesh.numCells()));

  const auto slab_index = [](real_t x) {
    const auto idx = static_cast<int>(std::floor(5.0 * x + 1e-12));
    return std::clamp(idx, 0, 4);
  };

  // Check PointData
  for (std::size_t vid = 0; vid < mesh.getVertexes().size(); ++vid) {
    const real_t x = mesh.getVertexes()[vid][0];
    const index_t expected = vertex_tag_values[slab_index(x)];
    const index_t expected_2 = vertex_tag_2_values[slab_index(x)];

    EXPECT_EQ(vertex_tag[vid], expected) << "vertex " << vid << ", x = " << x;
    EXPECT_EQ(vertex_tag_2[vid], expected_2)
        << "vertex " << vid << ", x = " << x;
  }

  // Check CellData
  for (index_t cid = 0; cid < mesh.numCells(); ++cid) {
    const auto cell_vertices = mesh.getCellToVtxMap()[cid];

    real_t center_x = 0.0;
    for (const auto vid : cell_vertices) {
      center_x += mesh.getVertexes()[vid][0];
    }
    center_x /= static_cast<real_t>(cell_vertices.size());

    const index_t expected = cell_tag_values[slab_index(center_x)];
    const index_t expected_2 = cell_tag_2_values[slab_index(center_x)];

    EXPECT_EQ(cell_tag[cid], expected)
        << "cell " << cid << ", center_x = " << center_x;
    EXPECT_EQ(cell_tag_2[cid], expected_2)
        << "cell " << cid << ", center_x = " << center_x;
  }
}

TEST(MeshTagTest, Serial2D) {
  testMeshTags<2>();
}

TEST(MeshTagTest, Serial3D) {
  testMeshTags<3>();
}

TEST(MeshTagImportTest, SkipsMulticomponentArrayWithOneWarning) {
  vtkNew<vtkDoubleArray> array;
  array->SetName("vector_tag");
  array->SetNumberOfComponents(3);
  array->SetNumberOfTuples(2);

  vtkNew<vtkFieldData> field_data;
  field_data->AddArray(array);
  std::unordered_map<std::string, std::vector<index_t>> tags;

  testing::internal::CaptureStderr();
  vulpes::geometry::internal::importVtkMeshTags<index_t>(
      field_data, "CellData", tags);
  const std::string warning = testing::internal::GetCapturedStderr();

  EXPECT_FALSE(tags.contains("vector_tag"));
  EXPECT_EQ(countOccurrences(warning, "vector_tag"), 1U);
  EXPECT_NE(warning.find("3 components"), std::string::npos);
}

TEST(MeshTagImportTest, ConvertsFloatingPointArrayWithOneWarning) {
  vtkNew<vtkDoubleArray> array;
  array->SetName("floating_tag");
  array->SetNumberOfComponents(1);
  array->InsertNextValue(1.75);
  array->InsertNextValue(-2.75);

  vtkNew<vtkFieldData> field_data;
  field_data->AddArray(array);
  std::unordered_map<std::string, std::vector<index_t>> tags;

  testing::internal::CaptureStderr();
  vulpes::geometry::internal::importVtkMeshTags<index_t>(
      field_data, "PointData", tags);
  const std::string warning = testing::internal::GetCapturedStderr();

  EXPECT_EQ(tags.at("floating_tag"), (std::vector<index_t>{1, -2}));
  EXPECT_EQ(countOccurrences(warning, "floating_tag"), 1U);
  EXPECT_NE(warning.find("truncated"), std::string::npos);
}

TEST(MeshTagImportTest, RejectsNonnumericArrayByName) {
  vtkNew<vtkStringArray> array;
  array->SetName("material_name");
  array->InsertNextValue("steel");

  vtkNew<vtkFieldData> field_data;
  field_data->AddArray(array);
  std::unordered_map<std::string, std::vector<index_t>> tags;

  try {
    vulpes::geometry::internal::importVtkMeshTags<index_t>(
        field_data, "CellData", tags);
    FAIL() << "Expected a nonnumeric mesh-tag array to be rejected";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what()).find("material_name"), std::string::npos);
    EXPECT_NE(std::string(error.what()).find("nonnumeric"), std::string::npos);
  }
}
