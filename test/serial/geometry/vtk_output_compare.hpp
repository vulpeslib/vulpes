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


#ifndef VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_COMPARE_HPP_
#define VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_COMPARE_HPP_

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <vtkCell.h>
#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkNew.h>
#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLPUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "test/serial/geometry/vtk_output_test_mesh.hpp"

namespace vulpes::test::vtk_output {

namespace fs = std::filesystem;

struct CellRecord {
  std::int64_t cell_id = -1;
  int cell_type = -1;
  std::vector<std::array<double, 3>> points;
};

inline vtkDataArray* requireCellArray(
    vtkUnstructuredGrid* grid, const char* name) {
  vtkDataArray* array = grid->GetCellData()->GetArray(name);
  EXPECT_NE(array, nullptr) << "Missing required cell array '" << name << "'";
  if (array != nullptr) {
    EXPECT_EQ(array->GetNumberOfComponents(), 1)
        << "Cell array '" << name << "' must be scalar";
    EXPECT_EQ(array->GetNumberOfTuples(), grid->GetNumberOfCells())
        << "Cell array '" << name << "' has the wrong tuple count";
  }
  return array;
}

inline vtkSmartPointer<vtkUnstructuredGrid> readGrid(const fs::path& path) {
  EXPECT_TRUE(fs::exists(path)) << "VTK file does not exist: " << path;

  vtkSmartPointer<vtkUnstructuredGrid> result =
      vtkSmartPointer<vtkUnstructuredGrid>::New();
  if (!fs::exists(path)) {
    return result;
  }

  if (path.extension() == ".pvtu") {
    vtkNew<vtkXMLPUnstructuredGridReader> reader;
    reader->SetFileName(path.string().c_str());
    reader->Update();
    result->ShallowCopy(reader->GetOutput());
  } else {
    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(path.string().c_str());
    reader->Update();
    result->ShallowCopy(reader->GetOutput());
  }
  return result;
}

inline bool pointLess(
    const std::array<double, 3>& lhs, const std::array<double, 3>& rhs) {
  return std::tie(lhs[0], lhs[1], lhs[2]) <
         std::tie(rhs[0], rhs[1], rhs[2]);
}

inline bool recordLess(const CellRecord& lhs, const CellRecord& rhs) {
  if (lhs.cell_id != rhs.cell_id) {
    return lhs.cell_id < rhs.cell_id;
  }
  if (lhs.cell_type != rhs.cell_type) {
    return lhs.cell_type < rhs.cell_type;
  }
  if (lhs.points.size() != rhs.points.size()) {
    return lhs.points.size() < rhs.points.size();
  }
  if (std::lexicographical_compare(
          lhs.points.begin(), lhs.points.end(), rhs.points.begin(),
          rhs.points.end(), pointLess)) {
    return true;
  }
  if (std::lexicographical_compare(
          rhs.points.begin(), rhs.points.end(), lhs.points.begin(),
          lhs.points.end(), pointLess)) {
    return false;
  }
  return false;
}

inline std::vector<CellRecord> canonicalCells(vtkUnstructuredGrid* grid) {
  vtkDataArray* cell_ids = requireCellArray(grid, "CellID");
  if (cell_ids == nullptr) {
    return {};
  }

  std::vector<CellRecord> records;
  records.reserve(grid->GetNumberOfCells());
  for (vtkIdType cell_index = 0; cell_index < grid->GetNumberOfCells();
       ++cell_index) {
    vtkCell* cell = grid->GetCell(cell_index);
    CellRecord record;
    record.cell_id =
        static_cast<std::int64_t>(std::llround(cell_ids->GetTuple1(cell_index)));
    record.cell_type = cell->GetCellType();

    record.points.reserve(cell->GetNumberOfPoints());
    for (vtkIdType point_index = 0; point_index < cell->GetNumberOfPoints();
         ++point_index) {
      double point[3];
      grid->GetPoint(cell->GetPointId(point_index), point);
      record.points.push_back({point[0], point[1], point[2]});
    }
    std::sort(record.points.begin(), record.points.end(), pointLess);
    records.push_back(std::move(record));
  }
  std::sort(records.begin(), records.end(), recordLess);
  return records;
}

inline void expectUniqueCellIds(const std::vector<CellRecord>& records) {
  std::set<std::int64_t> ids;
  for (const auto& record : records) {
    EXPECT_TRUE(ids.insert(record.cell_id).second)
        << "Duplicate CellID in full-mesh output: " << record.cell_id;
  }
}

inline void compareGrids(
    vtkUnstructuredGrid* actual,
    vtkUnstructuredGrid* expected,
    bool full_mesh) {
  const auto actual_records = canonicalCells(actual);
  const auto expected_records = canonicalCells(expected);

  if (full_mesh) {
    expectUniqueCellIds(actual_records);
    expectUniqueCellIds(expected_records);
  }

  ASSERT_EQ(actual_records.size(), expected_records.size());
  for (std::size_t cell_index = 0; cell_index < actual_records.size();
       ++cell_index) {
    const auto& actual_cell = actual_records[cell_index];
    const auto& expected_cell = expected_records[cell_index];
    EXPECT_EQ(actual_cell.cell_id, expected_cell.cell_id)
        << "Cell record " << cell_index;
    EXPECT_EQ(actual_cell.cell_type, expected_cell.cell_type)
        << "CellID " << actual_cell.cell_id;
    ASSERT_EQ(actual_cell.points.size(), expected_cell.points.size())
        << "CellID " << actual_cell.cell_id;
    for (std::size_t point_index = 0;
         point_index < actual_cell.points.size(); ++point_index) {
      for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(
            actual_cell.points[point_index][component],
            expected_cell.points[point_index][component],
            kCoordinateTolerance)
            << "CellID " << actual_cell.cell_id << ", point " << point_index
            << ", component " << component;
      }
    }
  }
}

inline void compareFiles(
    const fs::path& actual_path,
    const fs::path& expected_path,
    bool full_mesh) {
  auto actual = readGrid(actual_path);
  auto expected = readGrid(expected_path);
  compareGrids(actual, expected, full_mesh);
}

}  // namespace vulpes::test::vtk_output

#endif  // VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_COMPARE_HPP_
