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
  // Populated only when canonicalCells() is given a field_name; aligned 1:1
  // with `points` (both are sorted jointly by point position).
  std::vector<double> field_values;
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

inline vtkDataArray* requirePointArray(
    vtkUnstructuredGrid* grid, const char* name) {
  vtkDataArray* array = grid->GetPointData()->GetArray(name);
  EXPECT_NE(array, nullptr) << "Missing required point array '" << name
                             << "'";
  if (array != nullptr) {
    EXPECT_EQ(array->GetNumberOfComponents(), 1)
        << "Point array '" << name << "' must be scalar";
    EXPECT_EQ(array->GetNumberOfTuples(), grid->GetNumberOfPoints())
        << "Point array '" << name << "' has the wrong tuple count";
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

inline std::vector<CellRecord> canonicalCells(
    vtkUnstructuredGrid* grid, const char* field_name = nullptr) {
  vtkDataArray* cell_ids = requireCellArray(grid, "CellID");
  if (cell_ids == nullptr) {
    return {};
  }
  vtkDataArray* field = nullptr;
  if (field_name != nullptr) {
    field = requirePointArray(grid, field_name);
    if (field == nullptr) {
      return {};
    }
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

    // Pair each point with its field value (0.0 placeholder if none was
    // requested) and sort once, jointly, by position -- deriving both
    // `points` and `field_values` from the same sorted sequence guarantees
    // they stay aligned regardless of the order cells/points were written
    // in, rather than relying on two separate sorts producing matching
    // permutations.
    const vtkIdType n_pts = cell->GetNumberOfPoints();
    std::vector<std::pair<std::array<double, 3>, double>> point_field_pairs;
    point_field_pairs.reserve(n_pts);
    for (vtkIdType point_index = 0; point_index < n_pts; ++point_index) {
      const vtkIdType global_pt_id = cell->GetPointId(point_index);
      double point[3];
      grid->GetPoint(global_pt_id, point);
      const std::array<double, 3> pt{point[0], point[1], point[2]};
      const double value =
          (field != nullptr) ? field->GetTuple1(global_pt_id) : 0.0;
      point_field_pairs.push_back({pt, value});
    }
    std::sort(
        point_field_pairs.begin(), point_field_pairs.end(),
        [](const auto& lhs, const auto& rhs) {
          return pointLess(lhs.first, rhs.first);
        });
    record.points.reserve(n_pts);
    if (field != nullptr) {
      record.field_values.reserve(n_pts);
    }
    for (const auto& [pt, value] : point_field_pairs) {
      record.points.push_back(pt);
      if (field != nullptr) {
        record.field_values.push_back(value);
      }
    }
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

// Compares a named PointData scalar field (e.g. a projected PDE solution)
// between two grids, matching cells by CellID and points by position (via
// canonicalCells()) so cell/point order may legitimately differ, as it does
// between a serial export and a repartitioned parallel export.
inline void compareSolutionField(
    vtkUnstructuredGrid* actual,
    vtkUnstructuredGrid* expected,
    const char* field_name,
    double tolerance) {
  const auto actual_records = canonicalCells(actual, field_name);
  const auto expected_records = canonicalCells(expected, field_name);

  ASSERT_EQ(actual_records.size(), expected_records.size());
  for (std::size_t cell_index = 0; cell_index < actual_records.size();
       ++cell_index) {
    const auto& actual_cell = actual_records[cell_index];
    const auto& expected_cell = expected_records[cell_index];
    ASSERT_EQ(actual_cell.cell_id, expected_cell.cell_id)
        << "Cell record " << cell_index;
    ASSERT_EQ(
        actual_cell.field_values.size(), expected_cell.field_values.size())
        << "CellID " << actual_cell.cell_id;
    for (std::size_t point_index = 0;
         point_index < actual_cell.field_values.size(); ++point_index) {
      // Confirm the join key (point position) actually lined up before
      // trusting the field-value comparison below.
      for (std::size_t component = 0; component < 3; ++component) {
        EXPECT_NEAR(
            actual_cell.points[point_index][component],
            expected_cell.points[point_index][component], tolerance)
            << "CellID " << actual_cell.cell_id << ", point " << point_index
            << ": geometry mismatch would misalign field comparison";
      }
      EXPECT_NEAR(
          actual_cell.field_values[point_index],
          expected_cell.field_values[point_index], tolerance)
          << "Field '" << field_name << "', CellID " << actual_cell.cell_id
          << ", point " << point_index;
    }
  }
}

inline void compareSolutionFiles(
    const fs::path& actual_path,
    const fs::path& expected_path,
    const char* field_name,
    double tolerance) {
  auto actual = readGrid(actual_path);
  auto expected = readGrid(expected_path);
  compareSolutionField(actual, expected, field_name, tolerance);
}

}  // namespace vulpes::test::vtk_output

#endif  // VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_COMPARE_HPP_
