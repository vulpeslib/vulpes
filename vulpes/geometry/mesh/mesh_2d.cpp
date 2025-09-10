// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include "vulpes/geometry/mesh/mesh_2d.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkGenericDataObjectReader.h>
#include <vtkIdList.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataReader.h>
#include <vtkPolygon.h>
#include <vtkPolyhedron.h>
#include <vtkSmartPointer.h>
#include <vtkType.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/kdtree.hpp"
#include "vulpes/geometry/mesh/mesh_base.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::fixVertexAndFacetsOrders() {
#ifdef AGG_BOOST_TABLE
  for (IndexType cid = 0; cid < this->m_cell_to_facet.size(); ++cid) {
    boost::unordered_flat_map<IndexType, std::array<IndexType, 2>>
        edges_as_vtx_pairs;
    for (const auto fid : this->m_cell_to_facet[cid]) {
      // check the edge orientation
      if (this->m_facet_to_cell[fid][0] == cid) {
        edges_as_vtx_pairs[this->m_facet_to_vtx[fid][0]] = {
            this->m_facet_to_vtx[fid][1], fid};
      } else {
        edges_as_vtx_pairs[this->m_facet_to_vtx[fid][1]] = {
            this->m_facet_to_vtx[fid][0], fid};
      }
    }

    auto curr_cell_vtxs = &this->m_cell_to_vtx[cid][0];
    auto curr_cell_facets = &this->m_cell_to_facet[cid][0];
    curr_cell_vtxs[0] = edges_as_vtx_pairs.begin()->first;
    curr_cell_facets[0] = edges_as_vtx_pairs.begin()->second[1];
    for (IndexType i = 1; i < edges_as_vtx_pairs.size(); ++i) {
      const auto next = edges_as_vtx_pairs[curr_cell_vtxs[i - 1]];
      curr_cell_vtxs[i] = next[0];
      curr_cell_facets[i - 1] = next[1];
    }
    const auto iback = edges_as_vtx_pairs.size() - 1;
    curr_cell_facets[iback] = edges_as_vtx_pairs[curr_cell_vtxs[iback]][1];
  }
#else
  for (IndexType cid = 0; cid < this->m_cell_to_facet.size(); ++cid) {
    std::vector<std::array<IndexType, 3>> edges_as_vtx_pairs;
    for (const auto fid : this->m_cell_to_facet[cid]) {
      // check the edge orientation
      if (this->m_facet_to_cell[fid][0] == cid) {
        edges_as_vtx_pairs.push_back(
            {this->m_facet_to_vtx[fid][0], this->m_facet_to_vtx[fid][1], fid});
      } else {
        edges_as_vtx_pairs.push_back(
            {this->m_facet_to_vtx[fid][1], this->m_facet_to_vtx[fid][0], fid});
      }
    }

    auto curr_cell_vtxs = &this->m_cell_to_vtx[cid][0];
    auto curr_cell_facets = &this->m_cell_to_facet[cid][0];
    curr_cell_vtxs[0] = edges_as_vtx_pairs[0][0];
    for (std::size_t i = 1; i < edges_as_vtx_pairs.size(); ++i) {
      std::array<IndexType, 3> next;
      for (std::size_t j = 0; j < edges_as_vtx_pairs.size(); ++j) {
        if (edges_as_vtx_pairs[j][0] == curr_cell_vtxs[i - 1]) {
          next = edges_as_vtx_pairs[j];
          break;
        }
      }
      curr_cell_vtxs[i] = next[1];
      curr_cell_facets[i - 1] = next[2];
    }
    // fill last edge
    const auto iback = edges_as_vtx_pairs.size() - 1;
    for (std::size_t j = 0; j < edges_as_vtx_pairs.size(); ++j) {
      if (edges_as_vtx_pairs[j][0] == curr_cell_vtxs[iback]) {
        curr_cell_facets[iback] = edges_as_vtx_pairs[j][2];
        break;
      }
    }
  }
#endif
  // fix the convention that `this->m_facet_to_vtx[fid]` is sorted
  for (IndexType fid = 0; fid < this->m_facet_to_vtx.size(); ++fid) {
    if (this->m_facet_to_vtx[fid][0] > this->m_facet_to_vtx[fid][1]) {
      std::swap(this->m_facet_to_vtx[fid][0], this->m_facet_to_vtx[fid][1]);
      std::swap(this->m_facet_to_cell[fid][0], this->m_facet_to_cell[fid][1]);
    }
  }
}

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::
    buildFacetToCellAndCellToFacetAndFacetToVertex() {
  // the two vertices id the identify an edge
  using EdgeToCellKey = std::array<IndexType, 2>;
  // the two cell ids to which the cell belongs
  // -1 if the edge belongs to one cell only (is on boundary)
  // first cell is the one where the edge is passed with increasing vertex id
  // last element is the edge id
  using EdgeToCellVal = std::array<IndexType, 3>;
  datastructure::CrsMapUncompressed<IndexType> cell_to_facet;
  std::map<EdgeToCellKey, EdgeToCellVal> edge_to_cell_map;
  cell_to_facet.resize(this->m_cell_to_vtx.size());
  // compute the edge to cell map, each edge belong to two elements if
  // internal one if on the boundary
  for (IndexType cell_id = 0; cell_id < this->m_cell_to_vtx.size(); ++cell_id) {
    const auto cell = this->m_cell_to_vtx.getRow(cell_id);
    for (IndexType v_id = 0; v_id < cell.size(); ++v_id) {
      // vertex id of the points in the edge
      const IndexType edge_left = cell[v_id];
      const IndexType edge_right = cell[(v_id + 1) % cell.size()];
      // the vertex id in the edge must be increasing
      // moreover, the one with the "correct" orientation is in the first
      // place
      EdgeToCellVal edge_to_cell_val = {
          static_cast<IndexType>(-1), static_cast<IndexType>(-1),
          static_cast<IndexType>(-1)};
      const std::size_t wrong_orientation = !(edge_left < edge_right);
      EdgeToCellKey edge_to_cell_key =
          wrong_orientation ? EdgeToCellKey{edge_right, edge_left}
                            : EdgeToCellKey{edge_left, edge_right};
      edge_to_cell_val[wrong_orientation] = cell_id;
      auto [it, inserted] =
          edge_to_cell_map.emplace(edge_to_cell_key, edge_to_cell_val);
      if (!inserted) {
        it->second[wrong_orientation] = cell_id;
      } else {
        it->second[2] = edge_to_cell_map.size() - 1;
      }
      cell_to_facet[cell_id].push_back(it->second[2]);
    }
  }
  // fill the data structures
  std::vector<IndexType> edge_vtx_data(edge_to_cell_map.size() * 2);
  this->m_facet_to_cell.resize(edge_to_cell_map.size());
  for (const auto& [edge_vtxs, cells] : edge_to_cell_map) {
    edge_vtx_data[2 * cells[2]] = edge_vtxs[0];
    edge_vtx_data[2 * cells[2] + 1] = edge_vtxs[1];
    this->m_facet_to_cell[cells[2]] = {cells[0], cells[1]};
  }
  using FacetToVtxMap = decltype(this->m_facet_to_vtx);
  this->m_facet_to_vtx = FacetToVtxMap(std::move(edge_vtx_data), {});
  this->m_cell_to_facet = cell_to_facet.template compress<IndexType>();
}

template class Mesh2D<double, int32_t>;
template class Mesh2D<double, uint32_t>;
template class Mesh2D<double, int64_t>;
template class Mesh2D<double, uint64_t>;

namespace internal {
inline std::string getFileExtension(const std::string& filename) {
  std::size_t dotPos = filename.find_last_of('.');

  if (dotPos == std::string::npos || dotPos == 0 ||
      dotPos == filename.length() - 1) {
    return "";
  }

  return filename.substr(dotPos + 1);
}

inline std::vector<std::array<double, 3>> readpts(const std::string& filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cerr << "Error: Could not open file " << filename << std::endl;
    return {};
  }

  std::vector<std::array<double, 3>> points;
  std::string line;
  bool readingPoints = false;
  int num_points = 0;

  while (std::getline(file, line)) {
    std::istringstream iss(line);
    if (line.find("POINTS") != std::string::npos) {
      std::string keyword;
      iss >> keyword;
      iss >> num_points;
      readingPoints = true;
      continue;
    }

    if (readingPoints) {
      std::array<double, 3> point = {};
      while (iss >> point[0] >> point[1] >> point[2]) {
        points.push_back(point);
      }
    }

    if (readingPoints && points.size() >= static_cast<size_t>(num_points)) {
      break;
    }
  }

  file.close();
  return points;
}
}  // namespace internal

namespace mesh2d {

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> read(
    const std::string& filename, bool check_vtxs_unique, bool add_tags) {
  using MeshType = Mesh2D<FloatType, IndexType>;
  vtkSmartPointer<vtkPointSet> unstructured_grid;
  bool read_pts = false;
  // read file
  const auto ext = internal::getFileExtension(filename);
  if (ext == "vtu") {
    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(filename.c_str());
    reader->Update();
    unstructured_grid = reader->GetOutput();
  } else if (ext == "vtk") {
    // vtkPolyDataReader doesnt work on unstructure grid
    // We read the file with GenericDataObjectReader and then downcast
    vtkNew<vtkGenericDataObjectReader> reader;
    reader->SetFileName(filename.c_str());
    reader->Update();
    vtkDataObject* data = reader->GetOutput();
    if (data->IsA("vtkUnstructuredGrid")) {
      unstructured_grid =
          vtkUnstructuredGrid::SafeDownCast(reader->GetOutput());
    }
    if (data->IsA("vtkPolyData")) {
      unstructured_grid = vtkPolyData::SafeDownCast(reader->GetOutput());
    }
    static_assert(
        std::is_same_v<
            decltype(unstructured_grid->GetPoints()->GetPoint(0)), double*>);
    read_pts = true;
  } else {
    assert(false && "File with not supported extension");
  }

  std::vector<std::array<double, 3>> precise_pts;
  if (read_pts) {
    precise_pts = internal::readpts(filename);
  }
  // get points
  std::vector<Point<FloatType, 2>> mesh_vtxs;
  vtkPoints* points = unstructured_grid->GetPoints();
  mesh_vtxs.resize(points->GetNumberOfPoints());
  for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i) {
    const double* point = read_pts ? &precise_pts[i][0] : points->GetPoint(i);
    mesh_vtxs[i][0] = point[0];
    mesh_vtxs[i][1] = point[1];
    assert(point[2] == 0);
  }

  // TODO: should this become a method of mesh to check consistency?
  // TODO: implement query radius instead of looking for the 2 nearest
  if (check_vtxs_unique) {
    datastructure::KDTree<2> tree_vtx(&mesh_vtxs[0][0], mesh_vtxs.size() * 2);
    tree_vtx.build(16, true, true);
    // TODO: loop over each point
    // TODO: normalize distance by point magnitude
    // TODO: put 1e-14 as constant outside
    // TODO: add for 3D
    for (std::size_t vid = 0; vid < mesh_vtxs.size(); ++vid) {
      const auto [dists, indxs] =
          tree_vtx.queryKnn<2.0>(&mesh_vtxs[vid][0], 1, 2);
      if (dists(1, 0) < 1e-6) {
        std::cout << "ERROR: Vertex collision" << std::endl;
        std::exit(-1);
      }
    }
  }

  // get cells
  datastructure::CrsMapUncompressed<IndexType> mesh_cells;
  const IndexType n_cells =
      static_cast<IndexType>(unstructured_grid->GetNumberOfCells());
  mesh_cells.resize(n_cells);
  for (IndexType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);
    const vtkIdType n_points = cell->GetNumberOfPoints();
    for (vtkIdType j = 0; j < n_points; ++j) {
      mesh_cells[i].push_back(cell->GetPointId(j));
    }

    if (cell->GetCellType() == VTK_TRIANGLE) {
      const auto p1 = mesh_vtxs[mesh_cells.getRow(i)[0]];
      const auto p2 = mesh_vtxs[mesh_cells.getRow(i)[1]];
      const auto p3 = mesh_vtxs[mesh_cells.getRow(i)[2]];
      const double cross =
          (p2 - p1)[0] * (p3 - p1)[1] - (p2 - p1)[1] * (p3 - p1)[0];
      if (cross < 0.0) {
        const auto tmp = mesh_cells.getRow(i)[0];
        mesh_cells.getRow(i)[0] = mesh_cells.getRow(i)[1];
        mesh_cells.getRow(i)[1] = tmp;
      }
    }
  }

  if (add_tags) {
    // Get cell's tags
    const auto cells_data = unstructured_grid->GetCellData();
    const IndexType n_cells_arrays =
        static_cast<IndexType>(cells_data->GetNumberOfArrays());

    MeshTag<2> mesh_tag;
    // Cells tags occupy the last cell of the array
    for (IndexType i = 0; i < n_cells_arrays; i++) {
      const std::string tag_name = cells_data->GetArrayName(i);
      assert(cells_data->GetArray(i)->GetNumberOfComponents() == 1);
      const auto cur_array_ptr = cells_data->GetArray(i);
      const IndexType n_elems =
          static_cast<IndexType>(cur_array_ptr->GetNumberOfTuples());
      for (IndexType j = 0; j < n_elems; j++) {
        const size_t first_elem = cur_array_ptr->GetTuple(j)[0];
        mesh_tag.tags[MeshType::CellEnty][tag_name].push_back(first_elem);
      }
    }

    return Mesh2D<FloatType, IndexType>(mesh_vtxs, mesh_cells, mesh_tag);
  } else {
    return Mesh2D<FloatType, IndexType>(mesh_vtxs, mesh_cells);
  }
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements) {
  datastructure::CrsMapUncompressed<IndexType> cell_indices;
  std::vector<Point<FloatType, 2>> vertices;
  // Calculate the step size in x and y direction
  const FloatType x_step = (corner_b[0] - corner_a[0]) / n_divisions[0];
  const FloatType y_step = (corner_b[1] - corner_a[1]) / n_divisions[1];

  // Generate the vertices
  for (IndexType i = 0; i <= n_divisions[0]; ++i) {
    for (IndexType j = 0; j <= n_divisions[1]; ++j) {
      // Compute the x and y coordinates of the vertex
      const FloatType x = corner_a[0] + i * x_step;
      const FloatType y = corner_a[1] + j * y_step;
      vertices.push_back({x, y});
    }
  }

  // Generate the cell indices
  for (IndexType i = 0; i < n_divisions[0]; ++i) {
    for (IndexType j = 0; j < n_divisions[1]; ++j) {
      // Index of the bottom-left vertex of the cell
      const IndexType bottom_left = i * (n_divisions[1] + 1) + j;
      const IndexType bottom_right = (i + 1) * (n_divisions[1] + 1) + j;
      const IndexType top_left = i * (n_divisions[1] + 1) + (j + 1);
      const IndexType top_right = (i + 1) * (n_divisions[1] + 1) + (j + 1);
      // Store the cell as four vertex indices
      if (tria_elements) {
        cell_indices.push_back({bottom_left, bottom_right, top_left});
        cell_indices.push_back({bottom_right, top_right, top_left});
      } else {
        cell_indices.push_back(
            {bottom_left, bottom_right, top_right, top_left});
      }
    }
  }

  return Mesh2D<FloatType, IndexType>{vertices, cell_indices};
}

template Mesh2D<double, int32_t> read<double, int32_t>(
    const std::string&, bool, bool);
template Mesh2D<double, uint32_t> read<double, uint32_t>(
    const std::string&, bool, bool);
template Mesh2D<double, int64_t> read<double, int64_t>(
    const std::string&, bool, bool);
template Mesh2D<double, uint64_t> read<double, uint64_t>(
    const std::string&, bool, bool);

template Mesh2D<double, int32_t> rectangle<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool);
template Mesh2D<double, uint32_t> rectangle<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool);
template Mesh2D<double, int64_t> rectangle<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool);
template Mesh2D<double, uint64_t> rectangle<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool);

}  // namespace mesh2d

}  // namespace geometry
}  // namespace vulpes
