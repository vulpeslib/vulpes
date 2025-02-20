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

#ifndef VULPES_GEOMETRY_MESH_MESH_2D_HPP_
#define VULPES_GEOMETRY_MESH_MESH_2D_HPP_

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

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
class Mesh2D : public MeshBase<
                   FloatType,
                   IndexType,
                   2,
                   2,
                   Mesh2D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 2>;
  using BaseType =
      MeshBase<FloatType, IndexType, 2, 2, Mesh2D<FloatType, IndexType>>;
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;

  Mesh2D() = default;

  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildMesh();
  }

  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMap& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices;
    buildMesh();
  }

  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& static_cast<BaseType&>(*this);
  }

  friend bool operator==(const Mesh2D& lhs, const Mesh2D& rhs) {
    return static_cast<const BaseType&>(lhs) ==
           static_cast<const BaseType&>(rhs);
  }

  void outputVTU(
      const std::string& filename, const VtuOptions& options = {}) const;

  constexpr IndexType nEntity(std::size_t dim) const {
    if (dim == 0) {
      return this->getVertexes().size();
    } else if (dim == 1) {
      return this->getFacetToCellMap().size();
    } else if (dim == 2) {
      assert(this->m_cell_to_facet.size() == this->m_dual_graph.size());
      return this->getDualMap().size();
    } else {
      assert(false);
      return -1;
    }
  }

  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    if constexpr (dim == 0) {
      return this->getVtxToCellMap();
    } else if constexpr (dim == 1) {
      return this->getFacetToCellMap();
    } else {
      static_assert(dim * 0);
    }
  }

 protected:
  void buildMesh() {
    buildFacetToCellAndCellToFacetAndFacetToVertex();
    this->buildVtxToCell();
    this->buildDualGraph();
  }
  // necessitates m_cell_to_vtx
  void buildFacetToCellAndCellToFacetAndFacetToVertex();
};

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::outputVTU(
    const std::string& filename, const VtuOptions& options) const {
  vtkNew<vtkUnstructuredGrid> unstructured_grid;

  // set vertices
  vtkNew<vtkPoints> points;
  for (const auto& point : this->m_vertexes) {
    points->InsertNextPoint(point[0], point[1], 0.0);
  }
  unstructured_grid->SetPoints(points);

  // set cells
  vtkNew<vtkCellArray> cells;
  for (IndexType cell_id = 0; cell_id < this->m_cell_to_vtx.size(); ++cell_id) {
    const auto cell = this->m_cell_to_vtx.getRow(cell_id);
    vtkNew<vtkPolygon> vtk_cell;
    vtk_cell->GetPointIds()->SetNumberOfIds(cell.size());
    for (IndexType i = 0; i < cell.size(); ++i) {
      vtk_cell->GetPointIds()->SetId(i, cell[i]);
    }
    cells->InsertNextCell(vtk_cell);
  }
  unstructured_grid->SetCells(VTK_POLYGON, cells);

  // save
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName(filename.c_str());
  writer->SetInputData(unstructured_grid);
  writer->SetCompressorType(options.compressor_type);
  writer->SetDataMode(options.data_mode);
  writer->Write();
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
      std::size_t wrong_orientation = !(edge_left < edge_right);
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
    const std::string& filename, bool check_vtxs_unique = true) {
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
    vtkNew<vtkPolyDataReader> reader;
    reader->SetFileName(filename.c_str());
    reader->Update();
    unstructured_grid = reader->GetOutput();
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
    const auto [dists, indxs] = tree_vtx.queryKnn<2.0>(&mesh_vtxs[0][0], 1, 2);
    if (dists(1, 0) < 1e-14) {
      std::cout << "ERROR: Vertex collision" << std::endl;
      std::exit(-1);
    }
  }

  // get cells
  datastructure::CrsMapUncompressed<IndexType> mesh_cells;
  const vtkIdType n_cells = unstructured_grid->GetNumberOfCells();
  for (vtkIdType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);
    const int32_t n_points = static_cast<int32_t>(cell->GetNumberOfPoints());
    for (int32_t j = 0; j < n_points; ++j) {
      mesh_cells.getRow(i).push_back(cell->GetPointId(j));
    }
  }

  return Mesh2D<FloatType, IndexType>{mesh_vtxs, mesh_cells};
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements = false) {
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

}  // namespace mesh2d

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_2D_HPP_
