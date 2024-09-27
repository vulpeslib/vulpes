// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#ifndef VULPES_GEOMETRY_MESH_HPP_
#define VULPES_GEOMETRY_MESH_HPP_

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>

#include "vulpes/datastructure/crs_map.hpp"

namespace vulpes {
namespace geometry {

template <typename DataType, std::size_t Dim>
using Point = Eigen::Matrix<DataType, Dim, 1, Eigen::ColMajor>;

template <typename FloatType, typename IndexType, IndexType OuterDim,
          IndexType SelfDim, typename Derived>
class MeshBase {
 public:
  static constexpr IndexType outer_dim = OuterDim;
  static constexpr IndexType self_dim = SelfDim;
  static constexpr bool is_manifold = !(outer_dim == self_dim);
  using SelfPoint = Point<FloatType, SelfDim>;

 protected:
  void buildDualGraph() {
    return static_cast<Derived *>(this)->buildDualGraph();
  }

  std::vector<SelfPoint> m_vertexes;
  datastructure::CrsMap<IndexType, IndexType> m_dual_graph;
};

template <typename FloatType, typename IndexType>
class Mesh2D : public MeshBase<FloatType, IndexType, 2, 2,
                               Mesh2D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 2>;
  using EdgeToCellKey = std::array<IndexType, 2>;
  using EdgeToCellVal = std::array<IndexType, 2>;
  using EdgeToCellElem = std::pair<EdgeToCellKey, EdgeToCellVal>;
  using EdgeToCellMap = std::vector<EdgeToCellElem>;

  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMapUncompressed =
      datastructure::CrsMapUncompressed<IndexType, IndexType>;

  explicit Mesh2D(const std::vector<SelfPoint> &vertexes,
                  const CellToVtxMapUncompressed &cell_vertices)
      : m_cell_vertices(cell_vertices.compress()) {
    this->m_vertexes = vertexes;
    recomputeInternalRepresentation();
  }

  explicit Mesh2D(const std::vector<SelfPoint> &vertexes,
                  const CellToVtxMap &cell_vertices)
      : m_cell_vertices(cell_vertices) {
    this->m_vertexes = vertexes;
    recomputeInternalRepresentation();
  }

  void recomputeInternalRepresentation() { computeEdgeToCell(); }

  const EdgeToCellMap &getEdgeToCellMap() const { return m_edge_to_cell_map; }
  const CellToVtxMap &getCellToVtxMap() const { return m_cell_vertices; }

  std::vector<SelfPoint> &getVertexes() { return this->m_vertexes; }
  const std::vector<SelfPoint> &getVertexes() const { return this->m_vertexes; }

  void outputVTK(const std::string &filename) const;
  void buildDualGraph() {};

 protected:
  void computeEdgeToCell();

  CellToVtxMap m_cell_vertices;
  EdgeToCellMap m_edge_to_cell_map;
};

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::outputVTK(
    const std::string &filename) const {
  std::ofstream vtkFile(filename);

  if (!vtkFile.is_open()) {
    std::cerr << "Error opening file: " << filename << std::endl;
    return;
  }

  // Write the header
  vtkFile << "# vtk DataFile Version 3.0\n";
  vtkFile << "VTK Polygon Data - Create by Vulpes\n";
  vtkFile << "ASCII\n";
  vtkFile << "DATASET POLYDATA\n";

  // Write the points
  vtkFile << "POINTS " << this->m_vertexes.size() << " float\n";
  for (const auto &point : this->m_vertexes) {
    vtkFile << point[0] << " " << point[1] << " " << 0.0 << "\n";
  }

  // Count total number of indices in all polygons
  size_t totalIndices = 0;
  for (IndexType i = 0; i < m_cell_vertices.size(); ++i) {
    // 1 for the count, then the vertices
    totalIndices += 1 + m_cell_vertices.getRow(i).size();
  }

  // Write the polygons
  vtkFile << "POLYGONS " << m_cell_vertices.size() << " " << totalIndices
          << "\n";
  for (IndexType i = 0; i < m_cell_vertices.size(); ++i) {
    const auto cell = m_cell_vertices.getRow(i);
    vtkFile << cell.size();
    for (IndexType j = 0; j < cell.size(); ++j) {
      vtkFile << " " << cell[j];
    }
    vtkFile << "\n";
  }

  vtkFile.close();
  std::cout << "VTK file written to " << filename << std::endl;
}

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::computeEdgeToCell() {
  // compute the edge to cell map, each edge belong to two elements if
  // internal one if on the boundary
  std::map<EdgeToCellKey, EdgeToCellVal> edge_to_cell_map;
  for (IndexType cell_id = 0; cell_id < m_cell_vertices.size(); ++cell_id) {
    const auto cell = m_cell_vertices.getRow(cell_id);
    for (IndexType v_id = 0; v_id < cell.size(); ++v_id) {
      // vertex id of the points in the edge
      const IndexType edge_left = cell[v_id];
      const IndexType edge_right = cell[(v_id + 1) % cell.size()];
      // the vertex id in the edge must be increasing
      // moreover, the one with the "correct" orientation is in the first
      // place
      if (edge_left < edge_right) {
        auto [it, inserted] = edge_to_cell_map.emplace(
            EdgeToCellKey{edge_left, edge_right}, EdgeToCellVal{cell_id, -1});
        if (!inserted) {
          it->second[0] = cell_id;
        }
      } else {
        auto [it, inserted] = edge_to_cell_map.emplace(
            EdgeToCellKey{edge_right, edge_left}, EdgeToCellVal{-1, cell_id});
        if (!inserted) {
          it->second[1] = cell_id;
        }
      }
    }
  }
  m_edge_to_cell_map.assign(edge_to_cell_map.begin(), edge_to_cell_map.end());
}

// TODO: specializations for fixes dimensions
// TODO: specialization for cartesian mesh

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_HPP_