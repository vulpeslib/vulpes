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
  static_assert(SelfDim > 0 && SelfDim <= 3);
  static_assert(OuterDim > 0 && OuterDim <= 3);

 public:
  static constexpr IndexType outer_dim = OuterDim;
  static constexpr IndexType self_dim = SelfDim;
  static constexpr bool is_manifold = !(outer_dim == self_dim);
  using SelfPoint = Point<FloatType, SelfDim>;
  using DualMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToFacetMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using FacetToCellMap =
      std::conditional_t<is_manifold,
                         datastructure::CrsMap<IndexType, IndexType>,
                         std::vector<std::array<IndexType, 2>>>;
  using FacetToVtxMap =
      datastructure::CrsMap<IndexType, IndexType, SelfDim <= 2 ? SelfDim : -1>;
  using VtxToCellMap = datastructure::CrsMap<IndexType, IndexType>;

  std::vector<SelfPoint> &getVertexes() { return m_vertexes; }
  const std::vector<SelfPoint> &getVertexes() const { return m_vertexes; }

  DualMap &getDualMap() { return m_dual_graph; }
  const DualMap &getDualMap() const { return m_dual_graph; }

  CellToFacetMap &getCellToFacetMap() { return m_cell_to_facet; }
  const CellToFacetMap &getCellToFacetMap() const { return m_cell_to_facet; }

  CellToVtxMap &getCellToVtxMap() { return m_cell_to_vtx; }
  const CellToVtxMap &getCellToVtxMap() const { return m_cell_to_vtx; }

  FacetToCellMap &getFacetToCellMap() { return m_facet_to_cell; }
  const FacetToCellMap &getFacetToCellMap() const { return m_facet_to_cell; }

  FacetToVtxMap &getFacetToVtxMap() { return m_facet_to_vtx; }
  const FacetToVtxMap &getFacetToVtxMap() const { return m_facet_to_vtx; }

  VtxToCellMap &getVtxToCellMap() { return m_vtx_to_cell; }
  const VtxToCellMap &getVtxToCellMap() const { return m_vtx_to_cell; }

 protected:
  // necessitates m_cell_to_vtx
  void buildFacetToCellAndFacetToVertex() {
    return static_cast<Derived *>(this)->buildFacetToCellAndFacetToVertex();
  }

  // necessitates m_cell_to_vtx
  void buildVtxToCell() {
    datastructure::CrsMapUncompressed<IndexType, IndexType> vtx_to_cell;
    for (IndexType cell_id = 0; cell_id < m_cell_to_vtx.size(); ++cell_id) {
      for (IndexType vtx_id = 0; vtx_id < m_cell_to_vtx.getRow(cell_id).size();
           ++vtx_id) {
        vtx_to_cell.getRow(m_cell_to_vtx.getRow(cell_id)[vtx_id])
            .push_back(cell_id);
      }
    }
    m_vtx_to_cell = vtx_to_cell.compress();
  };

  // necessitates m_facet_to_cell
  void buildCellToFacet() {
    datastructure::CrsMapUncompressed<IndexType, IndexType> cell_to_facet;
    for (IndexType facet_id = 0; facet_id < m_facet_to_cell.size();
         ++facet_id) {
      for (const auto cell_id : m_facet_to_cell.getRow(facet_id)) {
        cell_to_facet.getRow(cell_id).push_back(facet_id);
      }
    }
    m_cell_to_facet = cell_to_facet.compress();
  };

  // necessitates m_cell_to_facet and m_facet_to_cell
  void buildDualGraph() {
    datastructure::CrsMapUncompressed<IndexType, IndexType> dual_graph;
    for (IndexType cell_id = 0; cell_id < m_cell_to_facet.size(); ++cell_id) {
      for (const auto facet_id : m_cell_to_facet.getRow(cell_id)) {
        for (const auto cell_neigh : m_facet_to_cell.getRow(facet_id)) {
          if (cell_neigh != cell_id) {
            dual_graph.getRow(cell_id).push_back(cell_neigh);
          }
        }
      }
    }
    m_dual_graph = dual_graph.compress();
  }

  std::vector<SelfPoint> m_vertexes;
  // strong dual graph (a facet must be in common)
  // the graph is stored as the list of neighbors for each vertex
  DualMap m_dual_graph;
  CellToFacetMap m_cell_to_facet;
  CellToVtxMap m_cell_to_vtx;
  FacetToCellMap m_facet_to_cell;
  FacetToVtxMap m_facet_to_vtx;
  VtxToCellMap m_vtx_to_cell;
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
                  const CellToVtxMapUncompressed &cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.compress();
    recomputeInternalRepresentation();
  }

  explicit Mesh2D(const std::vector<SelfPoint> &vertexes,
                  const CellToVtxMap &cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices;
    recomputeInternalRepresentation();
  }

  void recomputeInternalRepresentation() { buildFacetToCellAndFacetToVertex(); }

  void outputVTK(const std::string &filename) const;

 protected:
  // necessitates m_cell_to_vtx
  void buildFacetToCellAndFacetToVertex();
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
  for (IndexType i = 0; i < this->m_cell_to_vtx.size(); ++i) {
    // 1 for the count, then the vertices
    totalIndices += 1 + this->m_cell_to_vtx.getRow(i).size();
  }

  // Write the polygons
  vtkFile << "POLYGONS " << this->m_cell_to_vtx.size() << " " << totalIndices
          << "\n";
  for (IndexType i = 0; i < this->m_cell_to_vtx.size(); ++i) {
    const auto cell = this->m_cell_to_vtx.getRow(i);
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
void Mesh2D<FloatType, IndexType>::buildFacetToCellAndFacetToVertex() {
  // compute the edge to cell map, each edge belong to two elements if
  // internal one if on the boundary
  std::map<EdgeToCellKey, EdgeToCellVal> edge_to_cell_map;
  for (IndexType cell_id = 0; cell_id < this->m_cell_to_vtx.size(); ++cell_id) {
    const auto cell = this->m_cell_to_vtx.getRow(cell_id);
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
  // fill the data structures
  std::vector<IndexType> edge_vtx_data;
  for (const auto &[edge_vtxs, cells] : edge_to_cell_map) {
    edge_vtx_data.insert(edge_vtx_data.end(), edge_vtxs.begin(),
                         edge_vtxs.end());
    this->m_facet_to_cell.push_back(cells);
  }
  using FacetToVtxMap = decltype(this->m_facet_to_vtx);
  this->m_facet_to_vtx = FacetToVtxMap(edge_vtx_data, {});
}

// TODO: specializations for fixes dimensions
// TODO: specialization for cartesian mesh

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_HPP_