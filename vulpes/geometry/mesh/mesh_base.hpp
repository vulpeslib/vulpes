// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#ifndef VULPES_GEOMETRY_MESH_MESH_BASE_HPP_
#define VULPES_GEOMETRY_MESH_MESH_BASE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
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
#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

enum DataMode : std::uint8_t {
  Ascii = vtkXMLWriterBase::Ascii,
  Binary = vtkXMLWriterBase::Binary,
  Base64 = vtkXMLWriterBase::Appended
};

struct VtuOptions {
  vtkXMLWriterBase::CompressorType compressor_type =
      vtkXMLWriterBase::CompressorType::ZLIB;
  DataMode data_mode = DataMode::Base64;
};

namespace internal {
template <class Archive, typename Scalar, int Size>
void serialize(
    Archive& ar,
    Eigen::Matrix<Scalar, Size, 1>& vec,
    const unsigned int version) {
  for (int i = 0; i < Size; ++i) {
    ar& vec[i];
  }
}
}  // namespace internal

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
class MeshBase {
  static_assert(SelfDim > 0 && SelfDim <= 3);
  static_assert(OuterDim > 0 && OuterDim <= 3);

 public:
  static constexpr IndexType outer_dim = OuterDim;
  static constexpr IndexType self_dim = SelfDim;
  static constexpr IndexType vtx_per_face = self_dim <= 2 ? self_dim : -1;
  static constexpr bool is_manifold = !(outer_dim == self_dim);
  using index_t = IndexType;
  using SelfPoint = Point<FloatType, SelfDim>;
  using DualMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToFacetMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;
  using FacetToCellMap = std::conditional_t<
      is_manifold,
      datastructure::CrsMap<IndexType, IndexType>,
      std::vector<std::array<IndexType, 2>>>;

  using FacetToVtxMap =
      datastructure::CrsMap<IndexType, IndexType, vtx_per_face>;
  using VtxToCellMap = datastructure::CrsMap<IndexType, IndexType>;

  using EdgeVtxs = std::array<IndexType, 2>;
  using EdgeToVtxMap = std::vector<EdgeVtxs>;
  using CellToEdgeMap = datastructure::CrsMap<IndexType, IndexType>;
  using EdgeToCellMap = datastructure::CrsMap<IndexType, IndexType>;

  std::vector<SelfPoint>& getVertexes() { return m_vertexes; }
  const std::vector<SelfPoint>& getVertexes() const { return m_vertexes; }

  DualMap& getDualMap() { return m_dual_graph; }
  const DualMap& getDualMap() const { return m_dual_graph; }

  CellToFacetMap& getCellToFacetMap() { return m_cell_to_facet; }
  const CellToFacetMap& getCellToFacetMap() const { return m_cell_to_facet; }

  CellToVtxMap& getCellToVtxMap() { return m_cell_to_vtx; }
  const CellToVtxMap& getCellToVtxMap() const { return m_cell_to_vtx; }

  FacetToCellMap& getFacetToCellMap() { return m_facet_to_cell; }
  const FacetToCellMap& getFacetToCellMap() const { return m_facet_to_cell; }

  FacetToVtxMap& getFacetToVtxMap() { return m_facet_to_vtx; }
  const FacetToVtxMap& getFacetToVtxMap() const { return m_facet_to_vtx; }

  VtxToCellMap& getVtxToCellMap() { return m_vtx_to_cell; }
  const VtxToCellMap& getVtxToCellMap() const { return m_vtx_to_cell; }

  IndexType numCells() const {
    assert(m_cell_to_facet.size() == m_dual_graph.size());
    assert(m_cell_to_facet.size() == m_cell_to_vtx.size());
    return m_cell_to_facet.size();
  }

  void buildInternalMaps() {
    buildVtxToCell();
    buildCellToFacet();
    buildDualGraph();
  }

  constexpr IndexType nEntity(std::size_t dim) const {
    return static_cast<const Derived*>(this)->nEntity(dim);
  }

  constexpr IndexType nLocEntity(std::size_t dim) const {
    return static_cast<const Derived*>(this)->nEntity(dim);
  }

  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    return static_cast<const Derived*>(this)
        ->template getEntityToCellMap<dim>();
  }

  constexpr static inline bool parallel() { return false; }

  template <class Archive>
  void serialize(Archive& ar, const unsigned int version) {
    ar & m_vertexes;
    ar & m_dual_graph;
    ar & m_cell_to_facet;
    ar & m_cell_to_vtx;
    ar & m_facet_to_cell;
    ar & m_facet_to_vtx;
    ar & m_vtx_to_cell;
  }

  friend bool operator==(const MeshBase& lhs, const MeshBase& rhs) {
    return (lhs.m_vertexes == rhs.m_vertexes) &&
           (lhs.m_dual_graph == rhs.m_dual_graph) &&
           (lhs.m_cell_to_facet == rhs.m_cell_to_facet) &&
           (lhs.m_cell_to_vtx == rhs.m_cell_to_vtx) &&
           (lhs.m_facet_to_cell == rhs.m_facet_to_cell) &&
           (lhs.m_facet_to_vtx == rhs.m_facet_to_vtx) &&
           (lhs.m_vtx_to_cell == rhs.m_vtx_to_cell);
  }

 protected:
  // necessitates m_cell_to_vtx
  void buildVtxToCell() {
    datastructure::CrsMapUncompressed<IndexType> vtx_to_cell;
    for (IndexType cell_id = 0; cell_id < m_cell_to_vtx.size(); ++cell_id) {
      const IndexType n_vtxs = m_cell_to_vtx.getRow(cell_id).size();
      for (IndexType vtx_id = 0; vtx_id < n_vtxs; ++vtx_id) {
        vtx_to_cell.getRow(m_cell_to_vtx(cell_id, vtx_id)).push_back(cell_id);
      }
    }
    m_vtx_to_cell = vtx_to_cell.template compress<IndexType>();
  };

  // necessitates m_facet_to_cell
  void buildCellToFacet() {
    datastructure::CrsMapUncompressed<IndexType> cell_to_facet;
    const IndexType n_facets = m_facet_to_cell.size();
    for (IndexType facet_id = 0; facet_id < n_facets; ++facet_id) {
      for (const auto cell_id : m_facet_to_cell[facet_id]) {
        // if not on the boundary
        if (cell_id != -1) {
          cell_to_facet.getRow(cell_id).push_back(facet_id);
        }
      }
    }
    m_cell_to_facet = cell_to_facet.template compress<IndexType>();
  };

  // necessitates m_cell_to_facet and m_facet_to_cell
  void buildDualGraph() {
    datastructure::CrsMapUncompressed<IndexType> dual_graph;
    for (IndexType cell_id = 0; cell_id < m_cell_to_facet.size(); ++cell_id) {
      for (const auto facet_id : m_cell_to_facet.getRow(cell_id)) {
        for (const auto cell_neigh : m_facet_to_cell[facet_id]) {
          if (cell_neigh != -1 && cell_neigh != cell_id) {
            dual_graph.getRow(cell_id).push_back(cell_neigh);
          }
        }
      }
    }
    m_dual_graph = dual_graph.template compress<IndexType>();
  }

  std::vector<SelfPoint> m_vertexes;
  // strong dual graph (a facet must be in common)
  // the graph is stored as the list of neighbors for each vertex
  DualMap m_dual_graph;
  CellToFacetMap m_cell_to_facet;
  CellToVtxMap m_cell_to_vtx;
  FacetToCellMap m_facet_to_cell;
  // in 1D facets are isomophic to vertices
  FacetToVtxMap m_facet_to_vtx;
  VtxToCellMap m_vtx_to_cell;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_BASE_HPP_
