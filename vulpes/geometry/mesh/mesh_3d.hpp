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

#ifndef VULPES_GEOMETRY_MESH_MESH_3D_HPP_
#define VULPES_GEOMETRY_MESH_MESH_3D_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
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
#include "vulpes/geometry/mesh/mesh_2d.hpp"
#include "vulpes/geometry/mesh/mesh_base.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
class Mesh3D : public MeshBase<
                   FloatType,
                   IndexType,
                   3,
                   3,
                   Mesh3D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 3>;
  using BaseType =
      MeshBase<FloatType, IndexType, 3, 3, Mesh3D<FloatType, IndexType>>;
  using typename BaseType::CellToVtxMap;
  using typename BaseType::CellToVtxMapUncompressed;
  // for each cell a vector with the vertex indices of each face of that cell
  // (like in VTU and voro++)
  using CellsFaceVtxsUncompressed = std::vector<std::vector<IndexType>>;
  using typename BaseType::CellToEdgeMap;
  using typename BaseType::EdgeToCellMap;
  using typename BaseType::EdgeToVtxMap;
  using typename BaseType::EdgeVtxs;

  Mesh3D() = default;

  static Mesh3D extrude(
      const Mesh2D<FloatType, IndexType>& mesh_2d,
      const Eigen::Vector<FloatType, 2> z_range,
      IndexType n_elems);

  explicit Mesh3D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices,
      const CellsFaceVtxsUncompressed& cells_face_vtxs) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildFacetToCellAndFacetToVertex(cells_face_vtxs);
    this->buildInternalMaps();
    buildEdgeMaps();
  }

  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& static_cast<BaseType&>(*this);
    ar & m_cell_to_edge;
    ar & m_edge_to_cell;
    ar & m_edge_to_vtx;
  }

  friend bool operator==(const Mesh3D& lhs, const Mesh3D& rhs) {
    return (static_cast<const BaseType&>(lhs) ==
            static_cast<const BaseType&>(rhs)) &&
           (lhs.m_cell_to_edge == rhs.m_cell_to_edge) &&
           (lhs.m_edge_to_cell == rhs.m_edge_to_cell) &&
           (lhs.m_edge_to_vtx == rhs.m_edge_to_vtx);
  }

  EdgeToVtxMap& getEdgeToVtxMap() { return m_edge_to_vtx; }
  const EdgeToVtxMap& getEdgeToVtxMap() const { return m_edge_to_vtx; }

  CellToEdgeMap& getCellToEdgeMap() { return m_cell_to_edge; }
  const CellToEdgeMap& getCellToEdgeMap() const { return m_cell_to_edge; }

  EdgeToCellMap& getEdgeToCellMap() { return m_edge_to_cell; }
  const EdgeToCellMap& getEdgeToCellMap() const { return m_edge_to_cell; }

  const auto& getEdgeToVtxGlobalMap() const { return m_edge_to_vtx; }
  const auto& getCellToEdgeGlobalMap() const { return m_cell_to_edge; }
  const auto& getEdgeToCellGlobalMap() const { return m_edge_to_cell; }

  constexpr IndexType nEntity(std::size_t dim) const {
    if (dim == 0) {
      return this->getVertexes().size();
    } else if (dim == 1) {
      return this->getEdgeToCellMap().size();
    } else if (dim == 2) {
      return this->getFacetToCellMap().size();
    } else if (dim == 3) {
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
      return this->getEdgeToCellMap();
    } else if constexpr (dim == 2) {
      return this->getFacetToCellMap();
    } else {
      static_assert(dim * 0);
    }
  }

  Mesh3D agglomerate(const std::vector<IndexType>& old_to_new_cell) const {
    auto agg_mesh = this->agglomerateBase(old_to_new_cell);
    PROFILE(agg_mesh.buildEdgeMaps());
    return agg_mesh;
  }

 protected:
  // necessitates also m_cell_to_vtx
  void buildFacetToCellAndFacetToVertex(
      const CellsFaceVtxsUncompressed& cells_face_vtxs);
  void buildEdgeMaps();

  // handy for building the C2E and E2C maps
  EdgeToVtxMap m_edge_to_vtx;
  // needed by the dof handler
  CellToEdgeMap m_cell_to_edge;
  EdgeToCellMap m_edge_to_cell;
};

extern template class Mesh3D<double, int32_t>;
extern template class Mesh3D<double, uint32_t>;
extern template class Mesh3D<double, int64_t>;
extern template class Mesh3D<double, uint64_t>;

namespace mesh3d {
template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> readVTU(
    const std::string& filename, bool /*check_vtxs_unique*/ = false);

template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> rect_cuboid(
    const Point<FloatType, 3>& corner_a,
    const Point<FloatType, 3>& corner_b,
    const Point<IndexType, 3>& n_divisions,
    bool tetra_elements = false);

extern template Mesh3D<double, int32_t> readVTU<double, int32_t>(
    const std::string&, bool);
extern template Mesh3D<double, uint32_t> readVTU<double, uint32_t>(
    const std::string&, bool);
extern template Mesh3D<double, int64_t> readVTU<double, int64_t>(
    const std::string&, bool);
extern template Mesh3D<double, uint64_t> readVTU<double, uint64_t>(
    const std::string&, bool);

extern template Mesh3D<double, int32_t> rect_cuboid<double, int32_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<int32_t, 3>&,
    bool);
extern template Mesh3D<double, uint32_t> rect_cuboid<double, uint32_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<uint32_t, 3>&,
    bool);
extern template Mesh3D<double, int64_t> rect_cuboid<double, int64_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<int64_t, 3>&,
    bool);
extern template Mesh3D<double, uint64_t> rect_cuboid<double, uint64_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<uint64_t, 3>&,
    bool);
}  // namespace mesh3d

template <typename FloatType, typename IndexType>
void perturbInternalVertices(
    vulpes::geometry::Mesh3D<FloatType, IndexType>& mesh,
    double amplitude = 0.04) {
  std::mt19937 gen(42); // seed fisso per riproducibilità
  std::uniform_real_distribution<FloatType> dist(-amplitude, amplitude);

  auto& vertices = mesh.getVertexes();
  for (auto& vtx : vertices) {
    // Controlla se il vertice è interno (tutte le coordinate non su bordo)
    bool is_internal = true;
    for (int d = 0; d < 3; ++d) {
      if (vtx[d] == 0.0 || vtx[d] == 1.0) {
        is_internal = false;
        break;
      }
    }
    if (is_internal) {
      for (int d = 0; d < 3; ++d)
        vtx[d] += dist(gen);
    }
  }
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_3D_HPP_
