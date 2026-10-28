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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_GEOMETRY_MESH_MESH_3D_HPP_
#define VULPES_GEOMETRY_MESH_MESH_3D_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkFloatArray.h>
#include <vtkIdList.h>
#include <vtkNew.h>
#include <vtkPointData.h>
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

/**
 * @brief Represents a 3D mesh.
 *
 * @tparam FloatType The floating-point type for vertex coordinates (e.g.,
 * float, double).
 * @tparam IndexType The integer type for indexing vertices, cells, etc. (e.g.,
 * int, long).
 */
template <typename FloatType, typename IndexType>
class Mesh3D : public MeshBase<
                   FloatType,
                   IndexType,
                   3,
                   3,
                   Mesh3D<FloatType, IndexType>> {
 public:
  /**
   * @brief Alias for a 3D point with coordinates of type FloatType.
   */
  using SelfPoint = Point<FloatType, 3>;
  /**
   * @brief Alias for the base class, MeshBase.
   */
  using BaseType =
      MeshBase<FloatType, IndexType, 3, 3, Mesh3D<FloatType, IndexType>>;
  using typename BaseType::CellToVtxMap;
  using typename BaseType::CellToVtxMapUncompressed;

  /**
   * @brief A vector of vectors, where each inner vector holds the vertex
   * indices for the faces of a cell.
   *
   * The format is similar to VTU files and voro++, where the first element of
   * each inner vector is the number of vertices for the first face, followed by
   * the vertex indices, and so on for all faces of the cell.
   */
  using CellsFaceVtxsUncompressed = std::vector<std::vector<IndexType>>;
  using typename BaseType::CellToEdgeMap;
  using typename BaseType::EdgeToCellMap;
  using typename BaseType::EdgeToVtxMap;
  using typename BaseType::EdgeVtxs;

  /**
   * @brief Default constructor. Creates an empty 3D mesh.
   */
  Mesh3D() = default;

  /**
   * @brief Creates a 3D mesh by extruding a 2D mesh.
   *
   * @param mesh_2d The 2D mesh to extrude.
   * @param z_range The range [z_min, z_max] over which to extrude.
   * @param n_elems The number of new cells to create along the extrusion
   * direction (z-axis).
   * @return The new 3D mesh.
   */
  static Mesh3D extrude(
      const Mesh2D<FloatType, IndexType>& mesh_2d,
      const Eigen::Vector<FloatType, 2> z_range,
      IndexType n_elems);

  /**
   * @brief Constructor for creating a 3D mesh from a list of vertices,
   * cell-to-vertex connectivity, and cell-face-vertex connectivity.
   *
   * @param vertexes A vector of 3D points representing the mesh vertices.
   * @param cell_vertices An uncompressed map showing which vertices belong to
   * each cell.
   * @param cells_face_vtxs An uncompressed map showing the vertices of each
   * face for each cell.
   */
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

  /**
   * @brief Constructor for creating a 3D mesh with tags.
   *
   * @param vertexes A vector of 3D points representing the mesh vertices.
   * @param cell_vertices An uncompressed map showing which vertices belong to
   * each cell.
   * @param cells_face_vtxs An uncompressed map showing the vertices of each
   * face for each cell.
   * @param mesh_tags The tags (metadata) to be associated with the mesh
   * entities.
   */
  explicit Mesh3D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices,
      const CellsFaceVtxsUncompressed& cells_face_vtxs,
      const MeshTag<3, IndexType>& mesh_tags)
      : Mesh3D(vertexes, cell_vertices, cells_face_vtxs) {
    this->m_mesh_tags = mesh_tags;
  }

  /**
   * @brief Serializes the mesh data for saving or transferring.
   *
   * @tparam Archive The archive type (e.g., from Boost.Serialization).
   * @param ar The archive to serialize to or from.
   */
  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& static_cast<BaseType&>(*this);
    ar & m_cell_to_edge;
    ar & m_edge_to_cell;
    ar & m_edge_to_vtx;
  }

  /**
   * @brief Compares two Mesh3D objects for equality.
   *
   * @param lhs The left-hand side mesh.
   * @param rhs The right-hand side mesh.
   * @return True if the meshes are identical, false otherwise.
   */
  friend bool operator==(const Mesh3D& lhs, const Mesh3D& rhs) {
    return (static_cast<const BaseType&>(lhs) ==
            static_cast<const BaseType&>(rhs)) &&
           (lhs.m_cell_to_edge == rhs.m_cell_to_edge) &&
           (lhs.m_edge_to_cell == rhs.m_edge_to_cell) &&
           (lhs.m_edge_to_vtx == rhs.m_edge_to_vtx);
  }

  /**
   * @brief Gets a mutable reference to the edge-to-vertex map.
   * @return A mutable reference to the EdgeToVtxMap.
   */
  EdgeToVtxMap& getEdgeToVtxMap() { return m_edge_to_vtx; }
  /**
   * @brief Gets a constant reference to the edge-to-vertex map.
   * @return A constant reference to the EdgeToVtxMap.
   */
  const EdgeToVtxMap& getEdgeToVtxMap() const { return m_edge_to_vtx; }

  /**
   * @brief Gets a mutable reference to the cell-to-edge map.
   * @return A mutable reference to the CellToEdgeMap.
   */
  CellToEdgeMap& getCellToEdgeMap() { return m_cell_to_edge; }
  /**
   * @brief Gets a constant reference to the cell-to-edge map.
   * @return A constant reference to the CellToEdgeMap.
   */
  const CellToEdgeMap& getCellToEdgeMap() const { return m_cell_to_edge; }

  /**
   * @brief Gets a mutable reference to the edge-to-cell map.
   * @return A mutable reference to the EdgeToCellMap.
   */
  EdgeToCellMap& getEdgeToCellMap() { return m_edge_to_cell; }
  /**
   * @brief Gets a constant reference to the edge-to-cell map.
   * @return A constant reference to the EdgeToCellMap.
   */
  const EdgeToCellMap& getEdgeToCellMap() const { return m_edge_to_cell; }

  /**
   * @brief Gets a constant reference to the global edge-to-vertex map.
   * @return A constant reference to the EdgeToVtxMap.
   */
  const auto& getEdgeToVtxGlobalMap() const { return m_edge_to_vtx; }
  /**
   * @brief Gets a constant reference to the global cell-to-edge map.
   * @return A constant reference to the CellToEdgeMap.
   */
  const auto& getCellToEdgeGlobalMap() const { return m_cell_to_edge; }
  /**
   * @brief Gets a constant reference to the global edge-to-cell map.
   * @return A constant reference to the EdgeToCellMap.
   */
  const auto& getEdgeToCellGlobalMap() const { return m_edge_to_cell; }

  /**
   * @brief Returns the number of entities of a specific dimension in the mesh.
   *
   * @param dim The dimension of the entity (0 for vertices, 1 for edges, 2 for
   * faces, 3 for cells).
   * @return The number of entities of the specified dimension.
   */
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
      throw std::invalid_argument("invalid entity dimension");
    }
  }

  /**
   * @brief Returns the entity-to-cell map for a given dimension.
   *
   * @tparam dim The dimension of the entity (0 for vertices, 1 for edges, 2 for
   * faces).
   * @return A constant reference to the corresponding map.
   */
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

  /**
   * @brief Creates a new mesh by agglomerating (merging) cells of the current
   * mesh.
   *
   * @param old_to_new_cell A vector mapping old cell indices to new cell
   * indices.
   * @return The new, agglomerated mesh.
   */
  Mesh3D agglomerate(const std::vector<IndexType>& old_to_new_cell) const {
    auto agg_mesh = this->agglomerateBase(old_to_new_cell);
    PROFILE(agg_mesh.buildEdgeMaps());
    return agg_mesh;
  }

 protected:
  /**
   * @brief Builds the facet-to-cell and facet-to-vertex maps.
   *
   * This method uses the provided cell-face-vertex connectivity to determine
   * which faces belong to which cells and which vertices belong to each face.
   * It correctly identifies shared faces between cells and builds the
   * `m_facet_to_cell` and `m_facet_to_vtx` maps. It relies on the
   * `m_cell_to_vtx` map being already built.
   *
   * @param cells_face_vtxs An uncompressed map showing the vertices of each
   * face for each cell.
   */
  void buildFacetToCellAndFacetToVertex(
      const CellsFaceVtxsUncompressed& cells_face_vtxs);
  /**
   * @brief Builds the edge-related maps.
   *
   * This method computes and populates the `m_edge_to_vtx`, `m_cell_to_edge`,
   * and `m_edge_to_cell` maps. It does this by iterating through all the faces
   * and their vertices, identifying unique edges, and then determining which
   * cells and vertices are connected to each edge.
   */
  void buildEdgeMaps();

  /**
   * @brief A map from edges to their constituent vertices.
   *
   * This is a handy internal map used during the building of other maps.
   */
  EdgeToVtxMap m_edge_to_vtx;
  /**
   * @brief A map from cells to their edges.
   *
   * This is a crucial map, especially for things like finite element method
   * degrees of freedom.
   */
  CellToEdgeMap m_cell_to_edge;
  /**
   * @brief A map from edges to the cells that contain them.
   */
  EdgeToCellMap m_edge_to_cell;
};

extern template class Mesh3D<double, int32_t>;
extern template class Mesh3D<double, uint32_t>;
extern template class Mesh3D<double, int64_t>;
extern template class Mesh3D<double, uint64_t>;

namespace mesh3d {
/**
 * @brief Reads a 3D mesh from a VTU file.
 *
 * This function reads an unstructured grid from a VTU file (a format from the
 * VTK library) and creates a `Mesh3D` object from it. It handles different cell
 * types like polyhedrons and tetrahedrons and can also read associated cell
 * tags.
 *
 * @tparam FloatType The floating-point type.
 * @tparam IndexType The integer type.
 * @param filename The path to the VTU file.
 * @param check_vtxs_unique A boolean flag (not used in the current
 * implementation).
 * @param add_tags A boolean flag to indicate if cell tags should be read.
 * @return A new Mesh3D object.
 */
template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> readVTU(
    const std::string& filename,
    bool check_vtxs_unique = false,
    bool add_tags = true);

/**
 * @brief Creates a rectangular cuboid mesh.
 *
 * This function generates a structured mesh of a rectangular cuboid (a box)
 * defined by two opposite corners. The mesh can be composed of either
 * hexahedral (cube) elements or tetrahedral elements.
 *
 * @tparam FloatType The floating-point type.
 * @tparam IndexType The integer type.
 * @param corner_a The coordinates of the first corner of the cuboid.
 * @param corner_b The coordinates of the opposite corner of the cuboid.
 * @param n_divisions The number of divisions along each axis (x, y, z).
 * @param tetra_elements A boolean flag to determine if the elements should be
 * hexahedrons (false) or if each hexaedron should be cut in six tetrahedrons
 * (true).
 * @return The generated Mesh3D object.
 */
template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> rect_cuboid(
    const Point<FloatType, 3>& corner_a,
    const Point<FloatType, 3>& corner_b,
    const Point<IndexType, 3>& n_divisions,
    bool tetra_elements = false);

///////////////////////////////////////////////////////////////////////////////

extern template Mesh3D<double, int32_t> readVTU<double, int32_t>(
    const std::string&, bool, bool);
extern template Mesh3D<double, uint32_t> readVTU<double, uint32_t>(
    const std::string&, bool, bool);
extern template Mesh3D<double, int64_t> readVTU<double, int64_t>(
    const std::string&, bool, bool);
extern template Mesh3D<double, uint64_t> readVTU<double, uint64_t>(
    const std::string&, bool, bool);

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

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_3D_HPP_
