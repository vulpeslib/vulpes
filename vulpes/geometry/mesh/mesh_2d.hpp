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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_GEOMETRY_MESH_MESH_2D_HPP_
#define VULPES_GEOMETRY_MESH_MESH_2D_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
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
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief A class for a 2D mesh, inheriting from MeshBase.
 * @details This class provides a specific implementation for a two-dimensional
 * mesh composed of polygonal cells. It defines strict ordering rules to ensure
 * consistency, which is important for many numerical algorithms.
 *
 * ## Mesh Properties and Ordering Rules:
 * - **Cell to Vertex**: Vertices defining a cell are always ordered
 * counter-clockwise (CCW).
 * - **Cell to Facet**: Facets (edges) of a cell are ordered to follow the CCW
 * sequence of vertices.
 * - **Facet to Vertex**: The two vertices of a facet are always ordered by
 * their index, from smallest to largest.
 * - **Facet to Cell**: For an interior facet separating two cells, the
 * **first** cell in the map is the one whose CCW orientation is consistent with
 * the facet's direction. The **second** cell is the neighbor. For a boundary
 * facet, one of the cell indices will be `UNDEF`.
 *
 * @tparam FloatType The data type for floating-point numbers (e.g., `float` or
 * `double`).
 * @tparam IndexType The data type for indices (e.g., `int` or `std::size_t`).
 */
template <typename FloatType, typename IndexType>
class Mesh2D : public MeshBase<
                   FloatType,
                   IndexType,
                   2,
                   2,
                   Mesh2D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 2>;  //!< Alias for a 2D point.
  //!< Alias for the base class type.
  using BaseType =
      MeshBase<FloatType, IndexType, 2, 2, Mesh2D<FloatType, IndexType>>;
  //!< Alias for the map from cells to vertices.
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  //!< Alias for the uncompressed version of the cell-to-vertex map.
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;
  //!< A special value used to represent an undefined or invalid index.
  static inline constexpr IndexType UNDEF = static_cast<IndexType>(-1);

  /**
   * @brief Default constructor. Creates an empty mesh.
   */
  Mesh2D() = default;

  /**
   * @brief Constructs a mesh from vertices and an uncompressed cell-to-vertex
   * map.
   * @param vertexes A vector of 2D points representing the mesh vertices.
   * @param cell_vertices An uncompressed map where each row contains the vertex
   * indices for a cell.
   */
  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildMesh();
  }

  /**
   * @brief Constructs a mesh from vertices and a compressed cell-to-vertex map.
   * @param vertexes A vector of 2D points representing the mesh vertices.
   * @param cell_vertices A compressed map where each row contains the vertex
   * indices for a cell.
   */
  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMap& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices;
    buildMesh();
  }

  /**
   * @brief Constructs a mesh from vertices, a cell-to-vertex map, and tags.
   * @param vertexes A vector of 2D points representing the mesh vertices.
   * @param cell_vertices A compressed map of cell vertices.
   * @param tags A MeshTag object containing labels for mesh entities.
   */
  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMap& cell_vertices,
      const MeshTag<2, IndexType>& tags)
      : Mesh2D(vertexes, cell_vertices) {
    this->m_mesh_tags = tags;
  };

  /**
   * @brief Constructs a mesh from vertices, an uncompressed cell-to-vertex map,
   * and tags.
   * @param vertexes A vector of 2D points representing the mesh vertices.
   * @param cell_vertices An uncompressed map of cell vertices.
   * @param tags A MeshTag object containing labels for mesh entities.
   */
  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices,
      const MeshTag<2, IndexType>& tags)
      : Mesh2D(vertexes, cell_vertices) {
    this->m_mesh_tags = tags;
  };

  /**
   * @brief Serializes the mesh data by calling the base class's serialization.
   * @param ar The archive object to write to or read from.
   */
  template <class Archive>
  void serialize(Archive& ar, const unsigned int /*version*/) {
    ar& static_cast<BaseType&>(*this);
  }

  /**
   * @brief Checks if two 2D meshes are identical by comparing their base class
   * data.
   * @param lhs The left-hand side mesh.
   * @param rhs The right-hand side mesh.
   * @return `true` if the meshes are equal, `false` otherwise.
   */
  friend bool operator==(const Mesh2D& lhs, const Mesh2D& rhs) {
    return static_cast<const BaseType&>(lhs) ==
           static_cast<const BaseType&>(rhs);
  }

  /**
   * @brief Returns the total number of entities of a given dimension.
   * @param dim The dimension of the entity: 0 for vertices, 1 for facets
   * (edges), 2 for cells.
   * @return The number of entities of the specified dimension.
   */
  constexpr IndexType nEntity(std::size_t dim) const {
    if (dim == 0) {
      return this->getVertexes().size();
    } else if (dim == 1) {
      return this->getFacetToCellMap().size();
    } else if (dim == 2) {
      assert(this->m_cell_to_facet.size() == this->m_dual_graph.size());
      return this->getDualMap().size();
    } else {
      throw std::invalid_argument("invalid entity dimension");
    }
  }

  /**
   * @brief Gets the connectivity map from a given entity dimension to cells.
   * @tparam dim The dimension of the entity (0 for vertices, 1 for facets).
   * @return A constant reference to the requested map (e.g., vertex-to-cell).
   */
  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    if constexpr (dim == 0) {
      return this->getVtxToCellMap();
    } else if constexpr (dim == 1) {
      return this->getFacetToCellMap();
    } else {
      static_assert(
          dim < 2, "Dimension for getEntityToCellMap must be 0 or 1.");
    }
  }

  /**
   * @brief Creates a new, coarser mesh by grouping cells together.
   * @details This method extends the base agglomeration by performing an
   * extra step to fix the ordering of vertices and facets to ensure the new
   * mesh follows the required CCW ordering conventions.
   * @param old_to_new_cell A vector mapping each old cell to a new, larger cell
   * ID.
   * @return A new `Mesh2D` object representing the agglomerated mesh.
   */
  Mesh2D agglomerate(const std::vector<IndexType>& old_to_new_cell) const {
    auto agg_mesh = this->agglomerateBase(old_to_new_cell);
    agg_mesh.fixVertexAndFacetsOrders();
    return agg_mesh;
  }

  /**
   * @brief Creates a new mesh from a subset of cells of the current mesh.
   * @param cell_ids A vector of cell indices to include in the new mesh.
   * @return A new `Mesh2D` object containing only the specified cells.
   */
  Mesh2D subMesh(const std::vector<IndexType>& cell_ids) const;

 protected:
  /**
   * @brief Builds all the necessary connectivity maps for the mesh.
   * @details This is a helper function called by the constructors to build the
   * full mesh structure from the initial vertex and cell-to-vertex data.
   */
  void buildMesh() {
    buildFacetToCellAndCellToFacetAndFacetToVertex();
    this->buildVtxToCell();
    this->buildDualGraph();
  }

  /**
   * @brief Builds the core connectivity maps relating facets (edges) to cells
   * and vertices.
   * @details This setup function constructs the mesh's  topology from  the list
   * of vertices that form each cell (`m_cell_to_vtx`). It simultaneously
   * populates three data structures: `m_facet_to_cell`, `m_cell_to_facet`, and
   * `m_facet_to_vtx`.
   *
   * @note This function is called internally by the mesh constructors. It
   * requires the `m_cell_to_vtx` map to be correctly populated beforehand.
   */
  void buildFacetToCellAndCellToFacetAndFacetToVertex();

  /**
   * @brief Enforces the CCW ordering conventions for the mesh.
   * @details After operations like agglomeration, the ordering of vertices
   * within cells and facets might be incorrect. This function iterates through
   * the mesh and reorders them to match the class's specified properties.
   */
  void fixVertexAndFacetsOrders();
};

extern template class Mesh2D<double, int32_t>;
extern template class Mesh2D<double, uint32_t>;
extern template class Mesh2D<double, int64_t>;
extern template class Mesh2D<double, uint64_t>;

namespace mesh2d {

namespace internal {

/**
 * @brief Builds a 2D Cartesian grid that encloses a given mesh.
 * @details To avoid numerical rounding the bounding box is enlarged by a small
 * factor
 * @param mesh The input mesh used to determine the boundaries.
 * @param n_cells_x The number of grid cells along the x-axis.
 * @param stretch A factor to stretch the grid cells in the y-direction relative
 * to the x-direction.
 * @return An array of two vectors, representing the grid line coordinates for
 * the x and y axes.
 */
template <typename FloatType, typename IndexType>
std::array<std::vector<FloatType>, 2> buildCartesianBbox(
    const Mesh2D<FloatType, IndexType>& mesh,
    IndexType n_cells_x,
    FloatType stretch) {
  constexpr auto MAX = std::numeric_limits<FloatType>::max();
  Point<FloatType, 2> min_corner = Point<FloatType, 2>::Ones() * MAX;
  Point<FloatType, 2> max_corner = -Point<FloatType, 2>::Ones() * MAX;
  for (const auto& point : mesh.getVertexes()) {
    min_corner = min_corner.cwiseMin(point);
    max_corner = max_corner.cwiseMax(point);
  }
  // avoid exact match of cartesian grid with mesh by adding little extra space
  const Point<FloatType, 2> bbox_size = max_corner - min_corner;
  constexpr auto DELTA = 1e-2;
  min_corner -= bbox_size * DELTA;
  max_corner(0) += bbox_size(0) * DELTA;
  using Vectord = Eigen::Vector<FloatType, -1>;
  const Vectord x_grid =
      Vectord::LinSpaced(n_cells_x + 1, min_corner(0), max_corner(0));
  std::array<FloatType, 2> h = {(max_corner(0) - min_corner(0)) / n_cells_x, 0};
  h[1] = h[0] * stretch;
  std::array<std::vector<FloatType>, 2> grids = {
      std::vector<FloatType>{min_corner[0]},
      std::vector<FloatType>{min_corner[1]}};
  for (std::size_t d = 0; d < 2; ++d) {
    std::size_t i = 1;
    do {
      grids[d].push_back(grids[d][0] + i * h[d]);
      i++;
    } while (grids[d].back() < max_corner(d));
  }
  return grids;
}
}  // namespace internal

/**
 * @brief Creates a new mesh by intersecting an existing mesh with a Cartesian
 * grid.
 * @details This function "cuts" the boundary of the input mesh with the grid
 * lines, resulting in a new, less complex mesh. Small fragments created during
 * intersection with the boundary can be merged into larger cells based on a
 * threshold.
 * @param mesh The original mesh to intersect.
 * @param grids The Cartesian grid lines (x and y coordinates).
 * @param agglomeration_threshold A threshold (relative to cell area) below
 * which small cells are merged.
 * @return A new `Mesh2D` object representing the intersected mesh.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> intersectCartesianGrid(
    const Mesh2D<FloatType, IndexType>& mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    FloatType agglomeration_threshold = 0.25);

/**
 * @brief Creates a new mesh by intersecting an existing mesh with a Cartesian
 * grid.
 * @details This function "cuts" the boundary of the input mesh with the grid
 * lines, resulting in a new, less complex mesh. Small fragments created during
 * intersection with the boundary can be merged into larger cells based on a
 * threshold.
 * @param mesh The original mesh to intersect.
 * @param n_cells_x The number of grid cells to create along the x-axis.
 * @param stretch A factor to stretch the grid cells in the y-direction.
 * @param agglomeration_threshold A threshold (relative to cell area) below
 * which small cells are merged.
 * @return A new `Mesh2D` object representing the intersected mesh.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> intersectCartesianGrid(
    const Mesh2D<FloatType, IndexType>& mesh,
    IndexType n_cells_x,
    FloatType stretch = 1,
    FloatType agglomeration_threshold = 0.25) {
  const auto grids = internal::buildCartesianBbox(mesh, n_cells_x, stretch);
  return intersectCartesianGrid(mesh, grids, agglomeration_threshold);
};

/**
 * @brief Merges two separate meshes into a single mesh.
 * @details This function combines the vertices and cells from two meshes. It
 * can identify and merge vertices that are very close to each other, based on
 * the specified tolerances.
 * @warning If the boundaries are not completely matching the merging will
 * fails. This does not mean that the tolerances must be zero but the
 * discretization of the matching boundary must be the same (e.g., you can merge
 * two edges (0, 0)-(1, 0) and (eps, eps)-(1-eps, -eps) but you cannot merge
 * (0,0)-(0.5,0)-(1,0) with (0,0)-(1,0))
 * @param mesh_a The first mesh.
 * @param mesh_b The second mesh.
 * @param atol Absolute tolerance for merging vertices.
 * @param rtol Relative tolerance for merging vertices.
 * @return A new `Mesh2D` object containing both input meshes.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> mergeMeshes(
    const Mesh2D<FloatType, IndexType>& mesh_a,
    const Mesh2D<FloatType, IndexType>& mesh_b,
    FloatType atol = 0.0,
    FloatType rtol = 1e-4);

/**
 * @brief Reads a mesh from a .vtk or .vtu file and creates a Mesh2D object.
 * @param filename The path to the mesh file.
 * @param check_vtxs_unique If true, checks for duplicate vertices and raises
 * warnings.
 * @param add_tags If true, reads and attaches any tags found in the file.
 * @return A new `Mesh2D` object loaded from the file.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> read(
    const std::string& filename,
    bool check_vtxs_unique = true,
    bool add_tags = true);

/**
 * @brief Creates a simple rectangular mesh.
 * @param corner_a The coordinates of one corner of the rectangle.
 * @param corner_b The coordinates of the opposite corner of the rectangle.
 * @param n_divisions The number of cell divisions along the x and y axes.
 * @param tria_elements If true, divides each rectangular cell into two
 * triangles.
 * @return A new `Mesh2D` object representing the rectangle.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements = false);

/**
 * @brief Creates a rectangular mesh and directly annotates it as periodic.
 * @details This is the periodic counterpart of `rectangle`. It generates the
 * same Cartesian mesh, adds periodic metadata and vertex `Index` tags, and
 * returns it with periodic topology already closed.
 *
 * Added metadata keys:
 * - `XPeriod`, `YPeriod`
 * - `NumVertices`, `NumCells`, `NumEdges`
 * - `NumPeriodicGhosts`
 * - `MeshPeriodicTopologyClosed` (set to 1 in the returned mesh)
 *
 * @param corner_a The coordinates of one corner of the rectangle.
 * @param corner_b The coordinates of the opposite corner of the rectangle.
 * @param n_divisions The number of cell divisions along the x and y axes.
 * @param tria_elements If true, divides each rectangular cell into two
 * triangles.
 * @return A periodic-ready rectangular `Mesh2D` with closed topology.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle_periodic(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements = false);

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle_periodicV2(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements = false,
    bool x_periodic = true,   // Periodicity on x
    bool y_periodic = true);  // Periodicity on y

/**
 * @brief Remove edges smaller than a given tolerance.
 * @param mesh The mesh.
 * @param edge_collapse_tol Minimal edge length to preserve.
 * @return A new `Mesh2D` without the small edges.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> collapseEdges(
    const Mesh2D<FloatType, IndexType>& mesh, FloatType edge_collapse_tol);

///////////////////////////////////////////////////////////////////////////////

extern template Mesh2D<double, int32_t> intersectCartesianGrid<double, int32_t>(
    const Mesh2D<double, int32_t>&,
    const std::array<std::vector<double>, 2>&,
    double);

extern template Mesh2D<double, int32_t> mergeMeshes<double, int32_t>(
    const Mesh2D<double, int32_t>&,
    const Mesh2D<double, int32_t>&,
    double,
    double);

extern template Mesh2D<double, int32_t> collapseEdges(
    const Mesh2D<double, int32_t>&, double);

extern template Mesh2D<double, int32_t> read<double, int32_t>(
    const std::string&, bool, bool);
extern template Mesh2D<double, uint32_t> read<double, uint32_t>(
    const std::string&, bool, bool);
extern template Mesh2D<double, int64_t> read<double, int64_t>(
    const std::string&, bool, bool);
extern template Mesh2D<double, uint64_t> read<double, uint64_t>(
    const std::string&, bool, bool);

extern template Mesh2D<double, int32_t> rectangle<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool);
extern template Mesh2D<double, uint32_t> rectangle<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool);
extern template Mesh2D<double, int64_t> rectangle<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool);
extern template Mesh2D<double, uint64_t> rectangle<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool);

extern template Mesh2D<double, int32_t> rectangle_periodic<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool);
extern template Mesh2D<double, uint32_t> rectangle_periodic<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool);
extern template Mesh2D<double, int64_t> rectangle_periodic<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool);
extern template Mesh2D<double, uint64_t> rectangle_periodic<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool);

extern template Mesh2D<double, int32_t> rectangle_periodicV2<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool,
    bool,
    bool);
extern template Mesh2D<double, uint32_t> rectangle_periodicV2<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool,
    bool,
    bool);
extern template Mesh2D<double, int64_t> rectangle_periodicV2<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool,
    bool,
    bool);
extern template Mesh2D<double, uint64_t> rectangle_periodicV2<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool,
    bool,
    bool);

// Bi-Periodic Grid Utilities
// ----------
/**
 * Check if the mesh is periodic in X and Y directions and print the result.
 */
template <typename FloatType, typename IndexType>
bool isPeriodic(const Mesh2D<FloatType, IndexType>& mesh);

extern template bool isPeriodic<double, int32_t>(
    const Mesh2D<double, int32_t>&);

/**
 * Remove ghost points and close the periodic topology of the mesh.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> closePeriodicTopology(
    const Mesh2D<FloatType, IndexType>& mesh);

extern template Mesh2D<double, int32_t> closePeriodicTopology<double, int32_t>(
    const Mesh2D<double, int32_t>&);

/**
 * Reopen periodic topology by restoring ghost vertices and original
 * compressed connectivity from mesh tags/metadata produced by
 * closePeriodicTopology.
 */
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> openPeriodicTopology(
    const Mesh2D<FloatType, IndexType>& mesh);

extern template Mesh2D<double, int32_t> openPeriodicTopology<double, int32_t>(
    const Mesh2D<double, int32_t>&);

// Get vertices for a cell, including ghost vertices if the mesh is periodic.
// Handles both periodic meshes with ghost metadata and standard meshes.
template <typename FloatType, typename IndexType>
std::vector<Point<FloatType, 2>> getCellVertexesPeriodic(
    const Mesh2D<FloatType, IndexType>& mesh, IndexType cell_id);

extern template std::vector<Point<double, 2>>
getCellVertexesPeriodic<double, int32_t>(
    const Mesh2D<double, int32_t>&, int32_t);

}  // namespace mesh2d

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_2D_HPP_
