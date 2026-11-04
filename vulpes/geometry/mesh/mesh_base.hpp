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
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_GEOMETRY_MESH_MESH_BASE_HPP_
#define VULPES_GEOMETRY_MESH_MESH_BASE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <boost/unordered/unordered_flat_set.hpp>

#include <vtkAbstractArray.h>
#include <vtkAppendFilter.h>
#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkFieldData.h>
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
#include "vulpes/geometry/traits.hpp"
#include "vulpes/utils/macros.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/serialize.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

namespace internal {

/**
 * @brief Re-types a CRS map to use a different integral type for indices and
 * values.
 *
 * This function converts a `CrsMap` from a source integral type `Src` to a
 * destination integral type `Dst`. If `Dst` and `Src` are the same, the input
 * map is returned unchanged. Otherwise, it constructs a new `CrsMap` by
 * performing an element-wise cast on both the data and index arrays.
 *
 * @tparam Dst The destination integral type for the new map's indices and
 * values.
 * @tparam Src The source integral type for the input map's indices and values.
 * @param map  The input `CrsMap` with data and indices of type `Src`.
 * @return The original `map` if `Dst` is the same as `Src`, otherwise a new
 * `CrsMap<Dst, Dst>` with casted elements.
 *
 * @warning This operation may result in narrowing if values or indices in the
 * source map do not fit within the range of the `Dst` type.
 * @note Complexity is Linear in the number of elements: $O(|map.data()| +
 * |map.indices()|)$.
 */
template <typename Dst, typename Src>
inline constexpr auto cast(const datastructure::CrsMap<Src, Src>& map) {
  if constexpr (std::is_same_v<Dst, Src>) {
    return map;
  } else {
    using Vec = std::vector<Dst>;
    return datastructure::CrsMap<Dst, Dst>(
        Vec{map.data().begin(), map.data().end()},
        Vec{map.indices().begin(), map.indices().end()});
  }
}

/**
 * @brief Checks for and warns about empty classes in a label vector.
 *
 * This function inspects a vector of labels and determines the number of
 * classes as `max(labels) + 1`. It then checks if every class ID in the range
 * `[0, max(labels)]` is present at least once. A warning message is printed to
 * `std::cerr` for each class that has no members.
 *
 * @tparam VecType A random-access container type that supports `size()` and
 * `operator[]`, such as `std::vector`.
 * @param labels   A container of partition labels. Values are expected to be
 * non-negative.
 *
 * @note complexity $O(N + M)$, where $N$ is the number of labels and $M$ is the
 * maximum label value.
 * @note This function has no side effects other than potentially printing
 * diagnostic messages to standard error.
 */
template <typename VecType>
void checkEmptySets(const VecType& labels) {
  std::vector<bool> class_found;
  for (size_t i = 0; i < labels.size(); i++) {
    if (class_found.size() <= labels[i]) {
      class_found.resize(labels[i] + 1, false);
    }
    class_found[labels[i]] = true;
  }
  for (size_t i = 0; i < class_found.size(); i++) {
    if (!class_found[i]) {
      std::cerr << "WARNING: The class " << i << " of " << class_found.size()
                << " is empty!" << std::endl;
    }
  }
}

/**
 * @brief Extracts the dual subgraph corresponding to a subset of vertices.
 *
 * Given a dual graph for an entire mesh and a list of vertex indices, this
 * function constructs and returns the induced subgraph containing only the
 * specified vertices and the edges between them. The vertices in the resulting
 * subgraph are re-indexed to form a contiguous range `[0, N-1]`, where `N` is
 * the number of vertices in the subset.
 *
 * @tparam index_t The integral type used for graph indices.
 * @param dual_map The dual graph of the entire mesh, represented as a `CrsMap`.
 * @param subset_idxs A vector of vertex indices defining the subgraph to
 * extract.
 * @return A new `CrsMap` representing the extracted subgraph.
 */
template <typename index_t>
datastructure::CrsMap<index_t, index_t> buildSubDual(
    const datastructure::CrsMap<index_t, index_t>& dual_map,
    const std::vector<index_t>& subset_idxs) {
  using IndMap = datastructure::CrsMap<index_t, index_t>;
  using IndVec = std::vector<index_t>;

  // sort subset_idxs
  IndVec tmp;
  const IndVec* subset_idxs_sorted = &subset_idxs;
  if (!std::is_sorted(subset_idxs.begin(), subset_idxs.end())) {
    tmp = subset_idxs;
    std::sort(tmp.begin(), tmp.end());
    subset_idxs_sorted = &tmp;
  }

  // compute the old to new cell id map
  index_t n_nodes = dual_map.size();
  IndVec old_to_new(n_nodes, -1);
  const index_t n_subset_idxs = subset_idxs.size();
  for (index_t new_id = 0; new_id < n_subset_idxs; ++new_id) {
    old_to_new[(*subset_idxs_sorted)[new_id]] = new_id;
  }

  // extract the dual map of the subset directly in compressed form!
  IndMap sub_dual_map;
  sub_dual_map.data().resize(0);
  sub_dual_map.indices().resize(0);
  sub_dual_map.indices().push_back(0);
  for (index_t ncid = 0; ncid < n_subset_idxs; ++ncid) {
    const auto ocid = (*subset_idxs_sorted)[ncid];
    for (const auto neigh_ocid : dual_map[ocid]) {
      const auto it = std::lower_bound(
          (*subset_idxs_sorted).begin(), (*subset_idxs_sorted).end(),
          neigh_ocid);
      if (it != (*subset_idxs_sorted).end() && (*it) == neigh_ocid) {
        sub_dual_map.data().push_back(old_to_new[neigh_ocid]);
      }
    }
    sub_dual_map.indices().push_back(sub_dual_map.data().size());
  }
  return sub_dual_map;
};

/**
 * @brief Compresses labels to a contiguous range `[0, N-1]`.
 *
 * This function modifies a vector of labels in-place, remapping them so that
 * the set of unique labels becomes a dense range `[0, N-1]`, where `N` is the
 * total number of unique labels originally present. The relative ordering of
 * labels is preserved.
 *
 * For example, an input of `{3, 0, 3, 5, 0}` would be modified to `{1, 0, 1, 2,
 * 0}`, and the function would return `3`.
 *
 * @tparam index_t The integral type of the labels.
 * @param[in,out] labels The vector of labels to be modified.
 * @return The number of unique labels, `N`.
 */
template <typename index_t>
index_t removeEmptySets(std::vector<index_t>& labels) {
  constexpr auto npos = static_cast<index_t>(-1);
  if (labels.empty()) {
    return 0;
  }
  // NOTE: we need much less memory than labels.size()
  // we assume that few labels are missing
  const index_t max_label_id = *std::max_element(labels.begin(), labels.end());
  std::vector<index_t> old_to_new(max_label_id + 1, npos);
  index_t new_id = 0;
  for (std::size_t i = 0; i < labels.size(); i++) {
    if (old_to_new[labels[i]] == npos) {
      old_to_new[labels[i]] = new_id++;
    }
    labels[i] = old_to_new[labels[i]];
  }
  return new_id;
}

/**
 * @brief Imports scalar numeric VTK arrays into an integer mesh-tag table.
 *
 * Mesh tags currently store one integer per entity. Numeric arrays with more
 * than one component are therefore skipped, while scalar floating-point arrays
 * are converted with an explicit warning. Nonnumeric arrays are rejected.
 *
 * @tparam IndexType The integer type used to store mesh tags.
 * @param field_data VTK point or cell data containing the arrays to import.
 * @param association Human-readable array association used in diagnostics.
 * @param tags Destination mesh-tag table.
 */
template <typename IndexType>
void importVtkMeshTags(
    vtkFieldData* field_data,
    std::string_view association,
    std::unordered_map<std::string, std::vector<IndexType>>& tags) {
  const vtkIdType n_arrays = field_data->GetNumberOfArrays();
  for (vtkIdType i = 0; i < n_arrays; ++i) {
    vtkAbstractArray* abstract_array = field_data->GetAbstractArray(i);
    const char* raw_name =
        abstract_array == nullptr ? nullptr : abstract_array->GetName();
    const std::string array_name =
        raw_name != nullptr && *raw_name != '\0'
            ? raw_name
            : "<unnamed array at index " + std::to_string(i) + ">";

    vtkDataArray* data_array = vtkDataArray::SafeDownCast(abstract_array);
    if (data_array == nullptr) {
      throw std::runtime_error(
          "Cannot import " + std::string(association) + " mesh-tag array \"" +
          array_name + "\": the array is nonnumeric");
    }

    const int n_components = data_array->GetNumberOfComponents();
    if (n_components != 1) {
      // TODO: Support multicomponent mesh tags once the mesh-tag
      // representation can retain all components.
      std::cerr << "WARNING: Skipping " << association << " mesh-tag array \""
                << array_name << "\" because it has " << n_components
                << " components; only scalar arrays are supported.\n";
      continue;
    }

    const int data_type = data_array->GetDataType();
    if (data_type == VTK_FLOAT || data_type == VTK_DOUBLE) {
      std::cerr << "WARNING: Converting floating-point " << association
                << " mesh-tag array \"" << array_name
                << "\" to an integer type; fractional values may be "
                   "truncated.\n";
    }

    auto& tag = tags[array_name];
    const vtkIdType n_tuples = data_array->GetNumberOfTuples();
    tag.reserve(static_cast<std::size_t>(n_tuples));
    for (vtkIdType j = 0; j < n_tuples; ++j) {
      tag.push_back(static_cast<IndexType>(data_array->GetComponent(j, 0)));
    }
  }
}
}  // namespace internal

/**
 * @brief A structure to store global metadata.
 * @details Metadata represents global mesh properties that are not tied to
 * specific mesh entities. For example: mesh dimensions, physical parameters,
 * periodicity information, etc.
 *
 * @tparam FloatType The type used for floating-point metadata values.
 * @tparam IndexType The type used for integer metadata values.
 */
template <typename FloatType, typename IndexType>
struct Metadata {
  //!< The name of the metadata field (e.g., "XPeriod", "NumCells").
  using MetadataLabel = std::string;
  //!< Maps metadata name to vector of floating-point values.
  std::unordered_map<MetadataLabel, std::vector<FloatType>> doubles;
  //!< Maps metadata name to vector of integer values.
  std::unordered_map<MetadataLabel, std::vector<IndexType>> ints;
};

/**
 * @brief A structure to store tags for different parts of a mesh.
 * @details Tags are like labels that you can attach to mesh entities (like
 * vertices, facets, or cells). This is useful for identifying specific regions,
 * like boundaries or different materials.
 *
 * @tparam Dim The dimension of the mesh entities being tagged.
 * @tparam IndexType The type used for tagging.
 */
template <std::size_t Dim, typename IndexType>
struct MeshTag {
  //!< The name of the tag (e.g., "inlet_boundary").
  using TagLabel = std::string;
  //!< The value of the tag (e.g., an integer ID).
  using TagType = IndexType;
  //!< A table to store, for each tag name, a list of tag values.
  using TagTable = std::unordered_map<TagLabel, std::vector<TagType>>;
  //!< An array of tag tables, one for each dimension from 0 (vertices) to Dim
  //!< (cells).
  std::array<TagTable, Dim + 1> tags;
};

/**
 * @brief A base class for creating and managing mesh data structures.
 * @details This class provides the fundamental storage and connectivity
 * information for a mesh, such as vertices, cells, and faces. It uses a common
 * programming pattern called CRTP (Curiously Recurring Template Pattern), which
 * allows it to be extended by a `Derived` class with more specific features.
 *
 * It defines the relationships between different mesh parts (e.g., which
 * vertices form a cell, which cells are neighbors).
 *
 * @tparam FloatType The data type for floating-point numbers (e.g., `float` or
 * `double`).
 * @tparam IndexType The data type for indices (e.g., `int` or `std::size_t`).
 * @tparam OuterDim The dimension of the space the mesh lives in (e.g., 3 for a
 * surface in 3D space).
 * @tparam SelfDim The dimension of the mesh itself (e.g., 2 for a 2D mesh, 3
 * for a 3D mesh).
 * @tparam Derived The actual mesh class that inherits from this base (CRTP).
 */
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
  /// The dimension of the embedding space.
  static constexpr IndexType outer_dim = OuterDim;
  /// The dimension of the mesh itself.
  static constexpr IndexType self_dim = SelfDim;
  //!< The number of vertices per face. Set to -1 for 3D meshes where faces can
  //!< have variable vertices.
  static constexpr IndexType vtx_per_face = self_dim <= 2 ? self_dim : -1;
  //!< True if the mesh is a surface in a higher-dimensional space (e.g., a 2D
  //!< surface in 3D space).
  static constexpr bool is_manifold = !(outer_dim == self_dim);
  //!< A special value used to represent an undefined or invalid index.
  static inline constexpr IndexType UNDEF = static_cast<IndexType>(-1);

  //
  // Type Aliases for clarity
  //
  using index_t = IndexType;
  using float_t = FloatType;
  using SelfPoint = Point<FloatType, SelfDim>;
  //!< Map for cell-to-cell connectivity (the dual graph).
  using DualMap = datastructure::CrsMap<IndexType, IndexType>;
  //!< Map from cells to the facets that form their boundary.
  using CellToFacetMap = datastructure::CrsMap<IndexType, IndexType>;
  //!< Map from cells to the vertices that define them.
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  //!< An uncompressed (temporary) version of the CellToVtxMap.
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;
  //!< Map from facets to the cells they separate. If this is not a manyfold a
  //!< facet separates exactly two cells (unless on the boundary of the mesh).
  //!< If it is a manifold there is no limit (e.g. a graph junction of many
  //!< edges)
  using FacetToCellMap = std::conditional_t<
      is_manifold,
      datastructure::CrsMap<IndexType, IndexType>,
      std::vector<std::array<IndexType, 2>>>;
  //!< Map from facets to the vertices that define them.
  using FacetToVtxMap =
      datastructure::CrsMap<IndexType, IndexType, vtx_per_face>;
  //!< Map from vertices to the cells they belong to.
  using VtxToCellMap = datastructure::CrsMap<IndexType, IndexType>;
  //!< Represents an edge as a pair of vertex indices.
  using EdgeVtxs = std::array<IndexType, 2>;
  //!< Map from an edge to its two vertices.
  using EdgeToVtxMap = std::vector<EdgeVtxs>;
  //!< Map from cells to their edges.
  using CellToEdgeMap = datastructure::CrsMap<IndexType, IndexType>;
  //!< Map from edges to adjacent cells.
  using EdgeToCellMap = datastructure::CrsMap<IndexType, IndexType>;

  /**
   * @brief Enumerates the different types of mesh entities based on their
   * dimension.
   */
  enum Entity {
    //!< A vertex (dimension 0).
    VtxEnty = 0,
    //!< A facet (e.g., an edge in 2D, a face in 3D).
    FacetEnty = SelfDim - 1,
    //!< A cell (e.g., a triangle/quad in 2D, a tet/hex in 3D).
    CellEnty = SelfDim,
  };

  //
  // Getters for accessing mesh data
  //

  /** @brief Gets a modifiable reference to the vector of vertices. */
  std::vector<SelfPoint>& getVertexes() { return m_vertexes; }
  /** @brief Gets a constant reference to the vector of vertices. */
  const std::vector<SelfPoint>& getVertexes() const { return m_vertexes; }

  /** @brief Gets a modifiable reference to the dual graph (cell-to-cell
   * connections). */
  DualMap& getDualMap() { return m_dual_graph; }
  /** @brief Gets a constant reference to the dual graph (cell-to-cell
   * connections). */
  const DualMap& getDualMap() const { return m_dual_graph; }

  /** @brief Gets a modifiable reference to the cell-to-facet map. */
  CellToFacetMap& getCellToFacetMap() { return m_cell_to_facet; }
  /** @brief Gets a constant reference to the cell-to-facet map. */
  const CellToFacetMap& getCellToFacetMap() const { return m_cell_to_facet; }

  /** @brief Gets a modifiable reference to the cell-to-vertex map. */
  CellToVtxMap& getCellToVtxMap() { return m_cell_to_vtx; }
  /** @brief Gets a constant reference to the cell-to-vertex map. */
  const CellToVtxMap& getCellToVtxMap() const { return m_cell_to_vtx; }

  /** @brief Gets a modifiable reference to the facet-to-cell map. */
  FacetToCellMap& getFacetToCellMap() { return m_facet_to_cell; }
  /** @brief Gets a constant reference to the facet-to-cell map. */
  const FacetToCellMap& getFacetToCellMap() const { return m_facet_to_cell; }

  /** @brief Gets a modifiable reference to the facet-to-vertex map. */
  FacetToVtxMap& getFacetToVtxMap() { return m_facet_to_vtx; }
  /** @brief Gets a constant reference to the facet-to-vertex map. */
  const FacetToVtxMap& getFacetToVtxMap() const { return m_facet_to_vtx; }

  /** @brief Gets a modifiable reference to the vertex-to-cell map. */
  VtxToCellMap& getVtxToCellMap() { return m_vtx_to_cell; }
  /** @brief Gets a constant reference to the vertex-to-cell map. */
  const VtxToCellMap& getVtxToCellMap() const { return m_vtx_to_cell; }

  // These are aliases for the regular getters, used in parallel (distributed
  // memory) context
  const auto& getDualGlobalMap() const { return m_dual_graph; }
  const auto& getCellToFacetGlobalMap() const { return m_cell_to_facet; }
  const auto& getCellToVtxGlobalMap() const { return m_cell_to_vtx; }
  const auto& getFacetToCellGlobalMap() const { return m_facet_to_cell; }
  const auto& getFacetToVtxGlobalMap() const { return m_facet_to_vtx; }
  const auto& getVtxToCellGlobalMap() const { return m_vtx_to_cell; }

  /** @brief Gets a modifiable reference to the mesh tags. */
  auto& getMeshTags() { return m_mesh_tags; }
  /** @brief Gets a constant reference to the mesh tags. */
  const auto& getMeshTags() const { return m_mesh_tags; }

  /** @brief Gets a modifiable reference to the mesh metadata. */
  auto& getMetadata() { return m_metadata; }
  /** @brief Gets a constant reference to the mesh metadata. */
  const auto& getMetadata() const { return m_metadata; }

  /**
   * @brief Returns the total number of cells in the mesh.
   * @details It also includes assertions to ensure the mesh data is consistent.
   * @return The number of cells.
   */
  IndexType numCells() const {
    assert(m_cell_to_facet.size() == m_dual_graph.size());
    assert(m_cell_to_facet.size() == m_cell_to_vtx.size());
    return m_cell_to_facet.size();
  }

  /**
   * @brief Builds all the secondary connectivity maps from the primary ones.
   * @details This is a convenience function that calls the individual `build`
   * methods for creating maps like `VtxToCell`, `CellToFacet`, and the
   * `DualGraph`.
   */
  void buildInternalMaps() {
    buildVtxToCell();
    buildCellToFacet();
    buildDualGraph();
  }

  /**
   * @brief Returns the total number of entities of a given dimension.
   * @details This call is forwarded to the `Derived` class.
   * @param dim The dimension of the entity (e.g., 0 for vertices, `self_dim`
   * for cells).
   * @return The number of entities.
   */
  constexpr IndexType nEntity(std::size_t dim) const {
    return self().nEntity(dim);
  }

  /**
   * @brief Returns the number of locally owned entities of a given dimension.
   * @details This is mainly for parallel computing. This call is forwarded to
   * the `Derived` class.
   * @param dim The dimension of the entity.
   * @return The number of local entities.
   */
  constexpr IndexType nLocEntity(std::size_t dim) const {
    return self().nEntity(dim);
  }

  /**
   * @brief Gets the map from a given entity dimension to cells.
   * @details For example, `getEntityToCellMap<0>()` would return the
   * vertex-to-cell map. This call is forwarded to the `Derived` class.
   * @tparam dim The dimension of the entity.
   * @return A reference to the corresponding map.
   */
  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    return self().template getEntityToCellMap<dim>();
  }

  /**
   * @brief Gets the global map from a given entity dimension to cells.
   * @details Similar to `getEntityToCellMap`, but for the entire (global) mesh.
   * This call is forwarded to the `Derived` class.
   * @tparam dim The dimension of the entity.
   * @return A reference to the corresponding map.
   */
  template <std::size_t dim>
  constexpr auto& getEntityToCellGlobalMap() const {
    return self().template getEntityToCellMap<dim>();
  }

  /**
   * @brief Returns the number of locally owned cells.
   * @return The number of cells owned by the current process.
   */
  constexpr IndexType nOwnedCells() const {
    return self().nLocEntity(self_dim);
  }

  /**
   * @brief Indicates if the mesh is configured for parallel computation.
   * @return Always returns `false` in this base implementation.
   */
  constexpr static inline bool parallel() { return false; }

  /**
   * @brief Serializes the mesh data.
   * @details This function is used to save or send the mesh's state. It's
   * designed to work with a serialization library like Boost.Serialization.
   * @param ar The archive object to write to or read from.
   */
  template <class Archive>
  void serialize(Archive& ar, const unsigned int /*version*/) {
    ar & m_vertexes;
    ar & m_dual_graph;
    ar & m_cell_to_facet;
    ar & m_cell_to_vtx;
    ar & m_facet_to_cell;
    ar & m_facet_to_vtx;
    ar & m_vtx_to_cell;
    // TODO serialize tags and metadata
    // ar & m_mesh_tags;
    // ar & m_metadata;
  }

  /**
   * @brief Checks if two meshes are identical.
   * @param lhs The left-hand side mesh.
   * @param rhs The right-hand side mesh.
   * @return `true` if all data members of the two meshes are equal, `false`
   * otherwise.
   */
  friend bool operator==(const MeshBase& lhs, const MeshBase& rhs) {
    return (lhs.m_vertexes == rhs.m_vertexes) &&
           (lhs.m_dual_graph == rhs.m_dual_graph) &&
           (lhs.m_cell_to_facet == rhs.m_cell_to_facet) &&
           (lhs.m_cell_to_vtx == rhs.m_cell_to_vtx) &&
           (lhs.m_facet_to_cell == rhs.m_facet_to_cell) &&
           (lhs.m_facet_to_vtx == rhs.m_facet_to_vtx) &&
           (lhs.m_vtx_to_cell == rhs.m_vtx_to_cell);
    // TODO: add comparison with respect to tags and metadata
    // (lhs.m_mesh_tags == rhs.m_mesh_tags) &&
    // (lhs.m_metadata.doubles == rhs.m_metadata.doubles) &&
    // (lhs.m_metadata.ints == rhs.m_metadata.ints);
  }

 protected:
  /** @brief Helper to get a constant reference to the `Derived` class instance.
   */
  const auto& self() const { return static_cast<const Derived&>(*this); }
  /** @brief Helper to get a reference to the `Derived` class instance.
   */
  auto& self() { return static_cast<Derived&>(*this); }

  /**
   * @brief Creates a map from new (agglomerated) cell IDs to old (fine) cell
   * IDs.
   * @param old_to_new_cell A vector where the index is the old cell ID and the
   * value is the new cell ID.
   * @return A compressed map (`CrsMap`) from new cell IDs to a list of the old
   * cell IDs they contain.
   */
  datastructure::CrsMap<index_t, index_t> invertCellAgglomeration(
      const std::vector<index_t>& old_to_new_cell) const;

  /**
   * @brief Builds the facet mapping and cell-to-facet map for an agglomerated
   * mesh.
   * @details This function identifies the boundary facets of the new, larger
   * cells.
   * @param new_to_old_cell A map from new cell IDs to the old cell IDs they
   * contain.
   * @param[in,out] agg_mesh The new, agglomerated mesh being built.
   * @return A vector mapping new facet IDs to their original old facet IDs.
   */
  std::vector<index_t> buildNewToOldFacetAgglomerationAndCellToFacet(
      const auto& new_to_old_cell, Derived& agg_mesh) const;

  /**
   * @brief Builds the facet-to-cell and facet-to-vertex maps for an
   * agglomerated mesh.
   * @param new_to_old_facet A map from new facet IDs to old facet IDs.
   * @param old_to_new_cell A map from old cell IDs to new cell IDs.
   * @param[in,out] agg_mesh The new, agglomerated mesh being built.
   * @return A map from old vertex IDs to new vertex IDs.
   */
  auto buildFacetToCellAndFacetToVtxAgglomeration(
      const std::vector<index_t>& new_to_old_facet,
      const std::vector<index_t>& old_to_new_cell,
      Derived& agg_mesh) const;

  /**
   * @brief Builds the cell-to-vertex map for an agglomerated mesh.
   * @param new_to_old_cell A map from new cell IDs to the old cell IDs they
   * contain.
   * @param old_to_new_vtx A map from old vertex IDs to new vertex IDs.
   * @param[in,out] agg_mesh The new, agglomerated mesh being built.
   */
  void buildCellToVtxAgglomeration(
      const auto& new_to_old_cell,
      const auto& old_to_new_vtx,
      Derived& agg_mesh) const;

  /**
   * @brief Creates a new, coarser mesh by grouping cells together.
   * @details This process, called agglomeration, is used to create a simplified
   * version of the mesh, for example in multigrid solvers.
   * @param old_to_new_cell A vector mapping each old cell to a new, larger cell
   * ID.
   * @param check_connected If `true`, verifies that each new cell is formed by
   * a connected group of old cells.
   * @return A new `Derived` mesh object representing the agglomerated mesh.
   */
  Derived agglomerateBase(
      const std::vector<index_t>& old_to_new_cell,
      bool check_connected = true) const;

  /**
   * @brief Checks if each new agglomerated cell consists of connected old
   * cells.
   * @details It performs a search (DFS) within each group of old cells to
   * ensure they form a single, contiguous block. It will exit with an error if
   * a disconnected group is found.
   * @param new_to_old_cell A map from new cell IDs to the old cell IDs they
   * contain.
   */
  void agglomerateCheckConnected(
      const datastructure::CrsMap<IndexType, IndexType>& new_to_old_cell) const;

  /**
   * @brief Builds the vertex-to-cell connectivity map.
   * @note Requires the `m_cell_to_vtx` map to be already built.
   */
  void buildVtxToCell();

  /**
   * @brief Builds the cell-to-facet connectivity map.
   * @note Requires the `m_facet_to_cell` map to be already built.
   */
  void buildCellToFacet();

  /**
   * @brief Builds the dual graph (cell-to-cell adjacency).
   * @details Two cells are considered neighbors if they share a common facet.
   * @note Requires the `m_cell_to_facet` and `m_facet_to_cell` maps to be
   * already built.
   */
  void buildDualGraph();

  //
  // Core Data Members
  //
  //!< A list of all vertex coordinates.
  std::vector<SelfPoint> m_vertexes;
  //!< The dual graph, storing neighbors for each cell. Two cells are neighbors
  //!< if they share a facet.
  DualMap m_dual_graph;
  //!< Maps each cell to the list of its boundary facets.
  CellToFacetMap m_cell_to_facet;
  //!< Maps each cell to the list of its vertices.
  CellToVtxMap m_cell_to_vtx;
  //!< Maps each facet to its borders.
  //!< If this is not a manifold the cells are always two if the facet is
  //!< internal and one if on the boundary, in this case one of the two entries
  //!< is UNDEF. The cell in the first position in the one where the vertices of
  //!< the facet in m_facet_to_vtx follow the "correct" orientation (CCW in
  //!< 2D/outer pointing following the right-hand rule in 3D), the second one
  //!< instead must be the contrary.
  FacetToCellMap m_facet_to_cell;
  //!< Maps each facet to its vertices. In 1D, facets are the same as vertices.
  FacetToVtxMap m_facet_to_vtx;
  //!< Maps each vertex to the list of cells it belongs to.
  VtxToCellMap m_vtx_to_cell;
  //!< Stores all tags associated with the mesh.
  MeshTag<SelfDim, IndexType> m_mesh_tags;
  //!< Stores global metadata for the mesh.
  Metadata<FloatType, IndexType> m_metadata;
};

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
datastructure::CrsMap<IndexType, IndexType>
MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    invertCellAgglomeration(
        const std::vector<IndexType>& old_to_new_cell) const {
  datastructure::CrsMapUncompressed<IndexType, 64> new_to_old_cell_uncompr;
  for (std::size_t cell_id = 0; cell_id < old_to_new_cell.size(); ++cell_id) {
    const auto cell_id_new = old_to_new_cell[cell_id];
    if (cell_id_new == UNDEF) {
      continue;
    }
    new_to_old_cell_uncompr.getRow(cell_id_new).push_back(cell_id);
  }
  return new_to_old_cell_uncompr.template compress<IndexType>();
}

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
std::vector<IndexType>
MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    buildNewToOldFacetAgglomerationAndCellToFacet(
        const auto& new_to_old_cell, Derived& agg_mesh) const {
  std::vector<IndexType> new_to_old_facet;
  std::vector<IndexType> old_to_new_facet(m_facet_to_cell.size(), -1);
  datastructure::CrsMapUncompressed<IndexType, 64> new_cell_to_facets_uncpr;
  new_cell_to_facets_uncpr.resize(new_to_old_cell.size());
  // NOTE: a flat vector of booleans here performed much worse when tested
  boost::unordered_flat_map<IndexType, IndexType> facet_table;
  for (IndexType new_cid = 0; new_cid < new_to_old_cell.size(); ++new_cid) {
    for (const auto old_cid : new_to_old_cell[new_cid]) {
      for (const auto old_fid : m_cell_to_facet[old_cid]) {
        // we only care if the count is only exactly 1
        // it can be only 0 [face does not belong to cell]
        //                1 [face is on boundary]
        //                2 [face is internal] -> not(not(0)) == 0
        facet_table[old_fid] = !facet_table[old_fid];
      }
    }
    for (auto it = facet_table.begin(); it != facet_table.end(); ++it) {
      const auto count = it->second;
      const auto old_fid = it->first;
      if (count) {
        IndexType new_fid = old_to_new_facet[old_fid];
        if (new_fid == UNDEF) {
          new_fid = new_to_old_facet.size();
          old_to_new_facet[old_fid] = new_fid;
          new_to_old_facet.push_back(old_fid);
        }
        new_cell_to_facets_uncpr[new_cid].push_back(new_fid);
      }
    }
    facet_table.clear();
  }
  agg_mesh.m_cell_to_facet =
      new_cell_to_facets_uncpr.template compress<IndexType>();
  return new_to_old_facet;
}

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
auto MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    buildFacetToCellAndFacetToVtxAgglomeration(
        const std::vector<IndexType>& new_to_old_facet,
        const std::vector<IndexType>& old_to_new_cell,
        Derived& agg_mesh) const {
  std::vector<IndexType> new_to_old_vtx;
  std::vector<IndexType> old_to_new_vtx(m_vertexes.size(), UNDEF);

  agg_mesh.m_facet_to_cell.resize(new_to_old_facet.size(), {UNDEF, UNDEF});
  agg_mesh.m_facet_to_vtx.indices().push_back(0);

  for (std::size_t new_fid = 0; new_fid < new_to_old_facet.size(); ++new_fid) {
    const auto old_fid = new_to_old_facet[new_fid];
    // face to cell
    for (std::size_t d = 0; d < 2; ++d) {
      const auto old_cid = m_facet_to_cell[old_fid][d];
      if (old_cid != UNDEF) {
        const auto new_cid = old_to_new_cell[old_cid];
        assert(new_cid != UNDEF);
        agg_mesh.m_facet_to_cell[new_fid][d] = new_cid;
      }
    }

    // facet to vertex and vertex to vertex (old/new)
    for (const auto old_vid : m_facet_to_vtx[old_fid]) {
      IndexType new_vid = old_to_new_vtx[old_vid];
      if (new_vid == UNDEF) {
        new_vid = new_to_old_vtx.size();
        new_to_old_vtx.push_back(old_vid);
        old_to_new_vtx[old_vid] = new_vid;
      }
      agg_mesh.m_facet_to_vtx.data().push_back(new_vid);
    }
    if constexpr (vtx_per_face == IndexType(-1)) {
      agg_mesh.m_facet_to_vtx.indices().push_back(
          agg_mesh.m_facet_to_vtx.data().size());
    }
  }

  // add vtxs
  for (std::size_t ovid = 0; ovid < old_to_new_vtx.size(); ++ovid) {
    const auto nvid = old_to_new_vtx[ovid];
    if (nvid != UNDEF) {
      if (agg_mesh.m_vertexes.size() < static_cast<std::size_t>(nvid + 1)) {
        agg_mesh.m_vertexes.resize(nvid + 1);
      }
      agg_mesh.m_vertexes[nvid] = m_vertexes[ovid];
    }
  }

  return old_to_new_vtx;
}

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
void MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    buildCellToVtxAgglomeration(
        const auto& new_to_old_cell,
        const auto& old_to_new_vtx,
        Derived& agg_mesh) const {
  agg_mesh.m_cell_to_vtx.indices().push_back(0);
  std::vector<bool> is_vtx_present(old_to_new_vtx.size(), false);

  for (IndexType new_cid = 0; new_cid < new_to_old_cell.size(); ++new_cid) {
    for (const auto old_cid : new_to_old_cell[new_cid]) {
      for (const auto old_vid : m_cell_to_vtx[old_cid]) {
        const auto new_vid = old_to_new_vtx[old_vid];
        if (new_vid != UNDEF && (!is_vtx_present[old_vid])) {
          agg_mesh.m_cell_to_vtx.data().push_back(new_vid);
          is_vtx_present[old_vid] = true;
        }
      }
    }
    std::fill(is_vtx_present.begin(), is_vtx_present.end(), false);
    agg_mesh.m_cell_to_vtx.indices().push_back(
        agg_mesh.m_cell_to_vtx.data().size());
  }
}

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
void MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    agglomerateCheckConnected(const datastructure::CrsMap<IndexType, IndexType>&
                                  new_to_old_cell) const {
  // safety check: check each new cell is made by connected components
  std::vector<IndexType> glob_to_loc(numCells(), UNDEF);
  IndexType prev_new_cid = UNDEF;
  for (IndexType new_cid = 0; new_cid < new_to_old_cell.size(); ++new_cid) {
    if (new_to_old_cell[new_cid].size() <= 1) {
      continue;
    }
    std::vector<IndexType> old_cids(
        new_to_old_cell[new_cid].begin(), new_to_old_cell[new_cid].end());
    // overwrite old map entries
    if (VULPES_UNLIKELY(prev_new_cid != UNDEF)) {
      for (auto id : new_to_old_cell[prev_new_cid]) {
        glob_to_loc[id] = UNDEF;
      }
    }
    prev_new_cid = new_cid;
    // update map
    for (std::size_t i = 0; i < old_cids.size(); ++i) {
      glob_to_loc[old_cids[i]] = i;
    }
    // dfs to check it's connected
    std::vector<bool> visited(old_cids.size(), false);
    std::vector<IndexType> to_visit = {old_cids[0]};
    while (!to_visit.empty()) {
      const auto curr = to_visit.back();
      visited[glob_to_loc[curr]] = true;
      to_visit.pop_back();
      for (const auto neigh : m_dual_graph[curr]) {
        if (glob_to_loc[neigh] == UNDEF) {
          continue;
        }
        if (!visited[glob_to_loc[neigh]]) {
          to_visit.push_back(neigh);
        }
      }
    }
    // check all are visited
    for (std::size_t i = 0; i < visited.size(); ++i) {
      if (!visited[i]) {
        std::cout << "ERROR: in new cell " + std::to_string(new_cid) +
                         ", starting from old cell " +
                         std::to_string(old_cids[0]) +
                         " is not possible to reach the old cell " +
                         std::to_string(old_cids[i])
                  << std::endl;

        for (auto cid : {old_cids[0], old_cids[i]}) {
          SelfPoint avg = SelfPoint::Zero();
          for (const auto id : m_cell_to_vtx[cid]) {
            avg += m_vertexes[id];
          }
          avg /= m_cell_to_vtx[cid].size();
          std::cout << "Old cell " << cid << " avg: " << avg.transpose()
                    << std::endl;
        }
        throw std::runtime_error("agglomerated cell is not connected");
      }
    }
  }
}

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
Derived
MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::agglomerateBase(
    const std::vector<IndexType>& old_to_new_cell_input,
    bool check_connected) const {
  auto old_to_new_cell = old_to_new_cell_input;
  internal::removeEmptySets(old_to_new_cell);
  assert(old_to_new_cell.size() == static_cast<std::size_t>(numCells()));
  Derived agg_mesh;

  // invert old to new cell
  Profiler::start("invertCellAgglomeration");
  const auto new_to_old_cell = invertCellAgglomeration(old_to_new_cell);
  Profiler::stop("invertCellAgglomeration");

  if (check_connected) {
    Profiler::start("agglomerateCheckConnected");
    agglomerateCheckConnected(new_to_old_cell);
    Profiler::stop("agglomerateCheckConnected");
  }
  // cell to faces and facet to facet (old/new)
  Profiler::start("buildNewToOldFacetAgglomerationAndCellToFacet");
  const auto new_to_old_facet =
      buildNewToOldFacetAgglomerationAndCellToFacet(new_to_old_cell, agg_mesh);
  Profiler::stop("buildNewToOldFacetAgglomerationAndCellToFacet");

  // face to cell && facet to vertex and vertex to vertex (old/new)
  Profiler::start("buildFacetToCellAndFacetToVtxAgglomeration");
  const auto old_to_new_vtx = buildFacetToCellAndFacetToVtxAgglomeration(
      new_to_old_facet, old_to_new_cell, agg_mesh);
  Profiler::stop("buildFacetToCellAndFacetToVtxAgglomeration");

  // cell to vtx
  Profiler::start("buildCellToVtxAgglomeration");
  buildCellToVtxAgglomeration(new_to_old_cell, old_to_new_vtx, agg_mesh);
  Profiler::stop("buildCellToVtxAgglomeration");

  Profiler::start("agglomeration::buildDualGraph");
  agg_mesh.buildDualGraph();
  Profiler::stop("agglomeration::buildDualGraph");

  Profiler::start("agglomeration::buildVtxToCell");
  agg_mesh.buildVtxToCell();
  Profiler::stop("agglomeration::buildVtxToCell");

  // transport tag
  if (!m_mesh_tags.tags[CellEnty].empty()) {
    for (const auto& [tag_name, tag] : m_mesh_tags.tags[CellEnty]) {
      agg_mesh.m_mesh_tags.tags[CellEnty][tag_name].resize(
          new_to_old_cell.size());
      for (index_t ncid = 0; ncid < new_to_old_cell.size(); ++ncid) {
        const auto row = new_to_old_cell[ncid];
        agg_mesh.m_mesh_tags.tags[CellEnty][tag_name][ncid] = tag[row[0]];
#ifndef NDEBUG
        for (const auto old_cid : row) {
          std::cout << "old_cid" << old_cid << " tag " << tag[old_cid]
                    << " new_cid " << ncid << " tag " << tag[row[0]]
                    << std::endl;
          assert(tag[old_cid] == tag[row[0]]);
        }
#endif
      }
    }
  }
  return agg_mesh;
}

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
void MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    buildVtxToCell() {
  datastructure::CrsMapUncompressed<IndexType> vtx_to_cell;
  for (IndexType cell_id = 0; cell_id < m_cell_to_vtx.size(); ++cell_id) {
    for (const auto vid : m_cell_to_vtx[cell_id]) {
      vtx_to_cell.getRow(vid).push_back(cell_id);
    }
  }
  m_vtx_to_cell = vtx_to_cell.template compress<IndexType>();
};

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
void MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    buildCellToFacet() {
  datastructure::CrsMapUncompressed<IndexType> cell_to_facet;
  const IndexType n_facets = m_facet_to_cell.size();
  for (IndexType facet_id = 0; facet_id < n_facets; ++facet_id) {
    for (const auto cell_id : m_facet_to_cell[facet_id]) {
      // if not on the boundary
      if (cell_id != IndexType(-1)) {
        cell_to_facet.getRow(cell_id).push_back(facet_id);
      }
    }
  }
  m_cell_to_facet = cell_to_facet.template compress<IndexType>();
};

template <
    typename FloatType,
    typename IndexType,
    IndexType OuterDim,
    IndexType SelfDim,
    typename Derived>
void MeshBase<FloatType, IndexType, OuterDim, SelfDim, Derived>::
    buildDualGraph() {
  datastructure::CrsMapUncompressed<IndexType> dual_graph;
  dual_graph.resize(m_cell_to_facet.size());
  for (IndexType cell_id = 0; cell_id < m_cell_to_facet.size(); ++cell_id) {
    auto& cell_neighs = dual_graph[cell_id];
    for (const auto facet_id : m_cell_to_facet.getRow(cell_id)) {
      for (const auto cell_neigh : m_facet_to_cell[facet_id]) {
        if ((cell_neigh != UNDEF) && (cell_neigh != cell_id)) {
          const auto begin = cell_neighs.begin();
          const auto end = cell_neighs.end();
          if (std::find(begin, end, cell_neigh) == end) {
            cell_neighs.push_back(cell_neigh);
          }
        }
      }
    }
    assert(
        ((m_cell_to_facet.size() == 1) ||
         (dual_graph.getRow(cell_id).size() > 0)) &&
        "Cell is unconnected");
  }
  m_dual_graph = dual_graph.template compress<IndexType>();

  if (m_cell_to_facet.size() == 1) {
    if (m_dual_graph.size() == 0) {
      m_dual_graph.indices().resize(2, 0);
    }
  }
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_BASE_HPP_
