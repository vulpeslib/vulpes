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

#ifndef VULPES_ASSEMBLE_CELL_MANAGER_HPP_
#define VULPES_ASSEMBLE_CELL_MANAGER_HPP_

#include <memory>
#include <vector>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace assemble {

/**
 * @brief Manages geometrical informations about the cell and its mapping to the
 * reference element
 *
 * This class constructs lazily all the cells of a mesh (in a mesh all cells are
 * represented implicitly). This requires a lot of extra memory, but the having
 * contiguous information (e.g., for vertices) significantly improves the speed
 * of the code. The cells are initialized builinding all the extra informations
 * required by the finite element space. The cells are then mapped to the
 * reference element and the mapping is stored.
 * This class also offers the possibility to query the neighbour of the cell in
 * local cell enumeration, which is more costly to do in global mesh enumeration
 */
template <typename MeshType, typename FeSpaceType>
class CellManager {
 public:
  using index_t = typename MeshType::index_t;
  using FeType = FeSpaceType;
  static inline constexpr std::size_t dim = MeshType::self_dim;
  using CellType = geometry::Cell<dim, double, index_t>;
  using MappingType = std::decay_t<decltype(FeType::getMapping(CellType{}))>;

  /**
   * @brief Information about the neighbouring cell for a certain face
   */
  struct NeighInfo {
    index_t neigh_cell_id = -1;
    index_t loc_neigh_cell_id = -1;
    index_t loc_neigh_face_id = -1;
    bool have_neigh = false;
    bool built = false;
  };

  CellManager(const MeshType& mesh, const FeSpaceType& fe_space)
      : m_mesh(mesh), m_fe_space(fe_space) {
    m_cells.resize(mesh.numCells());
    m_cell_is_normalized.resize(mesh.numCells(), false);
    m_mappings.resize(mesh.numCells());
    // copy the structure, empty the content
    m_cell_to_facet_neigh.indices() = m_mesh.getCellToFacetMap().indices();
    m_cell_to_facet_neigh.data().resize(
        m_mesh.getCellToFacetMap().data().size());
  }

  const auto& getFeSpace() const { return m_fe_space; }
  const auto& getMesh() const { return m_mesh; }
  /**
   * @brief Get and build lazily the cells
   */
  const CellType& getCell(index_t cell_id) {
    Profiler::start("getCell");
    constexpr auto cell_options = FeType::cellInitOptions();

    // create cell
    if (!m_cells[cell_id]) {
      m_cells[cell_id] = std::make_unique<geometry::Cell<dim, double, index_t>>(
          m_mesh, cell_id, cell_options);
    }

    // map cell to reference frame
    auto& cell = *m_cells[cell_id];
    std::unique_ptr<MappingType> mapping;
    if (!m_cell_is_normalized[cell_id]) {
      mapping = std::make_unique<MappingType>(
          m_fe_space.getMapping(*m_cells[cell_id]));
      mapping->transformInv_(cell.vtxs());
      m_cell_is_normalized[cell_id] = true;
    }

    // build mapping
    if (!m_mappings[cell_id]) {
      m_mappings[cell_id] = std::make_unique<MappingType>(
          m_fe_space.getMapping(*m_cells[cell_id]));
    }
    Profiler::stop("getCell");
    return cell;
  }

  const auto& getMapping(index_t cell_id) const {
    assert(m_mappings[cell_id]);
    return m_mappings[cell_id];
  }

  /// @brief Access the underlying memory buffer for cells (some might be empty)
  const auto& getCells() const { return m_cells; }

  /// @brief Find the neighbour of a cell with respect to a face in local cell
  /// enumeration
  NeighInfo findCellNeigh(index_t cell_id, index_t loc_face_id) {
    auto& neigh_info = m_cell_to_facet_neigh[cell_id][loc_face_id];
    if (neigh_info.built) {
      return neigh_info;
    }
    // global means not of the cell, it is not global in MPI sense
    const auto glob_face_id = m_mesh.getCellToFacetMap()[cell_id][loc_face_id];
    // find the two cells to which this face belongs to
    const auto cell_ids = m_mesh.getFacetToCellMap()[glob_face_id];
    // find the cell that is not cell_id
    neigh_info.neigh_cell_id = cell_ids[(cell_ids[0] == cell_id)];
    neigh_info.have_neigh =
        (neigh_info.neigh_cell_id != static_cast<index_t>(-1));
    if (neigh_info.have_neigh) {
      // find the local_cell_id in dual map from global id
      const auto& dual_map = m_mesh.getDualMap();
      const auto neighs_begin = dual_map[cell_id].begin();
      const auto neighs_end = dual_map[cell_id].end();
      neigh_info.loc_neigh_cell_id = std::distance(
          neighs_begin,
          std::find(neighs_begin, neighs_end, neigh_info.neigh_cell_id));
      assert(neigh_info.loc_neigh_cell_id < dual_map[cell_id].size());
      const auto neigh_cell_to_facet =
          m_mesh.getCellToFacetMap()[neigh_info.neigh_cell_id];
      const auto loc_neigh_face_it = std::find(
          neigh_cell_to_facet.begin(), neigh_cell_to_facet.end(), glob_face_id);
      neigh_info.loc_neigh_face_id =
          std::distance(neigh_cell_to_facet.begin(), loc_neigh_face_it);
      assert(neigh_info.loc_neigh_face_id < neigh_cell_to_facet.size());
    }
    neigh_info.built = true;
    return neigh_info;
  }

 protected:
  const MeshType& m_mesh;
  const FeType& m_fe_space;

  // the cells
  std::vector<std::unique_ptr<CellType>> m_cells;
  // table to check if the cell mapped in to the reference frame
  std::vector<bool> m_cell_is_normalized;
  // mappings for each cell
  std::vector<std::unique_ptr<MappingType>> m_mappings;
  /// @brief For each facet of each cell store the info about its neighbour
  /// The map is built lazily, the skeleton is stolen from the cell to facet
  /// map of the mesh, so that we do not have to pass in uncompressed format
  datastructure::CrsMap<NeighInfo, index_t> m_cell_to_facet_neigh;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_CELL_MANAGER_HPP_
