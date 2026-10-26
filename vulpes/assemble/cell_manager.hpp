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

#ifndef VULPES_ASSEMBLE_CELL_MANAGER_HPP_
#define VULPES_ASSEMBLE_CELL_MANAGER_HPP_

#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mapping.hpp"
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
 * required by the finite element space, namely the `cellInitOptions()` static
 * method that all finite elements type must implement. The cells are then
 * mapped to the reference element and the mapping is stored. This class also
 * offers the possibility to query the neighbour of the cell in local cell
 * enumeration, which is more costly to do in global mesh enumeration.
 *
 * @note we have two kind of enumerations: the cell enumeration and the mesh (or
 * MPI) enumerations. The first ranges from 0 to the number of neighbours of the
 * cell, the second one is common to all the mesh, in particular we consider the
 * MPI local mesh enumeration, so that the i-th cell id is the one of the i-th
 * local (MPI) cell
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
    /// @brief cell id of the neighbor in global cell enumeration, local MPI
    /// enumeration
    index_t neigh_cell_id = -1;
    /// @brief cell id of the neighbor in local cell enumeration, ranges [0, num
    /// of cell neighs)
    index_t loc_neigh_cell_id = -1;
    /// @brief face id of the cell currently considered in local cell
    /// enumeration
    index_t loc_neigh_face_id = -1;
    /// @brief the currently considered face of the cell has a neigh (i.e. not
    /// boundary)
    bool have_neigh = false;
    /// @brief this class instance has been built
    bool built = false;
  };

  /**
   * @brief Construct a new Cell Manager object
   * @param mesh The mesh to manage
   * @param fe_space The finite element space associated to this cell manager
   */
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

  /// @brief Get the finite element space associated to this cell manager
  const auto& getFeSpace() const { return m_fe_space; }

  /// @brief Get the underlying mesh
  const auto& getMesh() const { return m_mesh; }

  /**
   * @brief Get and build lazily the cells of the mesh
   * @param cell_id Cell id of the considered cell in mesh (local MPI)
   * enumeration
   * @return Cell<Dim, FloatType, IndexType>& class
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

  /// @brief Get the geometrical mapping of the reference element to physical
  /// element
  /// @param cell_id Cell id of the considered cell in mesh (local MPI)
  /// enumeration
  /// @return Class deriving from `MappingBase`
  const auto& getMapping(index_t cell_id) const {
    assert(m_mappings[cell_id]);
    return m_mappings[cell_id];
  }

  /// @brief Access the underlying memory buffer for cells (some might be empty)
  const auto& getCells() const { return m_cells; }

  /**
   * @brief Find the cell id of the neighbour of a cell given the face id in
   * local cell enumeration
   * @param cell_id Cell id of the considered cell, in mesh (local MPI)
   * enumeration
   * @param loc_face_id Face id in local cell enumeration (of the cell pointed
   * by cell_id)
   * @return NeighInfo structure containing the cell id of the neigh in local
   * cell enumeration
   */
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

  /**
   * @brief Get the periodic shift needed for neighbor cell coordinate
   * transformation
   * @param neigh_cell_id Neighbor cell ID
   * @param current_cell_id Current cell ID
   * @return Periodic shift in PHYSICAL coordinates (+/- period per wrapped
   * dimension)
   *
   * Extracts period values from mesh metadata and delegates geometric
   * calculation to geometry::computePeriodicShift. Returns zero if cells are
   * not initialized.
   */
  Eigen::Array<double, MeshType::self_dim, 1> getPeriodicShift(
      index_t neigh_cell_id, index_t current_cell_id) const {
    const auto& curr_cell = m_cells[current_cell_id];
    const auto& neigh_cell = m_cells[neigh_cell_id];

    if (!curr_cell || !neigh_cell) {
      return Eigen::Array<double, dim, 1>::Zero();
    }

    // Extract period values from metadata
    const auto& md = m_mesh.getMetadata();
    Eigen::Array<double, dim, 1> period = Eigen::Array<double, dim, 1>::Zero();

    if (md.doubles.find("XPeriod") != md.doubles.end()) {
      period[0] = md.doubles.at("XPeriod")[0];
    }
    if constexpr (dim > 1) {
      if (md.doubles.find("YPeriod") != md.doubles.end()) {
        period[1] = md.doubles.at("YPeriod")[0];
      }
    }
    if constexpr (dim > 2) {
      if (md.doubles.find("ZPeriod") != md.doubles.end()) {
        throw std::logic_error("3D periodic conditions not yet implemented.");
        // period[2] = md.doubles.at("ZPeriod")[0];
      }
    }

    return geometry::computePeriodicShift<dim>(
        curr_cell->bbox(), neigh_cell->bbox(), period);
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
