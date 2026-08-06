// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

#ifndef VULPES_DOFS_DOF_HANDLER_HPP_
#define VULPES_DOFS_DOF_HANDLER_HPP_

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/numbering.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vmath.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace dofs {

/**
 * @brief Compute and distribute the DoFs and sparsity pattern associated with a
 * mesh and a certain finite element space
 *
 * This class implements the tools to distribute and compute the DoFs and
 * sparsity pattern of a mesh and finite element space both in serial and in
 * parallel. The class distinguishes between the two cases by checking the
 * boolean value of MeshType::parallel().
 * The DofHandler also manages the renumbering of the DoFs to minimize the
 * bandwidth of the sparsity pattern (to enhance cache locality and reduce the
 * condition number of the final matrix). If the mesh is parallel the class
 * automatically applies a preliminary renumbering in order to minimize
 * intra-process communications at assebly-time.
 *
 * @note: before using the class call the method `finalize` to apply the
 * `cell_to_cell_dof` permutation to each of the rows in `cell_to_dof`. This is
 * not automatically done since the user may want to apply a renumbering to the
 * dofs.
 */
template <typename MeshType>
class DofHandler {
 public:
  using Mesh = MeshType;
  using index_t = typename MeshType::index_t;
  inline static constexpr bool parallel = MeshType::parallel();

  explicit DofHandler(const MeshType& mesh) : m_mesh(mesh) {}

  /**
   * @brief Distribute the DoFs (that is create a cell to dof and dof to cell
   * maps) and create a sparsity pattern for this finite element space. In
   * parallel it also applies a preliminary renumbering to minimize intra-proc
   * communications.
   */
  template <
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void distributeDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  /**
   * @brief Apply a renumbering to the DoFs to minimize the bandwidth.
   *
   * In parallel it is applied to all the owned dofs by each proc.
   *
   * @note It updates the new-to-old and old-to-new dof maps but not the
   * sparsity pattern. To conclude the (possible) composition of renumberings
   * you should call `finalize()`.
   */
  void applyRenumbering(
      const RenumberingFunctor<index_t>& renumbering_func, bool reversed);
  /**
   * @brief Get the total number of dofs for this MPI proc
   */
  std::size_t ndofs() const { return m_dof_to_cell.size(); }
  /**
   * @brief Get the total number of dofs
   */
  std::size_t ndofsGlobal() const { return m_glob_cum_ndof_per_entity.back(); }
  /**
   * @brief Get the dofs offset of each proc
   */
  const auto& dofOffset() const { return m_all_dof_offset; }
  /**
   * @brief Get the CrsMap of the sparsity pattern
   */
  const auto& getSparsityPattern() const { return m_sparsity_pattern; }
  /**
   * @brief Get the cell to dof map.
   *
   * The cell is in local index, the dof in global index
   * TODO: check it is updated after renumbering
   * TODO: this should also take into account the m_cell_to_cell_dof
   */
  const auto& getCellToDof() const { return m_cell_to_dof; }

  const auto& getCellToCellDof() const { return m_cell_to_cell_dof; }
  const auto& getCurrToRefNumbering() const { return m_new_to_old_numbering; }
  const auto& getRefToCurrNumbering() const { return m_old_to_new_numbering; }
  const auto& getGlobToLocNumbering() const { return m_global_to_local_dof; }
  const auto& getLocToGlobNumbering() const { return m_local_to_global_dof; }
  bool hasRenumbering() const { return m_has_renumbering; }

  /**
   * @brief Global dof indices of dofs living on this rank's ghost cells,
   * i.e. dofs owned by another rank but needed locally for face terms
   * (e.g. by la::Vector::createGhosted()). Deduplicated, in a stable order
   * fixed by the ghost cells' local ids. Empty for a serial mesh.
   *
   * @note Only valid after finalize() (and after renumberMpiSubdomainWise(),
   * if used) -- matches the same precondition as getCellToDof(), which this
   * is built from.
   */
  const std::vector<index_t>& getGhostDofs() const { return m_ghost_dofs; }

  /**
   * @brief Position of a ghost dof's global id within getGhostDofs(), i.e.
   * its offset within a Vector::createGhosted() vector's ghost padding.
   *
   * @note Throws std::out_of_range if dof_id is not one of this rank's
   * ghost dofs (a member of getGhostDofs()) -- unconditionally, matching
   * the existing m_global_to_local_dof.at(...) convention elsewhere in this
   * class, not gated behind NDEBUG the way an assert() would be. A caller
   * passing a bad dof_id here is exactly the class of error (silently
   * reading another rank's memory) this class exists to make loud instead.
   */
  index_t ghostDofLocalIndex(index_t dof_id) const {
    return m_ghost_dof_to_local.at(dof_id);
  }

  /**
   * @brief Number of dofs owned by this rank (all of them, for a serial
   * mesh).
   */
  index_t nOwnedDofs() const {
    if constexpr (parallel) {
      return static_cast<index_t>(
          m_all_dof_offset[mpi::rank() + 1] - m_all_dof_offset[mpi::rank()]);
    } else {
      return static_cast<index_t>(ndofsGlobal());
    }
  }

  /**
   * @brief Local index, within a Vector built by
   * la::Vector::createGhosted() from this DofHandler, of the given global
   * dof id -- whichever of owned or ghost it is. Owned dofs map to
   * [0, nOwnedDofs()); this rank's ghost dofs map to
   * [nOwnedDofs(), nOwnedDofs() + getGhostDofs().size()), in getGhostDofs()
   * order. This is the single accessor consumer code should use instead of
   * hand-rolling ownership-range arithmetic (see the note on
   * la::Vector::toLocalGhostedEigenVector()).
   *
   * @note dof_id must be owned by this rank or one of its ghost dofs.
   */
  index_t localGhostedIndex(index_t dof_id) const {
    if constexpr (parallel) {
      const auto lo = static_cast<index_t>(m_all_dof_offset[mpi::rank()]);
      const auto hi = static_cast<index_t>(m_all_dof_offset[mpi::rank() + 1]);
      if (dof_id >= lo && dof_id < hi) {
        return dof_id - lo;
      }
      return nOwnedDofs() + ghostDofLocalIndex(dof_id);
    } else {
      return dof_id;
    }
  }

  void finalize();

  /**
   * @brief Renumber the DoFs in order to minimize the MPI communications
   *
   * The idea here is that we want to enumerate the DoFs that we own so that
   * they are near to the rows of the sparse matrix that we own.
   */
  void renumberMpiSubdomainWise();

  /**
   * @brief Compute the global sparsity pattern scattered among MPI procs
   *
   * @note This method is very expensive and its main use is debugging
   */
  auto gatherSparsityPatternRank0() const;

 protected:
  bool m_has_renumbering = false;
  /**
   * @brief Compute the sparsity pattern of the global matrix
   *
   * The spartisity pattern is a local dof to local dof map created
   * by composing the dof-to-cell, global-to-local-cell, and cell-to-dof maps
   */
  template <typename FeSpace>
  void computeSparsityPattern();

  /**
   * @brief Compute the sparsity pattern of the global matrix for a certain dof
   *
   * The function needs a pair of buffers where to put temporary results of the
   * computations.
   *
   * @tparam the cell distance (in dual sense) with which dof interacts, that is
   * they have non zero integrals. E.g. 0 for continuous elements, 1 for DG
   *
   * @return a pair containing on which of the two buffers there is the sparsity
   * pattern of the dof (0 for buffer1, 1 for buffer2) and the size of the
   * sparsity pattern
   */
  template <bool DofInteractionDistance>
  std::pair<index_t, index_t> computeSparsityForDof(
      index_t dof_id, index_t* buffer1, index_t* buffer2);

  /**
   * @brief Distribute the dofs associated to a certain geometric entity.
   *
   * @tparam SubentityDim the dimension of the entity we want to distribute
   * - 0: Vertices
   * - 1: Edges
   * - 2: Faces
   * - 3: Volumes
   * SubentityDim must be smaller or equal to Dim
   *
   * It fills the uncompressed crs map passed as second input.
   * The map links the dof (in local enumeration) to the global cell id.
   *
   * In parallel, it also builds:
   * - m_local_to_global_dof
   * - m_global_to_local_dof
   * - m_owned_dofs
   * - m_local_owned_dofs
   * - m_shared_dofs
   * - m_local_shared_dofs
   *
   * @param fe_space the finite element space that defines the cell DoFs
   * @param dof_to_cell the CrsMapUncompressed to update
   */
  template <
      std::size_t SubentityDim,
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void distributeSubentityDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
      auto& dof_to_cell);

  /**
   * @brief Distribute the dofs associated to a all geometric entities.
   *
   * It fills the uncompressed crs map passed as second input.
   * The map links the dof (in local enumeration) to the global cell id
   *
   * In parallel, it also builds:
   * - m_local_to_global_dof
   * - m_global_to_local_dof
   * - m_owned_dofs
   * - m_local_owned_dofs
   * - m_shared_dofs
   * - m_local_shared_dofs
   *
   * @param fe_space the finite element space that defines the cell DoFs
   * @param dof_to_cell the CrsMapUncompressed to update
   */
  template <
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void distributeAllSubentityDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
      auto& dof_to_cell);

  /**
   * @brief Invert the dof to cell mapping.
   *
   * The forward and inverted map are compressed and saved as the attributes
   * `m_dof_to_cell` and `m_cell_to_dof`. The latter, during inversion,
   * transforms the global cell id to local cell id to have dense rows.
   *
   * @note it also sort the dofs to make the computations of the sparsity
   * pattern quicker
   */
  void invertDofToCellMappingAndCompress(auto& dof_to_cell);

  /**
   * @brief Builds m_ghost_dofs/m_ghost_dof_to_local from this rank's ghost
   * cells (mesh-level) and m_cell_to_dof (already in global numbering).
   * Called once, from finalize(), after m_cell_to_dof's global-numbering
   * conversion. No-op for a serial mesh.
   */
  void buildGhostDofs();

  /**
   * @brief Computes the total number of DoFs.
   */
  template <
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void computeNumDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  /**
   * @brief Sorts shared dofs following global (geometric) enumeration.
   *
   * It sorts shared dofs in both local and global enumeration following the
   * global (geometric) enumeration. This make sense only in parallel.
   */
  void sortSharedDofs();

  /**
   * @brief Compute owned cell dofs and boundary dofs.
   *
   * Find which are the DoFs that belong to cell that are owned by this proc.
   * Moreover, find which are the DoFs that lie on the boundary on the
   * partition, that is, DoFs that belong both to ghost cells and owned cells.
   *
   * Namely, it fills `m_partition_bnd_dofs` and leaves it sorted
   *
   * This make sense only in parallel.
   */
  void computeOwnedCellDofsAndBndDofs();

  /**
   * @brief Compute the slice of the sparsity pattern that belongs to this proc.
   *
   * This make sense only in parallel. The sparsity pattern must be available.
   */
  auto computeOwnedSparsityPattern();

  /**
   * @brief Build the local enumeration of the basis functions for each cell.
   */
  template <
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void buildCellToCellDof(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  ////////////////////////////////////////////////////////////////////////////

  /**
   * Reference to the mesh
   */
  const MeshType& m_mesh;

  /**
   * Map each (local) dof to the global cells to which it belongs to
   */
  datastructure::CrsMap<index_t, index_t> m_dof_to_cell;
  /**
   * Map each (local) cell to the dofs that are inside it
   *
   * The dofs are first computed in local enumeration and are transformed
   * into global enumeration during the call to `finalize()`
   */
  datastructure::CrsMap<index_t, index_t> m_cell_to_dof;
  /**
   * Map each (local) cell to the dofs inside that cell, in cell enumeration
   */
  datastructure::CrsMap<index_t, index_t> m_cell_to_cell_dof;

  /**
   * Sparsity pattern for each (local) dof to the (global) dof it interacts with
   */
  datastructure::CrsMap<index_t, index_t> m_sparsity_pattern;
  /**
   * Cumulative number of dofs associated with each sub-dimensional entity
   * vtxs, edges, faces, volumes
   */
  std::array<index_t, MeshType::self_dim + 2> m_glob_cum_ndof_per_entity = {0};
  /**
   * Define the type of the new to old map.
   * In parallel, to save memory, the new to old numbering is implemented
   * differently
   */
  using MappingType = std::conditional_t<
      MeshType::parallel(),
      boost::unordered_flat_map<index_t, index_t>,
      std::vector<index_t>>;
  /**
   * map from the old numbering (the one associated with the geometry in
   * serial, the local one in parallel) to the new one
   */
  std::vector<index_t> m_old_to_new_numbering;
  /**
   * map from the new numbering to the old one (the one associated with the
   * geometry in serial, the local one in parallel)
   */
  MappingType m_new_to_old_numbering;

  ////////////////////////////////////////////////////////////////////////////
  // parallel data
  ////////////////////////////////////////////////////////////////////////////

  /**
   * Cumulative number of dofs associated with each sub-dimensional entity
   * vtxs, edges, faces, volumes for this proc
   */
  std::array<index_t, MeshType::self_dim + 2> m_loc_cum_ndof_per_entity = {0};

  /**
   * map the dof in local enumeration to the one associated with the geometry
   */
  std::vector<index_t> m_local_to_global_dof;
  /**
   * map the dof associated with the geometry to the one in local enumeration
   */
  boost::unordered_flat_map<index_t, index_t> m_global_to_local_dof;

  /**
   * list of owned dofs in global enumeration.
   * a dof is owned if belongs to one of the cells of this proc AND
   * it is not on the boundary of the partition.
   * a dof cannot be owned and shared at the same time.
   */
  std::vector<index_t> m_owned_dofs;
  /**
   * list of shared dofs in global enumeration.
   * a dof is shared if it belongs (also) to any of the ghost cells.
   * a dof cannot be owned and shared at the same time.
   */
  std::vector<index_t> m_shared_dofs;
  /**
   * list of owned dofs in local enumeration
   */
  std::vector<index_t> m_local_owned_dofs;
  /**
   * list of shared dofs in local enumeration
   */
  std::vector<index_t> m_local_shared_dofs;

  /**
   * global dof offset from which this proc can start numbering the owned dofs
   * in the mpi renumbering
   */
  std::size_t m_dof_offset = 0;
  /**
   * global dof offset from which this proc can start numbering the owned dofs
   * in the mpi renumbering for each processor
   */
  std::vector<std::size_t> m_all_dof_offset;
  /**
   * dofs that belong to owned cells in local enumeration
   */
  std::vector<index_t> m_owned_cells_dofs;

  /**
   * matrix partitioning info
   */
  std::size_t m_owning_matrix_rows = 0;

  /**
   * dofs that are on the boundary of the partition
   * these are shared dofs that belong also to owned cells
   */
  std::vector<index_t> m_partition_bnd_dofs;

  /**
   * global dof indices of this rank's ghost-cell dofs, deduplicated, stable
   * order -- see getGhostDofs(). Built once by buildGhostDofs(), called
   * from finalize().
   */
  std::vector<index_t> m_ghost_dofs;
  /**
   * global dof id -> its position within m_ghost_dofs -- see
   * ghostDofLocalIndex().
   */
  boost::unordered_flat_map<index_t, index_t> m_ghost_dof_to_local;

  ////////////////////////////////////////////////////////////////////////////
  // parallel data, rank 0 only
  ////////////////////////////////////////////////////////////////////////////
  /**
   * the global m_old_to_new_numbering map, owned only by MPI proc 0
   */
  std::vector<index_t> m_all_old_to_new_numbering;
  /**
   * list of all shared dofs in global enumeration, owned only by MPI proc 0
   */
  std::vector<std::vector<index_t>> m_all_shared_dof;
  /**
   * list of m_partition_bnd_dofs for each proc, owned only by MPI proc 0
   */
  std::vector<std::vector<index_t>> m_all_partition_bnd_dofs;
};

template <typename MeshType>
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::buildCellToCellDof(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  // copy the sparsity pattern from the one of `m_cell_to_dof`
  m_cell_to_cell_dof = m_cell_to_dof;
  // cell_id is the local id in MPI numeration
  for (index_t cell_id = 0; cell_id < m_cell_to_cell_dof.size(); ++cell_id) {
    for (auto& dof_id : m_cell_to_cell_dof[cell_id]) {
      // expand information of dof_id by expoiting global (geometric)
      // enumeration
      index_t global_dof_id = dof_id;
      if constexpr (MeshType::parallel()) {
        global_dof_id = m_local_to_global_dof[dof_id];
      }
      index_t enty_dim = 0;
      while (!(global_dof_id < m_glob_cum_ndof_per_entity[enty_dim + 1])) {
        enty_dim++;
      }
      const index_t entity_dof_id =
          global_dof_id - m_glob_cum_ndof_per_entity[enty_dim];
      const index_t n_dofs_per_entity =
          fe_space.getNumDofsForSubdimEntity(enty_dim);
      const index_t owning_enty_id = entity_dof_id / n_dofs_per_entity;
      const index_t enty_multiplicity = entity_dof_id % n_dofs_per_entity;
      // pass the expanded information to the fe space and update dof_id
      // from global to local numbering (cell based, not MPI partition based)
      dof_id = fe_space.dofToCellDof(
          m_mesh, cell_id, owning_enty_id, enty_dim, enty_multiplicity);
    }
  }
}

template <typename MeshType>
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::computeNumDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  for (std::size_t d = 0; d < FeSpace::dim + 1; ++d) {
    const auto n_dofs_per_entity = fe_space.getNumDofsForSubdimEntity(d);
    const auto n_glob_entities = m_mesh.nEntity(d);
    auto n_loc_entities = m_mesh.nLocEntity(d);
    if constexpr (MeshType::parallel()) {
      n_loc_entities += m_mesh.nGhostEntity(d);
    }
    m_glob_cum_ndof_per_entity[d + 1] =
        m_glob_cum_ndof_per_entity[d] + n_dofs_per_entity * n_glob_entities;
    m_loc_cum_ndof_per_entity[d + 1] =
        m_loc_cum_ndof_per_entity[d] + n_dofs_per_entity * n_loc_entities;
  }
}

template <typename MeshType>
template <
    std::size_t SubentityDim,
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::distributeSubentityDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
    auto& dof_to_cell) {
  const index_t n_dofs_per_entity =
      fe_space.getNumDofsForSubdimEntity(SubentityDim);
  if (n_dofs_per_entity > 0) {
    index_t n_loc_entity = m_mesh.nLocEntity(SubentityDim);
    if constexpr (MeshType::parallel()) {
      n_loc_entity += m_mesh.nGhostEntity(SubentityDim);
    }
    // for each entity in the mesh, may be vertex, edge, facet, cell
    for (index_t enty_id = 0; enty_id < n_loc_entity; ++enty_id) {
      // for each dof that belongs to this entity
      for (index_t j = 0; j < n_dofs_per_entity; ++j) {
        // compute global dof id
        index_t global_enty_id = enty_id;
        if constexpr (MeshType::parallel()) {
          global_enty_id = m_mesh.localToGlobal(SubentityDim)[enty_id];
        }
        const auto glob_dof_id = m_glob_cum_ndof_per_entity[SubentityDim] +
                                 global_enty_id * n_dofs_per_entity + j;
        auto loc_dof_id = glob_dof_id;
        if constexpr (MeshType::parallel()) {
          loc_dof_id = m_local_to_global_dof.size();
          m_local_to_global_dof.push_back(glob_dof_id);
          m_global_to_local_dof[glob_dof_id] = loc_dof_id;
        }
        // put the `dof_id` in the `dof_to_cell map`
        // different behavior if we are in a cell or not
        if constexpr (SubentityDim == Dim) {
          // we are in a cell, we know to which cell this dof belongs to
          dof_to_cell[loc_dof_id].push_back(global_enty_id);
          // in parallel we must keep track of owned and shared dofs
          if constexpr (MeshType::parallel()) {
            // we own the cell dof if we own the cell
            if (enty_id < m_mesh.nLocEntity(SubentityDim)) {
              m_owned_dofs.push_back(glob_dof_id);
              m_local_owned_dofs.push_back(loc_dof_id);
            } else {
              m_shared_dofs.push_back(glob_dof_id);
              m_local_shared_dofs.push_back(loc_dof_id);
            }
          }
        } else {
          const auto& enty_to_cell_map =
              m_mesh.template getEntityToCellGlobalMap<SubentityDim>();
          // loop over all the cells to which this entity belongs to
          for (const auto cell_id : enty_to_cell_map[enty_id]) {
            // facet mappings always have two elements, one of which may be -1
            // in this case we skip it
            if constexpr (SubentityDim == Dim - 1) {
              if (cell_id == static_cast<decltype(cell_id)>(-1)) {
                continue;
              }
            }
            dof_to_cell[loc_dof_id].push_back(cell_id);
            // in parallel we must keep track of owned and shared dofs
            if constexpr (MeshType::parallel()) {
              // if the dof belongs to an entity that is on a ghost cell
              // than it is a shared dof
              const auto local_cell_id = m_mesh.globalToLocal(Dim).at(cell_id);
              if ((local_cell_id >= m_mesh.nLocEntity(Dim)) &&
                  (m_shared_dofs.empty() ||
                   m_shared_dofs.back() != glob_dof_id)) {
                m_shared_dofs.push_back(glob_dof_id);
                m_local_shared_dofs.push_back(loc_dof_id);
              }
            }
          }
          // if the dof is not shared, than it is owned
          if constexpr (MeshType::parallel()) {
            if (!(m_shared_dofs.size() &&
                  (m_shared_dofs.back() == glob_dof_id))) {
              m_owned_dofs.push_back(glob_dof_id);
              m_local_owned_dofs.push_back(loc_dof_id);
            }
          }
        }
      }
    }
  }
}

template <typename MeshType>
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::distributeAllSubentityDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
    auto& dof_to_cell) {
  distributeSubentityDofs<0>(fe_space, dof_to_cell);
  if constexpr (FeSpace::dim > 0) {
    distributeSubentityDofs<1>(fe_space, dof_to_cell);
  }
  if constexpr (FeSpace::dim > 1) {
    distributeSubentityDofs<2>(fe_space, dof_to_cell);
  }
  if constexpr (FeSpace::dim > 2) {
    distributeSubentityDofs<3>(fe_space, dof_to_cell);
  }
}

template <typename MeshType>
void DofHandler<MeshType>::sortSharedDofs() {
  std::vector<index_t> idxs(m_shared_dofs.size());
  std::iota(idxs.begin(), idxs.end(), 0);
  std::sort(idxs.begin(), idxs.end(), [this](auto a, auto b) {
    return m_shared_dofs[a] < m_shared_dofs[b];
  });
  // apply sorting permutation
  std::vector<index_t> tmp(m_shared_dofs.size());
  for (std::size_t i = 0; i < idxs.size(); ++i) {
    tmp[i] = m_shared_dofs[idxs[i]];
  }
  std::swap(tmp, m_shared_dofs);
  for (std::size_t i = 0; i < idxs.size(); ++i) {
    tmp[i] = m_local_shared_dofs[idxs[i]];
  }
  std::swap(tmp, m_local_shared_dofs);
}

template <typename MeshType>
void DofHandler<MeshType>::invertDofToCellMappingAndCompress(
    auto& dof_to_cell) {
  constexpr std::size_t static_buffer_size =
      vmath::pow((index_t)7, MeshType::self_dim);
  datastructure::CrsMapUncompressed<index_t, static_buffer_size> cell_to_dof;
  auto n_loc_cell = m_mesh.nLocEntity(MeshType::self_dim);
  if constexpr (MeshType::parallel()) {
    n_loc_cell += m_mesh.nGhostEntity(MeshType::self_dim);
  }
  cell_to_dof.resize(n_loc_cell);
  for (std::size_t dof_id = 0; dof_id < dof_to_cell.size(); ++dof_id) {
    // we exploit the fact that the dofs are sorted later
    // when we compute the sparsity pattern
    // TODO: is this already sorted if in serial?
    std::sort(dof_to_cell[dof_id].begin(), dof_to_cell[dof_id].end());
    for (const auto global_cell_id : dof_to_cell[dof_id]) {
      auto loc_cell_id = global_cell_id;
      if constexpr (MeshType::parallel()) {
        loc_cell_id =
            m_mesh.globalToLocal(MeshType::self_dim).at(global_cell_id);
      }
      cell_to_dof[loc_cell_id].push_back(dof_id);
    }
  }

  m_dof_to_cell = dof_to_cell.template compress<index_t>();
  m_cell_to_dof = cell_to_dof.template compress<index_t>();
}

template <typename MeshType>
void DofHandler<MeshType>::computeOwnedCellDofsAndBndDofs() {
  const auto max_dof_idx =
      m_cell_to_dof.indices()[m_mesh.nLocEntity(MeshType::self_dim)];
  const auto& data = m_cell_to_dof.data();
  boost::unordered_flat_set<index_t> owned_cells_dof(
      data.begin(), data.begin() + max_dof_idx);
  m_owned_cells_dofs.assign(owned_cells_dof.begin(), owned_cells_dof.end());

  // find which dofs lie on the partition
  // i.e. they are both shared and belong to owned cells
  for (auto loc_dof_id : m_owned_cells_dofs) {
    const auto glob_dof_id = m_local_to_global_dof[loc_dof_id];
    const auto it = std::lower_bound(
        m_shared_dofs.begin(), m_shared_dofs.end(), glob_dof_id);
    if ((it != m_shared_dofs.end()) && (*it == glob_dof_id)) {
      m_partition_bnd_dofs.push_back(glob_dof_id);
    }
  }
  std::sort(m_partition_bnd_dofs.begin(), m_partition_bnd_dofs.end());
}

template <typename MeshType>
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::distributeDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  // smallest row size that make sense
  // namely we fill all the space we have in the `SmallVector`
  constexpr std::size_t static_row_size =
      sizeof(std::vector<index_t>) / sizeof(index_t);
  datastructure::CrsMapUncompressed<index_t, static_row_size> dof_to_cell;
  static_assert(FeSpace::dim == MeshType::self_dim);

  computeNumDofs(fe_space);
  dof_to_cell.resize(m_loc_cum_ndof_per_entity[FeSpace::dim + 1]);
  PROFILE_INTERVAL(distributeAllSubentityDofs(fe_space, dof_to_cell));

  if (MeshType::parallel()) {
    // we sort them because it is easier for rank 0 to use them
    // when computing the global renumbering
    PROFILE_INTERVAL(sortSharedDofs());
  }

  PROFILE_INTERVAL(invertDofToCellMappingAndCompress(dof_to_cell));

  PROFILE_INTERVAL(buildCellToCellDof(fe_space));

  if constexpr (MeshType::parallel()) {
    PROFILE_INTERVAL(computeOwnedCellDofsAndBndDofs());
  }

  PROFILE_INTERVAL(computeSparsityPattern<FeSpace>());

  if constexpr (MeshType::parallel()) {
    m_all_dof_offset.resize(mpi::size() + 1, 0);
    const auto total_dofs = m_glob_cum_ndof_per_entity.back();
    for (int p = 0; p < mpi::size(); ++p) {
      const auto reminder = (p < (total_dofs % mpi::size())) ? 1 : 0;
      m_all_dof_offset[p + 1] =
          m_all_dof_offset[p] + total_dofs / mpi::size() + reminder;
    }
  }
}

template <typename MeshType>
template <bool DofInteractionDistance>
std::pair<typename MeshType::index_t, typename MeshType::index_t>
DofHandler<MeshType>::computeSparsityForDof(
    typename MeshType::index_t dof_id,
    typename MeshType::index_t* buffer1,
    typename MeshType::index_t* buffer2) {
  static std::array<std::size_t, 2> buffers_size = {0, 0};
  static std::size_t active_buffer = 0;
  buffers_size = {0, 0};
  active_buffer = 0;
  std::array<index_t*, 2> buffers = {buffer1, buffer2};

  // merge all the dofs that belong to this cell (`dofs_view`) and the
  // others (`buffer[active_buffer]`) into the inactive buffer (`buffer[1 -
  // active_buffer]`). We assume the dofs are sorted and we remove
  // duplicates
  const auto updateBuffer = [&](auto dofs_view) {
    const index_t* f1 = dofs_view.data();
    const index_t* l1 = f1 + dofs_view.size();
    const index_t* f2 = buffers[active_buffer];
    const index_t* l2 = f2 + buffers_size[active_buffer];
    index_t* o = buffers[1 - active_buffer];
    // WARNING: this is not thread-safe
    buffers_size[1 - active_buffer] =
        std::distance(o, std::set_union(f1, l1, f2, l2, o));
    // at each iteration we swap the source buffer with all the dofs and
    // the destination buffer where we make the union, to avoid an extra
    // copy
    buffers_size[active_buffer] = 0;
    active_buffer = 1 - active_buffer;
  };

  // for each cell to which this dof belongs to
  for (index_t global_cell_id : m_dof_to_cell[dof_id]) {
    auto local_cell_id = global_cell_id;
    if constexpr (MeshType::parallel()) {
      local_cell_id =
          m_mesh.globalToLocal(MeshType::self_dim).at(global_cell_id);
    }
    updateBuffer(m_cell_to_dof[local_cell_id]);
    // if there is interaction with also the neighbours
    // e.g. if we are in DG each dof belongs to one cell but there
    // are face couplings
    if constexpr (DofInteractionDistance) {
      for (index_t loc_neigh_cell_id : m_mesh.getDualMap()[local_cell_id]) {
        updateBuffer(m_cell_to_dof[loc_neigh_cell_id]);
      }
    }
  }

  return {active_buffer, buffers_size[active_buffer]};
}

template <typename MeshType>
template <typename FeSpace>
void DofHandler<MeshType>::computeSparsityPattern() {
  static constexpr std::size_t n_max_dofs_per_row = 1048576;
  static std::array<std::array<index_t, n_max_dofs_per_row>, 2> buffers;

  // Probe a good static size for the uncompressed map.
  // We compute the sparsity pattern for some random dof ids
  // and check which is the number of nnz at that row.
  // We then ask for a static size that is greater than the average
  constexpr index_t probe_size = 1000;
  index_t nnz = 16;
  if (m_dof_to_cell.size() > probe_size) {
    nnz = 0;
    std::mt19937 gen(0);
    std::uniform_int_distribution<uint64_t> dis(0, m_dof_to_cell.size() - 1);
    for (index_t i = 0; i < probe_size; ++i) {
      const auto random_dof_id = dis(gen);
      const auto [active_buffer, buffer_size] =
          computeSparsityForDof<FeSpace::dofsInteractionDistance()>(
              random_dof_id, buffers[0].data(), buffers[1].data());
      nnz += buffer_size;
    }
    nnz /= probe_size;
  }
  std::cout << "Sparsity pattern probing suggested size: " << nnz << std::endl;
  auto uncompressed_sparsity_pattern =
      datastructure::getUncompressedCrsMapWithStaticStorageGreaterThan<index_t>(
          nnz);
  std::visit(
      [&](auto& map) { map.resize(m_dof_to_cell.size()); },
      uncompressed_sparsity_pattern);

  // compute the sparsity pattern for all the dofs
  for (index_t dof_id = 0; dof_id < m_dof_to_cell.size(); ++dof_id) {
    const auto [active_buffer, buffer_size] =
        computeSparsityForDof<FeSpace::dofsInteractionDistance()>(
            dof_id, buffers[0].data(), buffers[1].data());
    const auto nnz_dofid = buffer_size;
    // copy the sparsity pattern from the static buffer to the uncompressed map
    std::visit(
        [dof_id, nnz_dofid, active_buffer](auto& map) {
          map[dof_id].assign(
              buffers[active_buffer].data(),
              buffers[active_buffer].data() + nnz_dofid);
        },
        uncompressed_sparsity_pattern);
  }

  // compress the sparsity pattern
  m_sparsity_pattern = std::visit(
      [](const auto& map) { return map.template compress<index_t>(); },
      uncompressed_sparsity_pattern);
}

template <typename MeshType>
void DofHandler<MeshType>::renumberMpiSubdomainWise() {
  std::cout << "Call: renumberMpiSubdomainWise" << std::endl;
  m_has_renumbering = true;
  const auto size = mpi::size();
  // collect the size of owned dofs and the list of shared dofs
  std::vector<std::size_t> cum_dof_offset(size + 1, 0);
  m_all_shared_dof.resize(size);
  m_all_partition_bnd_dofs.resize(size);

  if (mpi::root()) {
    cum_dof_offset[1] = m_owned_dofs.size();
    m_all_shared_dof[0] = m_shared_dofs;
    m_all_partition_bnd_dofs[0] = m_partition_bnd_dofs;
    for (int p = 1; p < size; ++p) {
      const auto owned_dof_p = mpi::recv<std::size_t>(p);
      cum_dof_offset[p + 1] = cum_dof_offset[p] + owned_dof_p;
      mpi::recv(m_all_shared_dof[p], p);
      mpi::recv(m_all_partition_bnd_dofs[p], p);
    }
  } else {
    mpi::send(m_owned_dofs.size(), 0);
    mpi::send(m_shared_dofs, 0);
    mpi::send(m_partition_bnd_dofs, 0);
  }
  // root renumbers the shared dofs and sends them
  std::vector<index_t> shared_renumbering;
  m_dof_offset = 0;
  if (mpi::root()) {
    // all the shared dofs without duplicates
    std::vector<index_t> unq_shared_dof;
    // list of boundary shared dofs "belonging" to proc p
    // that is a bnd dof is owned by the proc with smallest rank that shares it
    std::vector<index_t> bnd_dof_belonging_to_p;
    // global-global old to new numbering
    m_all_old_to_new_numbering.resize(m_glob_cum_ndof_per_entity.back(), -1);
    std::vector<index_t> tmp_buffer;

    for (int p = 0; p < size - 1; ++p) {
      // to be numbered, they belong to p
      std::set_difference(
          m_all_partition_bnd_dofs[p].begin(),
          m_all_partition_bnd_dofs[p].end(), unq_shared_dof.begin(),
          unq_shared_dof.end(), std::back_inserter(bnd_dof_belonging_to_p));
      // compute the dof offset taking into account the shared between 0 and p
      for (int i = p; i < size; ++i) {
        cum_dof_offset[i + 1] += bnd_dof_belonging_to_p.size();
      }
      mpi::send(cum_dof_offset[p + 1], p + 1);
      const auto offset_without_shared =
          cum_dof_offset[p + 1] - bnd_dof_belonging_to_p.size();
      for (std::size_t i = 0; i < bnd_dof_belonging_to_p.size(); ++i) {
        m_all_old_to_new_numbering[bnd_dof_belonging_to_p[i]] =
            offset_without_shared + i;
      }
      // update unq_shared_dof
      std::set_union(
          unq_shared_dof.begin(), unq_shared_dof.end(),
          m_all_partition_bnd_dofs[p].begin(),
          m_all_partition_bnd_dofs[p].end(), std::back_inserter(tmp_buffer));
      std::swap(unq_shared_dof, tmp_buffer);
      bnd_dof_belonging_to_p.resize(0);
      tmp_buffer.resize(0);
    }

    // renumber owning according to offset in sequence for self
    m_old_to_new_numbering.resize(m_local_to_global_dof.size());
    for (std::size_t i = 0; i < m_owned_dofs.size(); ++i) {
      m_old_to_new_numbering[m_global_to_local_dof.at(m_owned_dofs[i])] = i;
      m_all_old_to_new_numbering[m_owned_dofs[i]] = i;
    }

    // recive enumeration from all
    std::vector<index_t> tmp_own_global_old;
    std::vector<index_t> tmp_own_global_new;
    for (int p = 1; p < size; ++p) {
      mpi::recv(tmp_own_global_old, p);
      mpi::recv(tmp_own_global_new, p);
      for (std::size_t i = 0; i < tmp_own_global_old.size(); ++i) {
        m_all_old_to_new_numbering[tmp_own_global_old[i]] =
            tmp_own_global_new[i];
      }
    }

    // find the enumeration for each proc
    for (int p = 1; p < size; ++p) {
      shared_renumbering.resize(m_all_shared_dof[p].size());
      for (std::size_t i = 0; i < m_all_shared_dof[p].size(); ++i) {
        shared_renumbering[i] =
            m_all_old_to_new_numbering[m_all_shared_dof[p][i]];
      }
      mpi::send(shared_renumbering, p);
    }
    // find the enumeration for self
    shared_renumbering.resize(m_all_shared_dof[0].size());
    for (std::size_t i = 0; i < m_all_shared_dof[0].size(); ++i) {
      shared_renumbering[i] =
          m_all_old_to_new_numbering[m_all_shared_dof[0][i]];
    }
  } else {
    m_dof_offset = mpi::recv<std::size_t>(0);
    // renumber according to offset in sequence
    std::vector<index_t> own_global_old;
    std::vector<index_t> own_global_new;
    m_old_to_new_numbering.resize(m_local_to_global_dof.size());
    for (std::size_t i = 0; i < m_owned_dofs.size(); ++i) {
      const auto glob_own_id = m_owned_dofs[i];
      const auto loc_own_id = m_global_to_local_dof.at(glob_own_id);
      const index_t new_glob_id = i + m_dof_offset;
      m_old_to_new_numbering[loc_own_id] = new_glob_id;
      own_global_old.push_back(glob_own_id);
      own_global_new.push_back(new_glob_id);
    }
    mpi::send(own_global_old, 0);
    mpi::send(own_global_new, 0);
    mpi::recv(shared_renumbering, 0);
  }
  // broadcast the offset
  m_all_dof_offset.resize(mpi::size() + 1);
  m_all_dof_offset.back() = m_glob_cum_ndof_per_entity.back();
  for (int p = 0; p < mpi::size(); ++p) {
    m_all_dof_offset[p] = m_dof_offset;
    mpi::bcast(m_all_dof_offset[p], p);
  }
  // apply the shared dof renumbering
  assert(shared_renumbering.size() == m_shared_dofs.size());
  for (std::size_t i = 0; i < m_shared_dofs.size(); ++i) {
    m_old_to_new_numbering[m_local_shared_dofs[i]] = shared_renumbering[i];
  }
  // invert mapping
  m_new_to_old_numbering.clear();
  for (std::size_t i = 0; i < m_old_to_new_numbering.size(); ++i) {
    m_new_to_old_numbering[m_old_to_new_numbering[i]] = i;
  }
}

template <typename MeshType>
void DofHandler<MeshType>::applyRenumbering(
    const RenumberingFunctor<typename MeshType::index_t>& renumbering_func,
    bool reversed) {
  m_has_renumbering = true;
  assert(m_old_to_new_numbering.size() == m_new_to_old_numbering.size());
  using SparsityPatternType = decltype(m_sparsity_pattern);
  SparsityPatternType* sparsity_pattern_ptr = &m_sparsity_pattern;
  std::shared_ptr<SparsityPatternType> owned_sparsity_pattern;
  if (MeshType::parallel()) {
    owned_sparsity_pattern =
        std::make_shared<SparsityPatternType>(computeOwnedSparsityPattern());
    sparsity_pattern_ptr = owned_sparsity_pattern.get();
  }
  const auto [perm, perm_inv] =
      renumbering_func(*sparsity_pattern_ptr, reversed);
  assert(perm.size() == perm_inv.size());
  // apply perm and perm_inv to mappings
  if constexpr (MeshType::parallel()) {
    const auto size = mpi::size();
    // update the old to new for owned dofs
    std::vector<index_t> new_owned_dof_id(m_owned_dofs.size());
    {
      std::vector<index_t> tmp = m_old_to_new_numbering;
      for (std::size_t i = 0; i < perm.size(); ++i) {
        tmp[m_local_owned_dofs[i]] =
            m_old_to_new_numbering[m_local_owned_dofs[perm[i]]];
        new_owned_dof_id[i] =
            m_old_to_new_numbering[m_local_owned_dofs[perm[i]]];
      }
      m_old_to_new_numbering = std::move(tmp);
    }

    std::vector<index_t> new_shared_numbering;
    if (mpi::root()) {
      // get the new numbering of the dofs owned by each proc
      std::vector<index_t> owned_dofs_p = m_owned_dofs;
      for (int p = 0; p < size; ++p) {
        if (p > 0) {
          mpi::recv(owned_dofs_p, p);
          mpi::recv(new_owned_dof_id, p);
        }
        assert(new_owned_dof_id.size() == owned_dofs_p.size());
        for (std::size_t i = 0; i < new_owned_dof_id.size(); ++i) {
          m_all_old_to_new_numbering[owned_dofs_p[i]] = new_owned_dof_id[i];
        }
      }

      // send new numbering of shared
      for (int p = 1; p < size; ++p) {
        new_shared_numbering.resize(m_all_shared_dof[p].size());
        for (std::size_t i = 0; i < m_all_shared_dof[p].size(); ++i) {
          new_shared_numbering[i] =
              m_all_old_to_new_numbering[m_all_shared_dof[p][i]];
        }
        mpi::send(new_shared_numbering, p);
      }
      // do the same for self
      new_shared_numbering.resize(m_shared_dofs.size());
      for (std::size_t i = 0; i < m_shared_dofs.size(); ++i) {
        new_shared_numbering[i] = m_all_old_to_new_numbering[m_shared_dofs[i]];
      }
    } else {
      mpi::send(m_owned_dofs, 0);
      // new glob ids for m_owned_dofs
      mpi::send(new_owned_dof_id, 0);
      // new enumeration for shared
      mpi::recv(new_shared_numbering, 0);
    }
    // apply new enumeration for shared
    assert(m_local_shared_dofs.size() == new_shared_numbering.size());
    for (std::size_t i = 0; i < m_local_shared_dofs.size(); ++i) {
      m_old_to_new_numbering[m_local_shared_dofs[i]] = new_shared_numbering[i];
    }
    // invert the old_to_new
    m_new_to_old_numbering.clear();
    for (std::size_t i = 0; i < m_old_to_new_numbering.size(); ++i) {
      m_new_to_old_numbering[m_old_to_new_numbering[i]] = i;
    }
  } else {
    if (m_old_to_new_numbering.size() != perm.size()) {
      m_old_to_new_numbering = std::move(perm);
      m_new_to_old_numbering = std::move(perm_inv);
    } else {
      for (std::size_t i = 0; i < m_old_to_new_numbering.size(); ++i) {
        m_old_to_new_numbering[i] = perm[m_old_to_new_numbering[i]];
        m_new_to_old_numbering[i] = perm_inv[m_new_to_old_numbering[i]];
      }
    }
  }
}

template <typename MeshType>
auto DofHandler<MeshType>::computeOwnedSparsityPattern() {
  if (MeshType::parallel()) {
    // build inverse map (from the local id of an owned dof to the owned id)
    const auto n_local_dofs = m_owned_dofs.size() + m_shared_dofs.size();
    std::vector<index_t> loc_owned_dofs_inv(n_local_dofs, -1);
    for (std::size_t i = 0; i < m_local_owned_dofs.size(); ++i) {
      loc_owned_dofs_inv[m_local_owned_dofs[i]] = i;
    }
    //
    std::decay_t<decltype(m_sparsity_pattern)> owned_map({}, {});
    const auto& indices = m_sparsity_pattern.indices();
    const auto& data = m_sparsity_pattern.data();
    owned_map.indices().push_back(0);
    for (const auto own_loc_dof_id : m_local_owned_dofs) {
      const auto row_start = indices[own_loc_dof_id];
      const index_t row_size = indices[own_loc_dof_id + 1] - row_start;
      index_t real_size = 0;
      for (index_t j = 0; j < row_size; ++j) {
        const index_t new_glob_id = data[row_start + j];
        const index_t loc_id = m_new_to_old_numbering[new_glob_id];
        const index_t old_glob_id = m_local_to_global_dof[loc_id];
        const auto it = std::lower_bound(
            m_shared_dofs.begin(), m_shared_dofs.end(), old_glob_id);
        // if it is not shared, than it is owned
        // shared are many less, thus it is quicker than to search in owned
        if ((it == m_shared_dofs.end()) || (*it != old_glob_id)) {
          owned_map.data().push_back(loc_owned_dofs_inv[loc_id]);
          real_size++;
        }
      }
      owned_map.indices().push_back(real_size + owned_map.indices().back());
    }
    return owned_map;
  } else {
    return m_sparsity_pattern;
  }
}

template <typename MeshType>
void DofHandler<MeshType>::finalize() {
  if constexpr (MeshType::parallel()) {
    // the parallel renumbering maintains the local numeration of rows
    if (m_has_renumbering) {
      for (auto& col : m_sparsity_pattern.data()) {
        col = m_old_to_new_numbering[col];
      }
    } else {
      for (auto& col : m_sparsity_pattern.data()) {
        col = m_local_to_global_dof[col];
      }
    }
  } else {
    if (m_has_renumbering) {
      m_sparsity_pattern = m_sparsity_pattern.permute(
          m_old_to_new_numbering, m_new_to_old_numbering);
    }
  }

  // apply the cell-to-celldof mapping (to account for basis function numbering
  // in non-discontinous elements)
  assert(m_cell_to_cell_dof.size() == m_cell_to_dof.size());
  std::vector<index_t> tmp_buffer;
  for (index_t cell_id = 0; cell_id < m_cell_to_dof.size(); ++cell_id) {
    assert(m_cell_to_dof[cell_id].size() == m_cell_to_cell_dof[cell_id].size());
    const auto row_size = m_cell_to_dof[cell_id].size();
    if (tmp_buffer.size() < static_cast<std::size_t>(row_size)) {
      tmp_buffer.resize(row_size);
    }
    for (index_t i = 0; i < row_size; ++i) {
      tmp_buffer[m_cell_to_cell_dof[cell_id][i]] = m_cell_to_dof[cell_id][i];
    }
    std::copy(
        tmp_buffer.begin(), tmp_buffer.begin() + row_size,
        m_cell_to_dof[cell_id].begin());
  }

  // apply the local to global to cell-to-dof
  if (m_has_renumbering) {
    for (auto& loc_dof : m_cell_to_dof.data()) {
      loc_dof = m_old_to_new_numbering[loc_dof];
    }
  } else {
    if constexpr (MeshType::parallel()) {
      for (auto& loc_dof : m_cell_to_dof.data()) {
        loc_dof = m_local_to_global_dof[loc_dof];
      }
    }
  }

  buildGhostDofs();
}

template <typename MeshType>
void DofHandler<MeshType>::buildGhostDofs() {
  m_ghost_dofs.clear();
  m_ghost_dof_to_local.clear();
  if constexpr (MeshType::parallel()) {
    const auto n_owned = m_mesh.nLocEntity(MeshType::self_dim);
    const auto n_ghost = m_mesh.nGhostEntity(MeshType::self_dim);
    // A dof on a ghost cell can, at a shared partition boundary, also be
    // one of this rank's *owned* dofs (renumberMpiSubdomainWise() assigns
    // such shared dofs to a single canonical owner, which may be this
    // rank). Exclude those: they are already directly readable via the
    // owned range, listing them as ghosts too would be redundant.
    const auto lo = static_cast<index_t>(m_all_dof_offset[mpi::rank()]);
    const auto hi = static_cast<index_t>(m_all_dof_offset[mpi::rank() + 1]);
    boost::unordered_flat_set<index_t> seen;
    for (index_t cell_id = n_owned; cell_id < n_owned + n_ghost; ++cell_id) {
      for (const auto dof_id : m_cell_to_dof[cell_id]) {
        if (dof_id >= lo && dof_id < hi) {
          continue;
        }
        if (seen.insert(dof_id).second) {
          m_ghost_dof_to_local.emplace(
              dof_id, static_cast<index_t>(m_ghost_dofs.size()));
          m_ghost_dofs.push_back(dof_id);
        }
      }
    }
  }
}

template <typename MeshType>
auto DofHandler<MeshType>::gatherSparsityPatternRank0() const {
  using SpPatternType = datastructure::CrsMap<index_t, index_t>;
  using LocToNewMap = std::vector<index_t>;
  // recv from ranks the sp-pattern and the loc-to-new
  std::vector<SpPatternType> sp_patterns(mpi::size());
  std::vector<LocToNewMap> loc_to_new_maps(mpi::size());
  std::vector<std::vector<index_t>> all_owned_dofs(mpi::size());
  const auto& map =
      m_has_renumbering ? m_old_to_new_numbering : m_local_to_global_dof;
  if (mpi::root()) {
    sp_patterns[0] = m_sparsity_pattern;
    loc_to_new_maps[0] = map;
    all_owned_dofs[0] = m_owned_cells_dofs;
    for (int p = 1; p < mpi::size(); ++p) {
      mpi::recv(sp_patterns[p], p);
      mpi::recv(loc_to_new_maps[p], p);
      mpi::recv(all_owned_dofs[p], p);
    }
  } else {
    mpi::send(m_sparsity_pattern, 0);
    mpi::send(map, 0);
    mpi::send(m_owned_cells_dofs, 0);
  }

  // for each proc; for each row; if empty -> add; else -> check eq;
  datastructure::CrsMapUncompressed<index_t, 128> global_sp_pattern;
  if (mpi::root()) {
    for (int p = 0; p < mpi::size(); ++p) {
      for (index_t loc_dof_id = 0; loc_dof_id < sp_patterns[p].size();
           ++loc_dof_id) {
        const auto glob_dof_id = loc_to_new_maps[p][loc_dof_id];
        auto& glob_row = global_sp_pattern.getRow(glob_dof_id);
        const auto loc_row = sp_patterns[p][loc_dof_id];
        std::sort(loc_row.begin(), loc_row.end());

        // the sparsity pattern computed is complete (correct) only
        // if the dof belongs to a cell the proc owns.
        if (std::find(
                all_owned_dofs[p].begin(), all_owned_dofs[p].end(),
                loc_dof_id) != all_owned_dofs[p].end()) {
          if (glob_row.size()) {
            assert(glob_row.size() == static_cast<std::size_t>(loc_row.size()));
            assert(
                std::equal(glob_row.begin(), glob_row.end(), loc_row.begin()));
          } else {
            glob_row.assign(loc_row.begin(), loc_row.end());
          }
        }
      }
    }
  }
  return global_sp_pattern.template compress<index_t>();
}

}  // namespace dofs

}  // namespace vulpes

#endif  // VULPES_DOFS_DOF_HANDLER_HPP_
