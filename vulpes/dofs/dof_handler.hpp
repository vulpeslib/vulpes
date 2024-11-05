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

#ifndef VULPES_DOFS_DOF_HANDLER_HPP_
#define VULPES_DOFS_DOF_HANDLER_HPP_

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/sparsity_pattern.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {

namespace dofs {

template <typename MeshType>
class DofHandler {
 public:
  using index_t = typename MeshType::index_t;
  DofHandler(const MeshType &mesh) : m_mesh(mesh) {}

  template <std::size_t Dim, typename FloatType, typename FeSpace>
  void distributeDofs(const fe::FeSpaceBase<Dim, FloatType, FeSpace> &fe_space);

  std::size_t ndofs() const { return m_dof_to_cell.size(); }
  const SparsityPattern &getSparsityPattern() const {
    return m_sparsity_pattern;
  }

 protected:
  void computeSparsityPattern() {
    // nnz = np.empty(len(dofs))
    // for dof in dofs:
    //   for cell in dof2cell[dof]:
    //     nnz[dof] += len(cell2dof[cell]) # upper bound, shared dofs counted
    //     multiple times for cell2 at distance most x from cell:
    //       nnz[dof] += len(cell2dof[cell2])  # for dg maybe this is right?
  }

  const MeshType &m_mesh;
  datastructure::CrsMap<index_t, index_t> m_dof_to_cell;
  datastructure::CrsMap<index_t, index_t> m_cell_to_dof;

  SparsityPattern m_sparsity_pattern;
};

template <typename MeshType>
template <std::size_t Dim, typename FloatType, typename FeSpace>
void DofHandler<MeshType>::distributeDofs(
    const fe::FeSpaceBase<Dim, FloatType, FeSpace> &fe_space) {
  datastructure::CrsMapUncompressed<index_t, 2> dof_to_cell;
  static_assert(FeSpace::dim == MeshType::self_dim);
  std::size_t curr_dof_id = 0;

  Profiler::start("vertex-loop");
  // Loop on vertices
  {
    const auto n_dofs_per_vtx = fe_space.getNumDofsForSubdimEntity(0);
    if (n_dofs_per_vtx > 0) {
      const auto n_vertexes = m_mesh.getVertexes().size();
      dof_to_cell.resize(n_vertexes * n_dofs_per_vtx);
      for (std::size_t vtx_id = 0; vtx_id < n_vertexes; ++vtx_id) {
        // Loop on each dof associated to the vertex
        for (std::size_t j = 0; j < n_dofs_per_vtx; ++j) {
          // Loop on each cell to which this entity belongs to
          for (const auto cell_id : m_mesh.getVtxToCellMap()[vtx_id]) {
            // TODO: add info on the local id
            dof_to_cell[curr_dof_id].push_back(cell_id);
          }
          curr_dof_id++;
        }
      }
    }
  }
  Profiler::stop("vertex-loop");

  Profiler::start("edge-loop");
  // Loop on edges (in 3d)
  if constexpr (MeshType::self_dim > 2) {
    const auto n_dofs_per_edge = fe_space.getNumDofsForSubdimEntity(1);
    if (n_dofs_per_edge > 0) {
      const auto n_edges = m_mesh.getEdgeToCellMap().size();
      dof_to_cell.resize(curr_dof_id + n_edges * n_dofs_per_edge);
      for (index_t edge_id = 0; edge_id < n_edges; ++edge_id) {
        // Loop on each dof associated to the edge
        for (std::size_t j = 0; j < n_dofs_per_edge; ++j) {
          // Loop on each cell to which this entity belongs to
          for (const auto cell_id : m_mesh.getEdgeToCellMap()[edge_id]) {
            // TODO: add info on the local id
            dof_to_cell[curr_dof_id].push_back(cell_id);
          }
          curr_dof_id++;
        }
      }
    }
  }
  Profiler::stop("edge-loop");
  Profiler::start("face-loop");

  // Loop on facets (edges in 2d, faces in 3d)
  if constexpr (MeshType::self_dim > 1) {
    const auto n_dofs_per_facet =
        fe_space.getNumDofsForSubdimEntity(FeSpace::dim - 1);
    if (n_dofs_per_facet > 0) {
      const auto n_facets = m_mesh.getFacetToCellMap().size();
      dof_to_cell.resize(curr_dof_id + n_facets * n_dofs_per_facet);
      for (std::size_t facet_id = 0; facet_id < n_facets; ++facet_id) {
        // Loop on each dof associated to the vertex
        for (std::size_t j = 0; j < n_dofs_per_facet; ++j) {
          // Loop on each cell to which this entity belongs to
          for (const auto cell_id : m_mesh.getFacetToCellMap()[facet_id]) {
            // TODO: add info on the local id
            if (cell_id != static_cast<decltype(cell_id)>(-1)) {
              dof_to_cell[curr_dof_id].push_back(cell_id);
            }
          }
          curr_dof_id++;
        }
      }
    }
  }
  Profiler::stop("face-loop");
  Profiler::start("cell-loop");
  // Loop on cells
  {
    const auto n_dofs_per_cell =
        fe_space.getNumDofsForSubdimEntity(FeSpace::dim);
    if (n_dofs_per_cell > 0) {
      const auto n_cells = m_mesh.numCells();
      dof_to_cell.resize(curr_dof_id + n_cells * n_dofs_per_cell);
      for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
        for (std::size_t j = 0; j < n_dofs_per_cell; ++j) {
          // TODO: add info on the local id
          dof_to_cell[curr_dof_id++].push_back(cell_id);
        }
      }
    }
  }

  if (curr_dof_id != dof_to_cell.size()) {
    dof_to_cell.resize(curr_dof_id);
  }
  Profiler::stop("cell-loop");
  Profiler::start("inversion-loop");

  constexpr std::size_t static_buffer_size = vmath::upow(7, FeSpace::dim);
  datastructure::CrsMapUncompressed<index_t, static_buffer_size> cell_to_dof;
  cell_to_dof.resize(m_mesh.numCells());
  for (std::size_t dof_id = 0; dof_id < dof_to_cell.size(); ++dof_id) {
    for (const auto cell_id : dof_to_cell[dof_id]) {
      cell_to_dof[cell_id].push_back(dof_id);
    }
  }
  Profiler::stop("inversion-loop");
  Profiler::start("compress");
  m_dof_to_cell = dof_to_cell.template compress<index_t>();
  m_cell_to_dof = cell_to_dof.template compress<index_t>();
  Profiler::stop("compress");

  computeSparsityPattern();
}

}  // namespace dofs

}  // namespace vulpes

#endif  // VULPES_DOFS_DOF_HANDLER_HPP_