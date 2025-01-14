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

#ifndef VULPES_GEOMETRY_PARALLEL_MESH_HPP_
#define VULPES_GEOMETRY_PARALLEL_MESH_HPP_

#include <parmetis.h>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

template <typename Mesh>
class ParallelMesh : public Mesh {
 public:
  using index_t = typename Mesh::index_t;
  using SetType = boost::unordered_flat_set<index_t>;
  using GlobalToLocalMap = boost::unordered_flat_map<index_t, index_t>;

  inline static constexpr auto self_dim = Mesh::self_dim;

  ParallelMesh() : Mesh() {}

  void initFromRank0(std::unique_ptr<Mesh> rank0_mesh) {
    m_rank0_mesh = std::move(rank0_mesh);
    buildGlobalEntitySize();
    std::cout << "partitionWithParmetis" << std::endl;
    std::vector<::idx_t> partition_parmetis = partitionWithParmetis();
    std::vector<index_t> partition;
    if constexpr (std::is_same_v<index_t, ::idx_t>) {
      partition = std::move(partition_parmetis);
    } else {
      partition.assign(partition_parmetis.begin(), partition_parmetis.end());
    }
    std::cout << "buildGhostCells" << std::endl;
    buildGhostCells(partition);
    std::cout << "buildLocalCellToEntityMaps" << std::endl;
    buildLocalCellToEntityMaps();
    std::cout << "buildLocalRenumbering" << std::endl;
    buildLocalRenumbering();
    std::cout << "buildLocalEntityToCellMaps" << std::endl;
    buildLocalEntityToCellMaps();
  }

  constexpr index_t nLocEntity(std::size_t dim) const {
    // TODO: test this works as intended
    return static_cast<const Mesh*>(this)->nEntity(dim);
  }

  constexpr index_t nEntity(std::size_t dim) const {
    assert(dim < m_global_entity_size.size());
    return m_global_entity_size[dim];
  }

  constexpr static inline bool parallel() { return true; }

  constexpr const auto& localToGlobal(std::size_t d) const {
    return m_local_numbering[d];
  }
  constexpr const auto& globalToLocal(std::size_t d) const {
    return m_global_numbering[d];
  }
  const index_t numOwnCells() const { return m_own_cell_size; }

 protected:
  std::vector<::idx_t> partitionWithParmetis();
  void buildGhostCells(std::vector<index_t>& part);
  void buildLocalCellToEntityMaps();
  void buildLocalRenumbering();
  void buildLocalEntityToCellMaps();
  void removeNotOwnedFromLocalEntityToCellMaps();
  void buildGlobalEntitySize();
  std::unique_ptr<Mesh> m_rank0_mesh;

  // global number of vertices, edges, faces, cells
  // TODO: fill this
  std::array<index_t, Mesh::self_dim + 1> m_global_entity_size;

  // local to global numbering
  std::array<std::vector<index_t>, Mesh::self_dim + 1> m_local_numbering;
  // global to local numbering
  std::array<GlobalToLocalMap, Mesh::self_dim + 1> m_global_numbering;

  // number of cell owned by this process
  index_t m_own_cell_size;
  // number of ghost cells owned by this process
  // they are the last ones in the local numbering
  index_t m_ghost_cell_size;
  // number of edge cuts ParMetis makes
  ::idx_t m_edgecut;
  //
  index_t m_num_global_cells;

  // global mesh patitioning, only rank 0 knows it
  std::vector<std::vector<index_t>> m_all_own_and_ghost_cell_id;
  std::vector<index_t> m_all_own_size;
  std::vector<index_t> m_all_ghost_size;
};

template <typename Mesh>
std::vector<::idx_t> ParallelMesh<Mesh>::partitionWithParmetis() {
  const auto rank = mpi::rank();
  const auto size = mpi::size();
  // how many vertices on each proc
  std::vector<::idx_t> vtxdist(size + 1);
  // crs map in Metis format
  std::vector<::idx_t> xadj;
  std::vector<::idx_t> adjncy;

  if (rank == 0) {
    const auto& dual = m_rank0_mesh->getDualMap();

    // how many vertices on each proc
    vtxdist[0] = 0;
    for (int i = 0; i < size; ++i) {
      vtxdist[i + 1] =
          vtxdist[i] + dual.size() / size + (i < (dual.size() % size));
    }
    assert(vtxdist.back() == dual.size());

    // build local crs map for others
    for (int p = 1; p < size; ++p) {
      std::cout << "build local crs map for others" << p << std::endl;
      xadj.resize(vtxdist[p + 1] - vtxdist[p] + 1);
      const std::size_t adjncy_size =
          dual.indices()[vtxdist[p + 1]] - dual.indices()[vtxdist[p]];
      const auto offset = dual.indices()[vtxdist[p]];
      for (std::size_t j = 0; j < xadj.size(); ++j) {
        xadj[j] = dual.indices()[j + vtxdist[p]] - offset;
      }
      mpi::send(xadj, p);
      mpi::send(adjncy_size, p);
      mpi::send(&dual.data()[offset], adjncy_size, p);
    }

    // build local crs map for self
    xadj.assign(
        dual.indices().begin(), dual.indices().begin() + vtxdist[1] + 1);
    adjncy.assign(
        dual.data().begin(), dual.data().begin() + dual.indices()[vtxdist[1]]);
  } else {
    mpi::recv(xadj, 0);
    adjncy.resize(mpi::recv<std::size_t>(0));
    mpi::recv(adjncy.data(), adjncy.size(), 0);
  }
  mpi::bcast(vtxdist, 0);

  // ParMETIS parameters
  idx_t ncon = 1;
  idx_t wgtflag = 0;
  idx_t numflag = 0;
  idx_t nparts = size;
  real_t ubvec = 1.05;
  const idx_t random_seed = 0;
  idx_t options[3] = {1, 0, random_seed};
  std::vector<real_t> tpwgts(nparts);
  for (int i = 0; i < size; ++i) {
    tpwgts[i] = 1. / nparts;
  }

  // result buffer
  std::vector<idx_t> part(vtxdist[rank + 1] - vtxdist[rank]);

  std::cout << "Partition the graph;" << std::endl;
  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  ParMETIS_V3_PartKway(
      vtxdist.data(), xadj.data(), adjncy.data(), nullptr, nullptr, &wgtflag,
      &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &m_edgecut,
      part.data(), &comm);
  return part;
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildGhostCells(std::vector<index_t>& part) {
  const auto size = mpi::size();
  m_all_own_and_ghost_cell_id.resize(size);
  m_all_own_size.resize(size);
  m_all_ghost_size.resize(size);
  // send partitions to root and compute ghost
  const auto& dual = m_rank0_mesh->getDualMap();
  std::vector<index_t> all_parts;

  // reconstruct partitioning and send dual map owning slice
  if (mpi::root()) {
    std::cout << "Partitioning completed. Edge cuts: " << m_edgecut
              << std::endl;
    std::cout << "rank 0 | part: " << part << std::endl;
    all_parts = part;
    for (int p = 1; p < size; ++p) {
      mpi::recv(part, p);
      std::cout << "rank " << p << " | part: " << part << std::endl;
      all_parts.insert(all_parts.end(), part.begin(), part.end());
    }

    for (std::size_t cell_id = 0; cell_id < all_parts.size(); ++cell_id) {
      m_all_own_and_ghost_cell_id[all_parts[cell_id]].push_back(cell_id);
    }

    for (int p = 0; p < size; ++p) {
      m_all_own_size[p] = m_all_own_and_ghost_cell_id[p].size();
    }
    m_own_cell_size = m_all_own_size[0];

    // send dual map of owned cells
    for (int p = 1; p < size; ++p) {
      mpi::send(m_all_own_and_ghost_cell_id[p], p);
      mpi::send(dual.slice(m_all_own_and_ghost_cell_id[p]), p);
    }
    this->getDualMap() = dual.slice(m_all_own_and_ghost_cell_id[0]);
  } else {
    mpi::send(part, 0);
    mpi::recv(m_local_numbering[self_dim], 0);
    mpi::recv(this->getDualMap(), 0);
  }

  // build ghost cells
  SetType ghost_cell_set(size);
  for (index_t loc_cid = 0; loc_cid < this->getDualMap().size(); ++loc_cid) {
    for (auto glob_neigh_id : this->getDualMap()[loc_cid]) {
      auto it = std::lower_bound(
          m_local_numbering[self_dim].begin(),
          m_local_numbering[self_dim].end(), glob_neigh_id);
      if ((it == m_local_numbering[self_dim].end()) || (*it != glob_neigh_id)) {
        ghost_cell_set.insert(glob_neigh_id);
      }
    }
  }
  m_own_cell_size = m_local_numbering[self_dim].size();
  m_ghost_cell_size = ghost_cell_set.size();
  m_local_numbering[self_dim].insert(
      m_local_numbering[self_dim].end(), ghost_cell_set.begin(),
      ghost_cell_set.end());

  // collect ghost cells in root
  if (mpi::root()) {
    // recive ghost from procs
    m_all_own_and_ghost_cell_id[0] = m_local_numbering[self_dim];
    m_all_ghost_size[0] =
        m_all_own_and_ghost_cell_id[0].size() - m_all_own_size[0];
    for (int p = 1; p < size; ++p) {
      m_all_ghost_size[p] = mpi::recv<index_t>(p);
      m_all_own_and_ghost_cell_id[p].resize(
          m_all_own_and_ghost_cell_id[p].size() + m_all_ghost_size[p]);
      mpi::recv(
          &m_all_own_and_ghost_cell_id[p][m_all_own_size[p]],
          m_all_ghost_size[p], p);
    }
  } else {
    mpi::send(m_ghost_cell_size, 0);
    mpi::send(
        &m_local_numbering[self_dim][m_own_cell_size], m_ghost_cell_size, 0,
        MPI_COMM_WORLD);
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildLocalCellToEntityMaps() {
  const auto size = mpi::size();
  // build and send local maps
  if (mpi::root()) {
    for (int p = 1; p < size; ++p) {
      mpi::send(
          m_rank0_mesh->getDualMap().slice(m_all_own_and_ghost_cell_id[p]), p);
      const auto cell_to_vtx_loc =
          m_rank0_mesh->getCellToVtxMap().slice(m_all_own_and_ghost_cell_id[p]);
      mpi::send(cell_to_vtx_loc, p);
      const auto cell_to_facet_loc = m_rank0_mesh->getCellToFacetMap().slice(
          m_all_own_and_ghost_cell_id[p]);
      mpi::send(cell_to_facet_loc, p);
      if constexpr (self_dim == 3) {
        const auto cell_to_edge_loc = m_rank0_mesh->getCellToEdgeMap().slice(
            m_all_own_and_ghost_cell_id[p]);
        mpi::send(cell_to_edge_loc, p);
      }
    }
    // build for self
    this->getDualMap() =
        m_rank0_mesh->getDualMap().slice(m_all_own_and_ghost_cell_id[0]);
    this->getCellToVtxMap() =
        m_rank0_mesh->getCellToVtxMap().slice(m_all_own_and_ghost_cell_id[0]);
    this->getCellToFacetMap() =
        m_rank0_mesh->getCellToFacetMap().slice(m_all_own_and_ghost_cell_id[0]);
    if constexpr (self_dim == 3) {
      this->getCellToEdgeMap() = m_rank0_mesh->getCellToEdgeMap().slice(
          m_all_own_and_ghost_cell_id[0]);
    }
  } else {
    mpi::recv(this->getDualMap(), 0);
    mpi::recv(this->getCellToVtxMap(), 0);
    mpi::recv(this->getCellToFacetMap(), 0);
    if constexpr (self_dim == 3) {
      mpi::recv(this->getCellToEdgeMap(), 0);
    }
  }
  // Remove from dual map connection to cells that do not belong to the proc
  // or are ghost cells
  // The first `m_own_cell_size` are safe, since they point at most to ghost
  // cells, we need to check only to the last `m_ghost_cell_size`
  std::vector<bool> owned_table(m_num_global_cells, false);
  for (const auto global_cell_id : m_local_numbering[self_dim]) {
    owned_table[global_cell_id] = true;
  }
  assert(this->getDualMap().size() == m_ghost_cell_size + m_own_cell_size);
  const auto n_cells = this->getDualMap().size();
  for (index_t cell_id = m_own_cell_size; cell_id < n_cells; ++cell_id) {
    for (auto& neigh_cell_id : this->getDualMap()[cell_id]) {
      const index_t own_this_cell = owned_table[neigh_cell_id];
      neigh_cell_id =
          own_this_cell * neigh_cell_id + (1 - own_this_cell) * (-1);
    }
  }
  this->getDualMap().remove(-1);
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildLocalRenumbering() {
  // build local to global as set
  SetType vtx_idxs;
  SetType facet_idxs;
  SetType edge_idxs;

  const auto n_owned_and_ghost = m_local_numbering[self_dim].size();
  for (std::size_t cell_id = 0; cell_id < n_owned_and_ghost; ++cell_id) {
    for (const auto vtx_id : this->getCellToVtxMap()[cell_id]) {
      vtx_idxs.insert(vtx_id);
    }
    for (const auto facet_id : this->getCellToFacetMap()[cell_id]) {
      facet_idxs.insert(facet_id);
    }
    if constexpr (self_dim == 3) {
      for (const auto edge_id : this->getCellToEdgeMap()[cell_id]) {
        edge_idxs.insert(edge_id);
      }
    }
  }
  // build local to global as vector
  m_local_numbering[0].assign(vtx_idxs.begin(), vtx_idxs.end());
  m_local_numbering[self_dim - 1].assign(facet_idxs.begin(), facet_idxs.end());
  if constexpr (self_dim == 3) {
    m_local_numbering[self_dim - 2].assign(edge_idxs.begin(), edge_idxs.end());
  }

  // build global to local
  for (std::size_t d = 0; d < self_dim + 1; ++d) {
    const auto& local_map = m_local_numbering[d];
    for (std::size_t i = 0; i < local_map.size(); ++i) {
      m_global_numbering[d][local_map[i]] = i;
    }
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildLocalEntityToCellMaps() {
  const auto size = mpi::size();
  // build local maps in root and distribute them
  if (mpi::root()) {
    {
      std::array<std::vector<index_t>, self_dim> local_numbering;
      for (int p = 1; p < size; ++p) {
        // recv local to global numbering
        for (std::size_t d = 0; d < self_dim; ++d) {
          mpi::recv(local_numbering[d], p);
        }

        // build and send vtxs and local maps (F2C F2V V2C [E2C])
        const auto vtx_loc =
            vutils::slice(m_rank0_mesh->getVertexes(), local_numbering[0]);
        mpi::send(vtx_loc, p);
        const auto facet_to_cell_loc = vutils::slice(
            m_rank0_mesh->getFacetToCellMap(), local_numbering[self_dim - 1]);
        mpi::send(facet_to_cell_loc, p);
        const auto facet_to_vtx_loc = m_rank0_mesh->getFacetToVtxMap().slice(
            local_numbering[self_dim - 1]);
        mpi::send(facet_to_vtx_loc, p);
        mpi::send(m_rank0_mesh->getVtxToCellMap().slice(local_numbering[0]), p);
        if constexpr (self_dim == 3) {
          const auto edge_to_cell_loc = m_rank0_mesh->getEdgeToCellMap().slice(
              local_numbering[self_dim - 2]);
          mpi::send(edge_to_cell_loc, p);
        }
      }
    }
    // build for self
    this->getVertexes() =
        vutils::slice(m_rank0_mesh->getVertexes(), m_local_numbering[0]);
    this->getFacetToCellMap() = vutils::slice(
        m_rank0_mesh->getFacetToCellMap(), m_local_numbering[self_dim - 1]);
    this->getFacetToVtxMap() =
        m_rank0_mesh->getFacetToVtxMap().slice(m_local_numbering[self_dim - 1]);
    this->getVtxToCellMap() =
        m_rank0_mesh->getVtxToCellMap().slice(m_local_numbering[0]);
    if constexpr (self_dim == 3) {
      this->getEdgeToCellMap() = m_rank0_mesh->getEdgeToCellMap().slice(
          m_local_numbering[self_dim - 2]);
    }
  } else {
    // send local numbering to root
    for (std::size_t d = 0; d < self_dim; ++d) {
      mpi::send(m_local_numbering[d], 0);
    }
    // recv vertexes and local maps (F2C F2V V2C [E2C])
    mpi::recv(this->getVertexes(), 0);
    mpi::recv(this->getFacetToCellMap(), 0);
    mpi::recv(this->getFacetToVtxMap(), 0);
    mpi::recv(this->getVtxToCellMap(), 0);
    if constexpr (self_dim == 3) {
      mpi::recv(this->getEdgeToCellMap(), 0);
    }
  }
  removeNotOwnedFromLocalEntityToCellMaps();
}

template <typename Mesh>
void ParallelMesh<Mesh>::removeNotOwnedFromLocalEntityToCellMaps() {
  if (mpi::root()) {
    m_num_global_cells = m_rank0_mesh->nEntity(self_dim);
  }
  mpi::bcast(m_num_global_cells, 0);
  // in the maps we may have references to cells that do not belong to
  // the proc that owns that map.
  // `owned_table` has size of # of global cells, which scales badly
  // (linear with the number of proc). However this should not be a
  // large issue since it is a temporary object that is allocated
  // in a staggered way by the processors, since they enter in this
  // function just after rank 0 has finished computing the local map
  std::vector<bool> owned_table(m_num_global_cells, false);
  for (const auto global_cell_id : m_local_numbering[self_dim]) {
    owned_table[global_cell_id] = true;
  }
  // F2C
  const auto n_loc_faces = this->getFacetToCellMap().size();
  for (std::size_t loc_face_id = 0; loc_face_id < n_loc_faces; ++loc_face_id) {
    for (auto& glob_cell_id : this->getFacetToCellMap()[loc_face_id]) {
      if (glob_cell_id == -1) {
        continue;
      }
      if (!owned_table[glob_cell_id]) {
        glob_cell_id = -1;
      }
    }
  }
  // V2C
  for (auto& glob_cell_id : this->getVtxToCellMap().data()) {
    if (!owned_table[glob_cell_id]) {
      glob_cell_id = -1;
    }
  }
  this->getVtxToCellMap().remove(-1);
  // E2C
  if constexpr (self_dim == 3) {
    for (auto& glob_cell_id : this->getEdgeToCellMap().data()) {
      if (!owned_table[glob_cell_id]) {
        glob_cell_id = -1;
      }
    }
    this->getEdgeToCellMap().remove(-1);
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildGlobalEntitySize() {
  if (mpi::root()) {
    for (std::size_t d = 0; d < self_dim + 1; ++d) {
      m_global_entity_size[d] = m_rank0_mesh->nEntity(d);
    }
  }
  mpi::bcast(m_global_entity_size.data(), m_global_entity_size.size(), 0);
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_PARALLEL_MESH_HPP_
