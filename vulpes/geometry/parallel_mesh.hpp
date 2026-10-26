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

#ifndef VULPES_GEOMETRY_PARALLEL_MESH_HPP_
#define VULPES_GEOMETRY_PARALLEL_MESH_HPP_

#include <parmetis.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "vulpes/dofs/numbering.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief This class wraps a serial mesh class and adds attributes and methods
 * for parallelization.
 *
 * It enables a mesh, initially created and owned by a single process (rank 0),
 * to be distributed among multiple processes for parallel computation. The
 * parallelization process involves partitioning the mesh and creating local
 * copies for each process, including "ghost" cells that are adjacent to the
 * owned cells but belong to other processes.
 *
 * Key features:
 * - A mesh can be built entirely on a single process (rank 0) and then
 * parallelized.
 * - The mesh partitions the entity and keeps a local-to-global and
 * global-to-local maps for each entity
 * - The mesh's entity maps (e.g., cell-to-vertex, facet-to-cell) are stored as
 * local-to-local maps. This are the "default" maps.
 * - Entity mappings are also available as local-to-global. These are stored as
 * copies, do not require to pass by the entity mappings. Are available with
 * methods called "Global".
 * - Mesh tags attached to vertices and cells are distributed in local
 * numbering, including owned and ghost entities. Tags attached to
 * intermediate-dimensional entities (edges/facets) are currently not
 * distributed.
 */
template <typename Mesh>
class ParallelMesh : public Mesh {
 public:
  /**
   * @brief Alias for the index type of the base mesh class.
   */
  using index_t = typename Mesh::index_t;
  /**
   * @brief Alias for an unordered set of indices, optimized for performance.
   */
  using SetType = boost::unordered_flat_set<index_t>;
  /**
   * @brief Alias for an unordered map from global indices to local indices.
   */
  using GlobalToLocalMap = boost::unordered_flat_map<index_t, index_t>;

  /**
   * @brief The dimension of the mesh (e.g., 2 for a 2D mesh, 3 for a 3D mesh).
   */
  inline static constexpr auto self_dim = Mesh::self_dim;

  /**
   * @brief A function object that generates a serial mesh.
   */
  using MeshGenerator = std::function<Mesh()>;

  /**
   * @brief Default constructor.
   */
  ParallelMesh() = default;

  /**
   * @brief Constructor that generates a mesh on rank 0 and then parallelizes
   * it.
   *
   * @param generator A function that returns a Mesh object. This function is
   * called only on rank 0.
   */
  explicit ParallelMesh(const MeshGenerator& generator) : Mesh() {
    std::unique_ptr<Mesh> mesh_ptr;
    if (mpi::root()) {
      mesh_ptr = std::make_unique<Mesh>(generator());
    }
    initFromRank0(std::move(mesh_ptr));
  }

  /**
   * @brief Serializes the parallel mesh data.
   *
   * This method serializes the base mesh data and all the additional data
   * structures required for parallelization, such as the weak dual graph and
   * the various numbering maps.
   *
   * @tparam Archive The archive type (e.g., from Boost.Serialization).
   * @param ar The archive to serialize to or from.
   */
  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& static_cast<Mesh&>(*this);
    ar & m_weak_dual;
    ar & m_global_entity_size;
    ar & m_local_numbering;
    ar & m_global_numbering;
    ar & m_own_enty_size;
    ar & m_ghost_enty_size;
    ar & m_edgecut;
    ar & m_all_own_and_ghost_cell_id;
    ar & m_all_own_size;
    ar & m_all_ghost_size;
  }

  /**
   * @brief Compares two ParallelMesh objects for equality.
   *
   * @param lhs The left-hand side parallel mesh.
   * @param rhs The right-hand side parallel mesh.
   * @return True if the meshes and all their parallel data structures are
   * identical, false otherwise.
   */
  friend bool operator==(const ParallelMesh& lhs, const ParallelMesh& rhs) {
    return (static_cast<const Mesh&>(lhs) == static_cast<const Mesh&>(rhs)) &&
           (lhs.m_weak_dual == rhs.m_weak_dual) &&
           (lhs.m_global_entity_size == rhs.m_global_entity_size) &&
           (lhs.m_local_numbering == rhs.m_local_numbering) &&
           (lhs.m_global_numbering == rhs.m_global_numbering) &&
           (lhs.m_own_enty_size == rhs.m_own_enty_size) &&
           (lhs.m_ghost_enty_size == rhs.m_ghost_enty_size) &&
           (lhs.m_edgecut == rhs.m_edgecut) &&
           (lhs.m_all_own_and_ghost_cell_id ==
            rhs.m_all_own_and_ghost_cell_id) &&
           (lhs.m_all_own_size == rhs.m_all_own_size) &&
           (lhs.m_all_ghost_size == rhs.m_all_ghost_size);
  }

  /**
   * @brief Parallelizes a mesh that has already been built on rank 0.
   *
   * This is the core method for distributing the mesh. It takes a unique
   * pointer to a `Mesh` object (which is only valid on rank 0) and partitions
   * it using ParMETIS. It then distributes the partitioned data to all
   * processes, builds the ghost cells (which are neighbors of the owned cells
   * but belong to other processes), and constructs the local-to-global and
   * global-to-local maps for all entities (vertices, edges, faces, and cells).
   *
   * @param rank0_mesh A unique pointer to the mesh owned by rank 0. The
   * ownership is moved to this class.
   */
  void initFromRank0(std::unique_ptr<Mesh> rank0_mesh) {
    if (mpi::root()) {
      assert(mpi::size() < rank0_mesh->numCells());
    }
    std::cout << "Initializing parallel mesh" << std::endl;
    m_rank0_mesh = std::move(rank0_mesh);
    buildGlobalEntitySize();
    std::cout << "partitionWithParmetis" << std::endl;
    std::vector<SCOTCH_Num> partition_parmetis = partitionWithParmetis();
    std::vector<index_t> partition;
    if constexpr (std::is_same_v<index_t, SCOTCH_Num>) {
      partition = std::move(partition_parmetis);
    } else {
      partition.assign(partition_parmetis.begin(), partition_parmetis.end());
    }
    std::cout << "buildGhostCells" << std::endl;
    buildGhostCells(partition);
    std::cout << "buildLocalCellToEntityMaps" << std::endl;
    PROFILE_INTERVAL(buildLocalCellToEntityMaps());
    std::cout << "buildLocalRenumbering" << std::endl;
    PROFILE_INTERVAL(buildLocalRenumbering());
    std::cout << "buildLocalEntityToCellMaps" << std::endl;
    PROFILE_INTERVAL(buildLocalEntityToCellMaps());
    std::cout << "buildLocalToLocalMaps" << std::endl;
    PROFILE_INTERVAL(buildLocalToLocalMaps());
    distributePeriodicMetadata();
  }

  /**
   * @brief Number of geometric entities of a certain dim (see `enum Entity`)
   * owned by this proc
   */
  constexpr index_t nLocEntity(std::size_t dim) const {
    return m_own_enty_size[dim];
  }

  /**
   * @brief Number of cells owned by this proc
   */
  constexpr index_t nOwnedCells() const { return nLocEntity(self_dim); }

  /**
   * @brief Number of ghost geometric entities of a certain dim (see `enum
   * Entity`) for this proc
   */
  constexpr index_t nGhostEntity(std::size_t dim) const {
    return m_ghost_enty_size[dim];
  }

  /**
   * @brief Global number of geometric entities of a certain dim (see `enum
   * Entity`)
   */
  constexpr index_t nEntity(std::size_t dim) const {
    assert(dim < m_global_entity_size.size());
    return m_global_entity_size[dim];
  }

  /**
   * @brief Returns true if the mesh is parallel, which it is.
   */
  constexpr static inline bool parallel() { return true; }

  /**
   * @brief Local to global map for geometric entities of a certain dim
   */
  constexpr const auto& localToGlobal(std::size_t d) const {
    return m_local_numbering[d];
  }
  /**
   * @brief Global to local map for geometric entities of a certain dim
   */
  constexpr const auto& globalToLocal(std::size_t d) const {
    return m_global_numbering[d];
  }

  /**
   * @brief Returns a constant reference to the original mesh on rank 0, valid
   * only for root.
   *
   * @return A constant reference to the `m_rank0_mesh`.
   */
  const auto& getRank0Mesh() const { return *m_rank0_mesh; }

  const auto& getDualGlobalMap() const { return m_dual_graph_glob; }
  const auto& getCellToFacetGlobalMap() const { return m_cell_to_facet_glob; }
  const auto& getCellToVtxGlobalMap() const { return m_cell_to_vtx_glob; }
  const auto& getFacetToCellGlobalMap() const { return m_facet_to_cell_glob; }
  const auto& getFacetToVtxGlobalMap() const { return m_facet_to_vtx_glob; }
  const auto& getVtxToCellGlobalMap() const { return m_vtx_to_cell_glob; }
  const auto& getEdgeToVtxGlobalMap() const { return m_edge_to_vtx_glob; }
  const auto& getCellToEdgeGlobalMap() const { return m_cell_to_edge_glob; }
  const auto& getEdgeToCellGlobalMap() const { return m_edge_to_cell_glob; }

  /**
   * @brief A template function that returns the global entity-to-cell map for a
   * given dimension.
   *
   * @tparam req_dim The requested dimension (0 for vertex, 1 for edge, 2 for
   * face).
   * @return A constant reference to the corresponding global map.
   */
  template <std::size_t req_dim>
  constexpr auto& getEntityToCellGlobalMap() const {
    if constexpr (req_dim == 0) {
      return this->getVtxToCellGlobalMap();
    }
    if constexpr (self_dim == 2) {
      if constexpr (req_dim == 1) {
        return this->getFacetToCellGlobalMap();
      } else {
        std::cout << "ERROR getEntityToCellGlobalMap: " << req_dim << " "
                  << self_dim << std::endl;
        std::exit(-1);
      }
    } else if (self_dim == 3) {
      if constexpr (req_dim == 1) {
        return this->getEdgeToCellGlobalMap();
      } else if constexpr (req_dim == 2) {
        return this->getFacetToCellGlobalMap();
      } else {
        std::cout << "ERROR getEntityToCellGlobalMap: " << req_dim << " "
                  << self_dim << std::endl;
        std::exit(-1);
      }
    } else {
      std::cout << "ERROR getEntityToCellGlobalMap: " << req_dim << " "
                << self_dim << std::endl;
      std::exit(-1);
    }
  }

 protected:
  /**
   * @brief Partitions the mesh's dual graph using ParMETIS.
   *
   * This method uses the **ParMETIS** library to partition the **dual graph**
   * of the mesh, where each node represents a cell. It distributes the dual
   * graph data to all processes and calls `ParMETIS_V3_PartKway` to perform the
   * partitioning. Each process receives its portion of the partitioning result,
   * which indicates which cells it should own.
   *
   * @return A vector of `SCOTCH_Num` (ParMETIS's index type) containing the
   * partition assignments for the local cells.
   */
  std::vector<SCOTCH_Num> partitionWithParmetis();
  /**
   * @brief Builds the ghost cells for the mesh.
   *
   * It builds a "weak dual graph" (which includes cells that are connected by
   * at least one vertex, not just a face) to correctly identify all ghost cells
   * that might be needed for computations by each proc. It collects this
   * information on the root process.
   *
   * @param part A vector representing the cell partition for the current
   * process.
   */
  void buildGhostCells(std::vector<index_t>& part);
  /**
   * @brief Reconstructs the full mesh partitioning on rank 0 and scatters the
   * (strong) dual graph.
   *
   * Rank 0 collects the partition results from all other processes,
   * reconstructs the global partitioning, and reorders it to minimize
   * communication overhead. It then slices the global dual graph based on the
   * new partitioning and scatters the relevant parts to each process.
   *
   * @param part A vector of partition assignments for the local cells.
   */
  void reconstructPartitioningAndScatterDual(std::vector<index_t>& part);
  /**
   * @brief Determines ghost cells based on the weak dual graph.
   *
   * One of the steps of `buildGhostCells`. It iterates through the weak dual
   * graph to find neighboring cells that are not owned by the current process.
   * These non-owned neighbors are added to the list of ghost cells.
   */
  void buildGhostCellsFromWeakDual();
  /**
   * @brief Gathers ghost cell information on the root process.
   *
   * Each process sends its list of ghost cells to rank 0, which collects and
   * stores this global information.
   */
  void collectGhostCellsInRoot();
  /**
   * @brief Builds and distributes local cell-to-entity maps.
   *
   * This method creates local copies of the various cell-to-entity maps
   * (`CellToVtxMap`, `CellToFacetMap`, etc.). Rank 0 slices the global maps
   * based on the owned and ghost cells for each process and then sends these
   * local maps to the appropriate processes.
   */
  void buildLocalCellToEntityMaps();
  /**
   * @brief Establishes local-to-global and global-to-local numbering for all
   * entities.
   *
   * It assigns a **unique local index** to each vertex, edge, face, and cell
   * on the current process and maps it to its **global index**. This allows for
   * efficient lookups between local and global numbering schemes.
   */
  void buildLocalRenumbering();
  /**
   * @brief Initializes vertex and cell mesh tags.
   *
   * Broadcasts tag names and builds rank 0's local tags.
   * Must be called collectively by all ranks.
   */
  void initializeMeshTags();
  /**
   * @brief Builds and sends local mesh tags from rank 0 to another rank.
   *
   * @param vertex_numbering Local-to-global vertex numbering of the
   * destination.
   * @param destination Destination MPI rank.
   */
  void sendMeshTags(
      const std::vector<index_t>& vertex_numbering, int destination);
  /**
   * @brief Receives local vertex and cell tags from rank 0.
   */
  void receiveMeshTags();
  /**
   * @brief Builds and distributes local entity-to-cell maps.
   *
   * This method does the inverse of `buildLocalCellToEntityMaps`. It creates
   * and distributes local versions of maps like `VtxToCellMap`,
   * `FacetToCellMap`, etc.
   */
  void buildLocalEntityToCellMaps();
  /**
   * @brief Gathers and broadcasts the total number of global entities.
   *
   * This method has rank 0 determine the total number of vertices, edges,
   * faces, and cells in the global mesh and broadcasts this information to all
   * other processes.
   */
  void buildGlobalEntitySize();
  /**
   * @brief Builds the weak dual graph of the local mesh partition.
   *
   * A **weak dual graph** connects cells that share at least one vertex (unlike
   * a standard dual graph which connects cells that share a face). This is
   * needed to identify all potential ghost cells that might be required by a
   * process, even if they aren't directly adjacent along a face.
   */
  void buildWeakDual();
  /**
   * @brief Converts global entity numbering in the maps to local numbering.
   *
   * This method uses the `m_global_numbering` map to convert all global indices
   * within the local mesh's connectivity maps (e.g., `m_cell_to_vtx`) to their
   * corresponding local indices. This makes the maps consistent with the local
   * numbering scheme.
   */
  void buildLocalToLocalMaps();
  /**
   * @brief If the serial mesh had periodic topology, broadcasts the periodic
   * ghost-vertex metadata from rank 0 and rebuilds it with local vertex IDs so
   * that Cell2D::getCellVertexesPeriodic works correctly on every rank.
   */
  void distributePeriodicMetadata();
  /**
   * @brief Removes references to non-owned cells from the local entity-to-cell
   * maps.
   *
   * This method "cleans up" the local entity-to-cell maps by removing any
   * references to cells that are not part of the process's owned or ghost cell
   * set.
   */
  void removeNotOwnedFromLocalEntityToCellMaps();
  /**
   * @brief A unique pointer to the original mesh.
   *
   * This is only valid on rank 0 after the parallelization process has begun.
   */
  std::unique_ptr<Mesh> m_rank0_mesh;

  /**
   * @brief cell to cell mapping of cells that share at least a vertex
   */
  datastructure::CrsMap<index_t, index_t> m_weak_dual;

  /**
   * @brief global number of vertices, edges, faces, cells
   */
  std::array<index_t, Mesh::self_dim + 1> m_global_entity_size;

  /**
   * @brief local to global numbering of vertices, edges, faces, cells
   *
   * Contains also ghost cells
   */
  std::array<std::vector<index_t>, Mesh::self_dim + 1> m_local_numbering;
  /**
   * @brief global to local numbering of vertices, edges, faces, cells
   *
   * Contains also ghost cells
   */
  std::array<GlobalToLocalMap, Mesh::self_dim + 1> m_global_numbering;

  /**
   * @brief number of [vtxs, edge, facet, cell] owned by this process
   */
  std::array<index_t, Mesh::self_dim + 1> m_own_enty_size = {0};
  /**
   * @brief number of ghost [vtxs, edge, facet, cell] owned by this process,
   * they are the last ones in the local numbering
   */
  std::array<index_t, Mesh::self_dim + 1> m_ghost_enty_size = {0};

  /**
   * @brief number of edge cuts ParMetis makes
   */
  SCOTCH_Num m_edgecut = -1;

  /**
   * @brief global mesh partitioning, only rank 0 knows it
   *
   * In each vector the last `m_all_ghost_size` indices indicate the ghost
   * cells, the other indicate the owned cells
   */
  std::vector<std::vector<index_t>> m_all_own_and_ghost_cell_id;
  /**
   * @brief number of owned cells for each proc, only rank 0 knows it
   */
  std::vector<index_t> m_all_own_size;
  /**
   * @brief number of ghost cells for each proc, only rank 0 knows it
   */
  std::vector<index_t> m_all_ghost_size;

  typename Mesh::DualMap m_dual_graph_glob;
  typename Mesh::CellToFacetMap m_cell_to_facet_glob;
  typename Mesh::CellToVtxMap m_cell_to_vtx_glob;
  typename Mesh::FacetToCellMap m_facet_to_cell_glob;
  typename Mesh::FacetToVtxMap m_facet_to_vtx_glob;
  typename Mesh::VtxToCellMap m_vtx_to_cell_glob;
  typename Mesh::EdgeToVtxMap m_edge_to_vtx_glob;
  typename Mesh::CellToEdgeMap m_cell_to_edge_glob;
  typename Mesh::EdgeToCellMap m_edge_to_cell_glob;
};

template <typename Mesh>
std::vector<SCOTCH_Num> ParallelMesh<Mesh>::partitionWithParmetis() {
  using real_t = float;
  const auto rank = mpi::rank();
  const auto size = mpi::size();
  // how many vertices on each proc
  std::vector<SCOTCH_Num> vtxdist(size + 1);
  // crs map in Metis format
  std::vector<SCOTCH_Num> xadj;
  std::vector<SCOTCH_Num> adjncy;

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
    mpi::recv(adjncy.data(), static_cast<int32_t>(adjncy.size()), 0);
  }
  mpi::bcast(vtxdist, 0);

  // ParMETIS parameters
  SCOTCH_Num ncon = 1;
  SCOTCH_Num wgtflag = 0;
  SCOTCH_Num numflag = 0;
  SCOTCH_Num nparts = size;
  real_t ubvec = 1.05;
  const SCOTCH_Num random_seed = 0;
  SCOTCH_Num options[3] = {1, 0, random_seed};
  std::vector<real_t> tpwgts(nparts);
  for (int i = 0; i < size; ++i) {
    tpwgts[i] = 1. / static_cast<double>(nparts);
  }

  // result buffer
  std::vector<SCOTCH_Num> part(vtxdist[rank + 1] - vtxdist[rank]);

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
void ParallelMesh<Mesh>::reconstructPartitioningAndScatterDual(
    std::vector<index_t>& part) {
  const auto size = mpi::size();
  std::vector<index_t> all_parts;
  if (mpi::root()) {
    const auto& dual = m_rank0_mesh->getDualMap();
    std::cout << "Partitioning completed. Edge cuts: " << m_edgecut
              << std::endl;
    // std::cout << "rank 0 | part: " << part << std::endl;
    all_parts = part;
    for (int p = 1; p < size; ++p) {
      mpi::recv(part, p);
      // std::cout << "rank " << p << " | part: " << part << std::endl;
      all_parts.insert(all_parts.end(), part.begin(), part.end());
    }

    // we re-order the partition to minimize the bandwidth
    // of the processors block
    // In practice if two partitions are connected they should
    // belong also to procs that are close together
    Eigen::MatrixXi dense_proc_adj = Eigen::MatrixXi::Zero(size, size);
    for (index_t cell_id = 0; cell_id < dual.size(); ++cell_id) {
      const auto src_cell_proc = all_parts[cell_id];
      for (index_t neigh_cell_id : dual[cell_id]) {
        const auto dst_cell_proc = all_parts[neigh_cell_id];
        dense_proc_adj(src_cell_proc, dst_cell_proc) = 1;
      }
    }
    datastructure::CrsMapUncompressed<index_t> uncomp_proc_adj;
    uncomp_proc_adj.resize(size);
    for (Eigen::Index i = 0; i < dense_proc_adj.rows(); ++i) {
      for (Eigen::Index j = 0; j < dense_proc_adj.cols(); ++j) {
        if (dense_proc_adj(i, j)) {
          uncomp_proc_adj[i].push_back(j);
        }
      }
    }
    const auto proc_adj = uncomp_proc_adj.template compress<index_t>();
    const auto [perm, perm_inv] =
        dofs::computeReverseCuthillMckeeOrdering(proc_adj, false);
    for (std::size_t i = 0; i < all_parts.size(); ++i) {
      all_parts[i] = perm[all_parts[i]];
    }

    for (std::size_t cell_id = 0; cell_id < all_parts.size(); ++cell_id) {
      m_all_own_and_ghost_cell_id[all_parts[cell_id]].push_back(cell_id);
    }

    for (int p = 0; p < size; ++p) {
      m_all_own_size[p] = m_all_own_and_ghost_cell_id[p].size();
    }

    // send dual map of owned cells
    for (int p = 1; p < size; ++p) {
      mpi::send(m_all_own_and_ghost_cell_id[p], p);
      mpi::send(dual.slice(m_all_own_and_ghost_cell_id[p]), p);
    }
    m_local_numbering[self_dim] = m_all_own_and_ghost_cell_id[0];
    this->getDualMap() = dual.slice(m_all_own_and_ghost_cell_id[0]);
  } else {
    mpi::send(part, 0);
    mpi::recv(m_local_numbering[self_dim], 0);
    mpi::recv(this->getDualMap(), 0);
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildGhostCellsFromWeakDual() {
  const auto size = mpi::size();
  SetType ghost_cell_set(size);
  for (index_t loc_cid = 0; loc_cid < m_weak_dual.size(); ++loc_cid) {
    for (auto glob_neigh_id : m_weak_dual[loc_cid]) {
      auto it = std::lower_bound(
          m_local_numbering[self_dim].begin(),
          m_local_numbering[self_dim].end(), glob_neigh_id);
      if ((it == m_local_numbering[self_dim].end()) || (*it != glob_neigh_id)) {
        ghost_cell_set.insert(glob_neigh_id);
      }
    }
  }
  m_own_enty_size[self_dim] = m_local_numbering[self_dim].size();
  m_ghost_enty_size[self_dim] = ghost_cell_set.size();
  m_local_numbering[self_dim].insert(
      m_local_numbering[self_dim].end(), ghost_cell_set.begin(),
      ghost_cell_set.end());
}

template <typename Mesh>
void ParallelMesh<Mesh>::collectGhostCellsInRoot() {
  const auto size = mpi::size();
  if (mpi::root()) {
    // receive ghost from procs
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
    mpi::send(m_ghost_enty_size[self_dim], 0);
    mpi::send(
        &m_local_numbering[self_dim][m_own_enty_size[self_dim]],
        m_ghost_enty_size[self_dim], 0, MPI_COMM_WORLD);
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildGhostCells(std::vector<index_t>& part) {
  const auto size = mpi::size();
  m_all_own_and_ghost_cell_id.resize(size);
  m_all_own_size.resize(size);
  m_all_ghost_size.resize(size);
  // send partitions to root and compute ghost
  // reconstruct partitioning and send dual map owning slice
  PROFILE_INTERVAL(reconstructPartitioningAndScatterDual(part));

  // In the ghost cells we want also the weakly connected cells
  // that is the cells that share also only a vertex
  // Indeed, we need this information to compute the sparsity pattern
  PROFILE_INTERVAL(buildWeakDual());
  PROFILE_INTERVAL(buildGhostCellsFromWeakDual());
  PROFILE_INTERVAL(collectGhostCellsInRoot());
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
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildWeakDual() {
  const auto size = mpi::size();
  // scatter the cell to vtx map
  if (mpi::root()) {
    for (int p = 0; p < size; ++p) {
      const auto cell_to_vtx_loc =
          m_rank0_mesh->getCellToVtxMap().slice(m_all_own_and_ghost_cell_id[p]);
      if (p > 0) {
        mpi::send(cell_to_vtx_loc, p);
      } else {
        this->getCellToVtxMap() = cell_to_vtx_loc;
      }
    }
  } else {
    mpi::recv(this->getCellToVtxMap(), 0);
  }
  // find unique local vertices
  const auto& vtx_loc = this->getCellToVtxMap().data();
  SetType need_vtxs_set(vtx_loc.begin(), vtx_loc.end());
  std::vector<index_t> need_vtxs(need_vtxs_set.begin(), need_vtxs_set.end());
  // send to root the unique vertices and scatter the vtx to cell map
  if (mpi::root()) {
    std::vector<index_t> need_vtxs_tmp;
    for (int p = 1; p < size; ++p) {
      mpi::recv(need_vtxs_tmp, p);
      mpi::send(m_rank0_mesh->getVtxToCellMap().slice(need_vtxs_tmp), p);
    }
    this->getVtxToCellMap() = m_rank0_mesh->getVtxToCellMap().slice(need_vtxs);
  } else {
    mpi::send(need_vtxs, 0);
    mpi::recv(this->getVtxToCellMap(), 0);
  }
  // invert vtx mapping
  boost::unordered_flat_map<index_t, index_t> vtx_glob_to_loc;
  for (std::size_t i = 0; i < need_vtxs.size(); ++i) {
    vtx_glob_to_loc[need_vtxs[i]] = i;
  }
  // compute weak dual
  const auto n_loc_cell = this->getCellToVtxMap().size();
  datastructure::CrsMapUncompressed<index_t, 32> weak_dual_uncompressed;
  weak_dual_uncompressed.resize(n_loc_cell);
  for (index_t loc_cell_id = 0; loc_cell_id < n_loc_cell; ++loc_cell_id) {
    SetType weak_neigh;
    for (auto glob_vtx_id : this->getCellToVtxMap()[loc_cell_id]) {
      const auto loc_vtx_id = vtx_glob_to_loc[glob_vtx_id];
      for (auto glob_neigh_cell : this->getVtxToCellMap()[loc_vtx_id]) {
        weak_neigh.insert(glob_neigh_cell);
      }
    }
    weak_dual_uncompressed[loc_cell_id].assign(
        weak_neigh.begin(), weak_neigh.end());
  }
  m_weak_dual = weak_dual_uncompressed.template compress<index_t>();
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildLocalRenumbering() {
  SetType vtx_idxs, facet_idxs, edge_idxs;

  // compute the owning part
  const auto n_owned_cells = m_own_enty_size[self_dim];
  for (index_t cell_id = 0; cell_id < n_owned_cells; ++cell_id) {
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
  for (std::size_t d = 0; d < self_dim; ++d) {
    m_own_enty_size[d] = m_local_numbering[d].size();
  }
  // compute the non-owning part
  const auto n_ghost_cells = m_ghost_enty_size[self_dim];
  const auto n_total_cells = n_ghost_cells + n_owned_cells;
  for (index_t cell_id = n_owned_cells; cell_id < n_total_cells; ++cell_id) {
    for (const auto vtx_id : this->getCellToVtxMap()[cell_id]) {
      const auto [it, inserted] = vtx_idxs.insert(vtx_id);
      if (inserted) {
        m_local_numbering[0].push_back(vtx_id);
      }
    }
    for (const auto facet_id : this->getCellToFacetMap()[cell_id]) {
      const auto [it, inserted] = facet_idxs.insert(facet_id);
      if (inserted) {
        m_local_numbering[self_dim - 1].push_back(facet_id);
      }
    }
    if constexpr (self_dim == 3) {
      for (const auto edge_id : this->getCellToEdgeMap()[cell_id]) {
        const auto [it, inserted] = edge_idxs.insert(edge_id);
        if (inserted) {
          m_local_numbering[self_dim - 2].push_back(edge_id);
        }
      }
    }
  }
  for (std::size_t d = 0; d < self_dim; ++d) {
    m_ghost_enty_size[d] = m_local_numbering[d].size() - m_own_enty_size[d];
  }

  // build global to local by inversion
  for (std::size_t d = 0; d < self_dim + 1; ++d) {
    const auto& local_map = m_local_numbering[d];
    for (std::size_t i = 0; i < local_map.size(); ++i) {
      m_global_numbering[d][local_map[i]] = i;
    }
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::initializeMeshTags() {
  const auto initialize_dim = [this](std::size_t dim) {
    auto& local_tag_table = this->getMeshTags().tags[dim];
    local_tag_table.clear();
    // rank 0 identifies genuine entity tags.
    std::vector<std::string> tag_names;
    if (mpi::root()) {
      const auto& global_tag_table = m_rank0_mesh->getMeshTags().tags[dim];
      for (const auto& [tag_name, tag_values] : global_tag_table) {
        if (tag_values.size() ==
            static_cast<std::size_t>(m_global_entity_size[dim])) {
          tag_names.push_back(tag_name);
        }
      }
      // rnsure identical communication order on every rank.
      std::sort(tag_names.begin(), tag_names.end());
    }
    // broadcast the number of tags.
    std::size_t n_tags = tag_names.size();
    mpi::bcast(n_tags, 0);
    if (!mpi::root()) {
      tag_names.resize(n_tags);
    }
    // broadcast tag names.
    for (auto& tag_name : tag_names) {
      mpi::bcast(tag_name, 0);
    }
    // extract tag values according to local-to-global numbering.
    const auto build_local_tag =
        [](const std::vector<index_t>& global_tag,
           const std::vector<index_t>& local_to_global) {
          std::vector<index_t> local_tag;
          local_tag.reserve(local_to_global.size());
          for (const auto global_id : local_to_global) {
            local_tag.push_back(global_tag[global_id]);
          }
          return local_tag;
        };
    if (mpi::root()) {
      const auto& global_tag_table = m_rank0_mesh->getMeshTags().tags[dim];
      // construct rank 0's local tags.
      for (const auto& tag_name : tag_names) {
        local_tag_table[tag_name] = build_local_tag(
            global_tag_table.at(tag_name), m_local_numbering[dim]);
      }
    } else {
      // register tag names; values are received later.
      for (const auto& tag_name : tag_names) {
        local_tag_table[tag_name] = {};
      }
    }
  };
  initialize_dim(Mesh::VtxEnty);
  initialize_dim(Mesh::CellEnty);
}

template <typename Mesh>
void ParallelMesh<Mesh>::sendMeshTags(
    const std::vector<index_t>& vertex_numbering, int destination) {
  // construct locally ordered tag values.
  const auto build_local_tag = [](const std::vector<index_t>& global_tag,
                                  const std::vector<index_t>& local_to_global) {
    std::vector<index_t> local_tag;
    local_tag.reserve(local_to_global.size());
    for (const auto global_id : local_to_global) {
      local_tag.push_back(global_tag[global_id]);
    }
    return local_tag;
  };
  const auto send_dim = [this, destination, &build_local_tag](
                            std::size_t dim,
                            const std::vector<index_t>& numbering) {
    const auto& global_tag_table = m_rank0_mesh->getMeshTags().tags[dim];
    const auto& local_tag_table = this->getMeshTags().tags[dim];
    // recover the initialized tag names.
    std::vector<std::string> tag_names;
    tag_names.reserve(local_tag_table.size());
    for (const auto& [tag_name, tag_values] : local_tag_table) {
      tag_names.push_back(tag_name);
    }
    std::sort(tag_names.begin(), tag_names.end());
    // extract and send each tag.
    for (const auto& tag_name : tag_names) {
      const auto local_tag =
          build_local_tag(global_tag_table.at(tag_name), numbering);
      mpi::send(local_tag, destination);
    }
  };
  // vertex tags: reuse numbering received from the destination rank.
  send_dim(Mesh::VtxEnty, vertex_numbering);
  // cell tags: numbering already available on rank 0.
  send_dim(Mesh::CellEnty, m_all_own_and_ghost_cell_id[destination]);
}

template <typename Mesh>
void ParallelMesh<Mesh>::receiveMeshTags() {
  const auto receive_dim = [this](std::size_t dim) {
    auto& local_tag_table = this->getMeshTags().tags[dim];
    // recover the initialized tag names
    std::vector<std::string> tag_names;
    tag_names.reserve(local_tag_table.size());
    for (const auto& [tag_name, tag_values] : local_tag_table) {
      tag_names.push_back(tag_name);
    }
    // match the order used by sendMeshTags()
    std::sort(tag_names.begin(), tag_names.end());
    // receive and store locally ordered tag values
    for (const auto& tag_name : tag_names) {
      std::vector<index_t> local_tag;
      mpi::recv(local_tag, 0);
      local_tag_table[tag_name] = std::move(local_tag);
    }
  };

  receive_dim(Mesh::VtxEnty);
  receive_dim(Mesh::CellEnty);
}

template <typename Mesh>
void ParallelMesh<Mesh>::buildLocalEntityToCellMaps() {
  const auto size = mpi::size();

  // mesh tags initialization
  initializeMeshTags();

  // build local maps in root and distribute them
  if (mpi::root()) {
    {
      std::array<std::vector<index_t>, self_dim> local_numbering;
      for (int p = 1; p < size; ++p) {
        // recv local to global numbering
        for (std::size_t d = 0; d < self_dim; ++d) {
          mpi::recv(local_numbering[d], p);
        }
        // disttribute local vertex numbering for mesh tag distribution
        sendMeshTags(local_numbering[0], p);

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

          const auto edge_to_vtx_loc = vutils::slice(
              m_rank0_mesh->getEdgeToVtxMap(), local_numbering[self_dim - 2]);
          mpi::send(edge_to_vtx_loc, p);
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
      this->getEdgeToVtxMap() = vutils::slice(
          m_rank0_mesh->getEdgeToVtxMap(), m_local_numbering[self_dim - 2]);
    }
  } else {
    // send local numbering to root
    for (std::size_t d = 0; d < self_dim; ++d) {
      mpi::send(m_local_numbering[d], 0);
    }
    // receive the send from sendMeshTags() above
    receiveMeshTags();

    // recv vertices and local maps (F2C F2V V2C [E2C])
    mpi::recv(this->getVertexes(), 0);
    mpi::recv(this->getFacetToCellMap(), 0);
    mpi::recv(this->getFacetToVtxMap(), 0);
    mpi::recv(this->getVtxToCellMap(), 0);
    if constexpr (self_dim == 3) {
      mpi::recv(this->getEdgeToCellMap(), 0);
      mpi::recv(this->getEdgeToVtxMap(), 0);
    }
  }
  removeNotOwnedFromLocalEntityToCellMaps();
}

template <typename Mesh>
void ParallelMesh<Mesh>::removeNotOwnedFromLocalEntityToCellMaps() {
  // in the maps we may have references to cells that do not belong to
  // the proc that owns that map.
  // `owned_table` has size of # of global cells, which scales badly
  // (linear with the number of proc). However this should not be a
  // large issue since it is a temporary object that is allocated
  // in a staggered way by the processors, since they enter in this
  // function just after rank 0 has finished computing the local map
  std::vector<bool> owned_table(m_global_entity_size.back(), false);
  for (const auto global_cell_id : m_local_numbering[self_dim]) {
    owned_table[global_cell_id] = true;
  }
  // Dual
  assert(
      this->getDualMap().size() ==
      m_ghost_enty_size[self_dim] + m_own_enty_size[self_dim]);
  for (auto& glob_cell_id : this->getDualMap().data()) {
    if (!owned_table[glob_cell_id]) {
      glob_cell_id = -1;
    }
  }
  this->getDualMap().remove(-1);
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

template <typename Mesh>
void ParallelMesh<Mesh>::buildLocalToLocalMaps() {
  m_dual_graph_glob = this->m_dual_graph;
  m_cell_to_facet_glob = this->m_cell_to_facet;
  m_cell_to_vtx_glob = this->m_cell_to_vtx;
  m_facet_to_cell_glob = this->m_facet_to_cell;
  m_facet_to_vtx_glob = this->m_facet_to_vtx;
  m_vtx_to_cell_glob = this->m_vtx_to_cell;

  for (auto& cid : this->m_dual_graph.data()) {
    cid = m_global_numbering[self_dim].at(cid);
  }
  for (auto& fid : this->m_cell_to_facet.data()) {
    fid = m_global_numbering[self_dim - 1].at(fid);
  }
  for (auto& vid : this->m_cell_to_vtx.data()) {
    vid = m_global_numbering[0].at(vid);
  }
  for (auto& cid0cid1 : this->m_facet_to_cell) {
    if (cid0cid1[0] != static_cast<index_t>(-1)) {
      cid0cid1[0] = m_global_numbering[self_dim].at(cid0cid1[0]);
    }
    if (cid0cid1[1] != static_cast<index_t>(-1)) {
      cid0cid1[1] = m_global_numbering[self_dim].at(cid0cid1[1]);
    }
  }
  for (auto& vid : this->m_facet_to_vtx.data()) {
    vid = m_global_numbering[0].at(vid);
  }
  for (auto& cid : this->m_vtx_to_cell.data()) {
    cid = m_global_numbering[self_dim].at(cid);
  }

  if constexpr (self_dim == 3) {
    m_edge_to_vtx_glob = this->m_edge_to_vtx;
    m_cell_to_edge_glob = this->m_cell_to_edge;
    m_edge_to_cell_glob = this->m_edge_to_cell;

    for (auto& v1v2 : this->m_edge_to_vtx) {
      v1v2[0] = m_global_numbering[0].at(v1v2[0]);
      v1v2[1] = m_global_numbering[0].at(v1v2[1]);
    }
    for (auto& eid : this->m_cell_to_edge.data()) {
      eid = m_global_numbering[1].at(eid);
    }
    for (auto& cid : this->m_edge_to_cell.data()) {
      cid = m_global_numbering[self_dim].at(cid);
    }
  }
}

template <typename Mesh>
void ParallelMesh<Mesh>::distributePeriodicMetadata() {
  // Check if the serial mesh (rank 0) is periodic.
  // Returns immediately for non-periodic meshes, preserving existing behaviour.
  // Use int (not bool) because getMpiType<bool> is not defined.
  int is_periodic = 0;
  if (mpi::root() && m_rank0_mesh) {
    const auto& md = m_rank0_mesh->getMetadata();
    is_periodic =
        ((md.doubles.count("XPeriod") > 0) && (md.doubles.count("YPeriod") > 0))
            ? 1
            : 0;
  }
  mpi::bcast(is_periodic, 0);
  if (!is_periodic) {
    return;
  }

  // Collect all required data on rank 0, then broadcast.
  std::vector<double> x_period, y_period, ghost_x, ghost_y;
  std::vector<index_t> global_n_vtx_vec;
  std::vector<index_t> serial_cdata, serial_cindices;

  if (mpi::root()) {
    const auto& md = m_rank0_mesh->getMetadata();
    x_period = md.doubles.at("XPeriod");
    y_period = md.doubles.at("YPeriod");
    ghost_x = md.doubles.at("GhostVertices_x");
    ghost_y = md.doubles.at("GhostVertices_y");
    global_n_vtx_vec = {
        static_cast<index_t>(md.ints.at("NumVertices").front())};

    // closePeriodicTopology stores connectivity in cell tags;
    // some VTU round-trips may put it in md.ints - check both.
    const auto& ct = m_rank0_mesh->getMeshTags().tags[Mesh::CellEnty];
    if (ct.count("CellToVtxMap_with_ghosts_data")) {
      serial_cdata.assign(
          ct.at("CellToVtxMap_with_ghosts_data").begin(),
          ct.at("CellToVtxMap_with_ghosts_data").end());
      serial_cindices.assign(
          ct.at("CellToVtxMap_with_ghosts_indices").begin(),
          ct.at("CellToVtxMap_with_ghosts_indices").end());
    } else {
      serial_cdata = md.ints.at("CellToVtxMap_with_ghosts_data");
      serial_cindices = md.ints.at("CellToVtxMap_with_ghosts_indices");
    }
  }

  mpi::bcast(x_period, 0);
  mpi::bcast(y_period, 0);
  mpi::bcast(ghost_x, 0);
  mpi::bcast(ghost_y, 0);
  mpi::bcast(global_n_vtx_vec, 0);
  mpi::bcast(serial_cdata, 0);
  mpi::bcast(serial_cindices, 0);

  const index_t global_n_vtx = global_n_vtx_vec[0];
  // All vertices in the local mesh (owned + MPI-ghost) are REAL vertices
  // (global IDs 0..global_n_vtx-1). Periodic ghost vertices (virtual images
  // used for cell geometry) are appended after local_n_vtx.
  const index_t local_n_vtx = static_cast<index_t>(m_local_numbering[0].size());

  // Rebuild CellToVtxMap_with_ghosts with local vertex IDs for this rank.
  const index_t n_local_cells =
      static_cast<index_t>(m_local_numbering[self_dim].size());
  std::vector<index_t> local_cdata;
  std::vector<index_t> local_cindices;
  local_cindices.reserve(n_local_cells + 1);
  local_cindices.push_back(0);

  for (index_t loc_cid = 0; loc_cid < n_local_cells; ++loc_cid) {
    const index_t glob_cid = m_local_numbering[self_dim][loc_cid];
    const index_t start = serial_cindices[glob_cid];
    const index_t end = serial_cindices[glob_cid + 1];
    for (index_t k = start; k < end; ++k) {
      const index_t vtx = serial_cdata[k];
      if (vtx < global_n_vtx) {
        // Real vertex: translate global to local ID.
        local_cdata.push_back(m_global_numbering[0].at(vtx));
      } else {
        // Periodic ghost vertex (virtual copy, not an actual mesh vertex):
        // offset past all local real vertices so getCellVertexesPeriodic
        // looks it up in GhostVertices_x/y.
        local_cdata.push_back(local_n_vtx + (vtx - global_n_vtx));
      }
    }
    local_cindices.push_back(static_cast<index_t>(local_cdata.size()));
  }

  // Store in the local mesh metadata. getCellVertexesPeriodic prefers
  // md.ints over cell tags for connectivity, so we write there.
  auto& md = this->getMetadata();
  md.doubles["XPeriod"] = std::move(x_period);
  md.doubles["YPeriod"] = std::move(y_period);
  md.doubles["GhostVertices_x"] = std::move(ghost_x);
  md.doubles["GhostVertices_y"] = std::move(ghost_y);
  md.ints["NumVertices"] = {local_n_vtx};
  md.ints["CellToVtxMap_with_ghosts_data"] = std::move(local_cdata);
  md.ints["CellToVtxMap_with_ghosts_indices"] = std::move(local_cindices);
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_PARALLEL_MESH_HPP_
