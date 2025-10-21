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

#ifndef VULPES_GEOMETRY_AGGLOMERATION_PARMETIS_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_PARMETIS_AGGLOMERATION_HPP_

#include <parmetis.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/agglomeration/abs_agg_model.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace geometry {
/**
 * @brief Agglomeration model that delegates partitioning to ParMETIS.
 *
 * Builds/uses the dual graph of the input mesh and calls ParMETIS to obtain
 * a partition. Implements the low-level split primitive @ref bisectSubGraph()
 * via 2-way graph partitioning and the direct @ref directKWay() routine via
 * k-way partitioning. High-level strategies (BisectNRef, MultFactor, etc.)
 * are inherited from @ref AbstractAgglomerationModel.
 *
 * @tparam MeshType Concrete mesh type exposing:
 *         - static constexpr int self_dim;
 *         - typedefs @c float_t, @c index_t;
 *         - access to cell adjacency (dual graph).
 *
 * @note Requires an MPI environment and a working ParMETIS installation.
 * @warning Partition quality and balance depend on ParMETIS parameters; this
 *          class currently uses backend defaults unless overridden internally.
 * @warning The class works only in serial mode for now (one MPI rank).
 */
template <typename MeshType>
class ParmetisAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using ClassFloatType = typename AbstractAgglomerationModel<MeshType>::float_t;
  using ClassIndexType = typename AbstractAgglomerationModel<MeshType>::index_t;
  using MapType = typename AbstractAgglomerationModel<MeshType>::MapType;

  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;
  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using IndexTrackerType =
      typename AbstractAgglomerationModel<MeshType>::IndexTrackerType;

  using ParamType = typename AbstractAgglomerationModel<MeshType>::ParamType;

  static constexpr ClassIndexType dim = MeshType::self_dim;

  ParmetisAgglomeration() = default;
  /**
   * @brief Agglomerate using a selected strategy with ParMETIS as backend.
   *
   * Sets backend policy (connectivity post-process for DirectKWay), prepares
   * the dual graph, computes labels via the base dispatcher, removes empty
   * sets, and returns the agglomerated mesh.
   *
   * @param mesh        Input mesh.
   * @param method_type Strategy to apply (see @ref MethodType).
   * @param params      Strategy parameter (k, n_refs, or mult_fact).
   * @param return_hierarchy If true, returns all intermediate meshes from
   * recursive strategies. If false, returns only the final agglomerated mesh.
   * @param segregated_tag   If non-empty, specifies the mesh tag for segregated
   * agglomeration, where each tagged region is processed independently.
   * @param subset           Optional list of cell IDs to agglomerate. If empty,
   * the entire mesh is processed.
   * @return Agglomerated mesh.
   *
   * @see AbstractAgglomerationModel::agglomerate()
   */
  std::vector<MeshType> agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      bool return_hierarchy = true,
      const std::string& segregated_tag = "",
      const IndVec& subset = {}) override;

 private:
  /**
   * @brief Direct k-way partition via ParMETIS on the (sub)dual graph.
   *
   * Splits the mesh dual graph into @p k parts using ParMETIS_V3_PartKway.
   * If @p subset is non-empty, builds and partitions the induced subgraph;
   * otherwise partitions the whole dual graph stored in @c m_dual_map.
   *
   * @param mesh        The input mesh.
   * @param n_groups    The target number of partitions.
   * @param[in,out] indicator The label tracker. It can be pre-filled to provide
   * a warm start. It will be updated with the final labels.
   * @param agglomerate A boolean vector where the i-th element indicates if the
   * i-th class in the initial `indicator` should be re-partitioned.
   *
   * @pre MPI is initialized; ParMETIS is available.
   * @note For ParMETIS, indices are cast to 32-bit (as required by its API).
   * @note When @c m_compute_connected is true, connected-components are
   * enforced inside each part after ParMETIS, possibly increasing the number of
   * labels.
   */
  void directKWay(
      const MeshType& mesh,
      std::size_t n_groups,
      IndexTrackerType& indicator,
      const std::vector<bool>& agglomerate) override;

  /**
   * @brief 2-way split of @p subset using ParMETIS, then enforce bisection
   * labels.
   *
   * Calls @ref directKWay() with k=2 on @p subset and converts the binary
   * labels into a proper bisection by assigning one side to @p new_id and the
   * other side to the existing id via @ref groupToBisection().
   *
   * @param mesh      The input mesh.
   * @param subgraph  A vector of cell IDs to be split.
   * @return A vector of binary labels (e.g., 0s and 1s) of the same size as
   * `subgraph`, assigning each cell to one of the two new partitions.
   *
   * @pre subgraph.size() >= 2.
   */
  IndVec bisectSubGraph(const MeshType& mesh, const IndVec& subgraph) override;

  IndVec splitSubsetKWay(
      const MeshType& mesh, std::size_t n_groups, const IndVec& subgraph);
};

extern template class ParmetisAgglomeration<Mesh2D<double, int32_t>>;
extern template class ParmetisAgglomeration<Mesh3D<double, int32_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_PARMETIS_AGGLOMERATION_HPP_
