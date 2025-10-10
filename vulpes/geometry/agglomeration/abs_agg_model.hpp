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

#ifndef VULPES_GEOMETRY_AGGLOMERATION_ABS_AGG_MODEL_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_ABS_AGG_MODEL_HPP_

#include <algorithm>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/index_tracker.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum MethodType { BisectNRef, MultFactor, DirectKWay, SegregateBisection };

/**
 * @brief Defines an abstract interface for mesh agglomeration strategies.
 *
 * This class provides a common framework for various mesh partitioning and
 * agglomeration algorithms (e.g., K-Means, ParMETIS, GNN-based). It exposes a
 * uniform entry point to compute a labeling of mesh cells and then build the
 * corresponding agglomerated (coarsened) mesh.
 *
 * The primary strategies, identified by `MethodType`, are:
 * - `BisectNRef`: Applies recursive bisection for `N_ref` levels, producing up
 * to $2^{N_{ref}}$ partitions.
 * - `MultFactor`: Recursively splits any partition whose vertex-vertex diameter
 * exceeds a certain threshold, then finalizes partitions by connectivity.
 * - `DirectKWay`: Performs a single-shot k-way partition (note: not all
 * backends may support this).
 *
 * All methods support a segregated mode, where disjoint subdomains of the mesh
 * (identified by a `MeshTag`) are agglomerated independently.
 *
 * Derived classes must implement the low-level bisection primitive
 * `bisectSubGraph()` and/or the direct k-way routine `directKWay()`.
 *
 * @tparam MeshType The concrete mesh type being agglomerated (e.g., `Mesh2D`,
 * `Mesh3D`).
 *
 * @see agglomerate(), invokeMethod(), bisectNRef(), multFactor()
 */
template <typename MeshType>
class AbstractAgglomerationModel {
 public:
  using float_t = double;
  using index_t = int64_t;
  using IndVec = std::vector<index_t>;
  using MapType = datastructure::CrsMap<index_t, index_t>;
  using ParamType = std::variant<index_t, float_t>;
  using IndexTrackerType = datastructure::IndexTracker<index_t>;
  static constexpr index_t dim = MeshType::self_dim;

  /**
   * @brief Agglomerates a mesh according to a selected strategy.
   *
   * This is the main entry point for agglomeration. It dispatches to the chosen
   * `method_type` using the provided `params`. The operation can be restricted
   * to a `subset` of cell IDs and can operate in a segregated fashion if a
   * `segregated_tag` is provided.
   *
   * @param mesh             The input mesh to agglomerate.
   * @param method_type      The strategy to use, e.g., `BisectNRef`,
   * `MultFactor`, `DirectKWay`.
   * @param params           Parameters for the chosen strategy:
   * - `BisectNRef`: `index_t n_refs` (number of bisection levels).
   * - `MultFactor`: `float_t target_h` (target diameter).
   * - `DirectKWay`: `index_t k` (number of partitions).
   * @param return_hierarchy If true, returns all intermediate meshes from
   * recursive strategies. If false, returns only the final agglomerated mesh.
   * @param segregated_tag   If non-empty, specifies the mesh tag for segregated
   * agglomeration, where each tagged region is processed independently. If the
   * tags indicates parts of the domain that are not connected they are
   * automatically recognised and splitted. The agglomeration procedure is
   * applied to each sub domain independently.
   * @param subset           Optional list of cell IDs to agglomerate. If empty,
   * the entire mesh is processed.
   *
   * @return A vector of `MeshType`. If `return_hierarchy` is true, this
   * includes all intermediate meshes; otherwise, it contains only the final
   * result.
   *
   * @pre For `DirectKWay`, `k` must be \f$\ge 1\f$ and \f$\le\f$ the number of
   * cells being processed.
   * @note The typical implementation flow is: (1) compute a label vector via
   * `invokeMethod()`, then (2) build the new mesh via a call to a mesh
   * construction method like `mesh.agglomerateBase()`.
   * @see invokeMethod(), directKWay(), multFactor(), bisectNRef()
   */
  virtual std::vector<MeshType> agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      bool return_hierarchy = true,
      const std::string& segregated_tag = "",
      const IndVec& subset = {}) = 0;

  /**
   * @brief Performs a direct k-way partition on the (sub)mesh.
   *
   * This method must be implemented by backends that support single-shot k-way
   * partitioning (e.g., K-Means, ParMETIS). It partitions the active cells into
   * `n_groups` sets, updating the `indicator` with the new labels.
   *
   * @param mesh        The input mesh.
   * @param n_groups    The target number of partitions.
   * @param[in,out] indicator The label tracker. It can be pre-filled to provide
   * a warm start. It will be updated with the final labels.
   * @param agglomerate A boolean vector where the i-th element indicates if the
   * i-th class in the initial `indicator` should be re-partitioned.
   */
  virtual void directKWay(
      const MeshType& mesh,
      std::size_t n_groups,
      IndexTrackerType& indicator,
      const std::vector<bool>& agglomerate) = 0;

  /**
   * @brief Partitions the mesh based on a multiplicative factor strategy.
   *
   * This method recursively bisects any group whose vertex-vertex diameter
   * exceeds the `target_h`. After geometric splitting, each resulting group is
   * finalized by splitting it into its connected components. It uses
   * `bisectSubGraph()` as the core splitting primitive.
   *
   * @param mesh        The input mesh.
   * @param target_h    The target characteristic length. Any group with a
   * diameter larger than this will be split.
   * @param[in,out] indicator The label tracker, which is updated with the
   * results.
   * @param agglomerate A boolean vector indicating which initial classes in
   * `indicator` are eligible for splitting.
   * @return A hierarchy of label vectors, where each vector represents the
   * partitioning at a successive level of refinement.
   *
   * @pre `target_h` must be a positive value.
   * @see connectedComponents(), bisectSubGraph()
   */
  std::vector<IndVec> multFactor(
      const MeshType& mesh,
      const float_t target_h,
      IndexTrackerType& indicator,
      const std::vector<bool>& agglomerate);

  /**
   * @brief Applies recursive bisection `n_refs` times.
   *
   * This method takes an initial partitioning and refines it by applying the
   * `bisectSubGraph()` primitive recursively for `n_refs` levels. Each step
   * splits a partition into two. The base cases are finalized by ensuring
   * connectivity via `connectedComponents()`.
   *
   * @param mesh        The input mesh.
   * @param n_refs      The number of recursive bisection levels to apply
   * (\f$n_{refs} \ge 0\f$).
   * @param[in,out] indicator The label tracker, which is updated with the
   * results.
   * @param agglomerate A boolean vector indicating which initial classes in
   * `indicator` are eligible for bisection.
   * @return A hierarchy of label vectors, capturing the state of partitioning
   * at each level of bisection.
   *
   * @see bisectSubGraph(), connectedComponents()
   */
  std::vector<IndVec> bisectNRef(
      const MeshType& mesh,
      const index_t n_refs,
      IndexTrackerType& indicator,
      const std::vector<bool>& agglomerate);

 protected:
  /**
   * @brief Dispatches to the correct agglomeration method to compute cell
   * labels.
   *
   * This is a wrapper function typically used by `agglomerate()`. It selects
   * the appropriate backend method based on `method_type` and restricts the
   * computation to `subset` if it is non-empty.
   *
   * @param mesh             The input mesh.
   * @param method_type      The strategy to apply.
   * @param params           The parameters for the chosen strategy.
   * @param segregation_tag  If non-empty, the mesh tag to use for segregated
   * processing.
   * @param subset           An optional subset of cell IDs to operate on.
   * @return A hierarchy of label vectors. For cells not in `subset`, the label
   * is typically unchanged or set to a sentinel value (e.g., -1).
   */
  std::vector<IndVec> invokeMethod(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const std::string& segregation_tag,
      const IndVec& subset);

  /**
   * @brief Backend implementation of a single bisection operation.
   *
   * Given a set of cell IDs forming a subgraph, this pure virtual function must
   * be implemented by derived classes to split the subgraph into two parts.
   *
   * @param mesh      The input mesh.
   * @param subgraph  A vector of cell IDs to be split.
   * @return A vector of binary labels (e.g., 0s and 1s) of the same size as
   * `subgraph`, assigning each cell to one of the two new partitions.
   */
  virtual IndVec bisectSubGraph(
      const MeshType& mesh, const IndVec& subgraph) = 0;

  /**
   * @brief Splits a set of cells into its connected components.
   *
   * This function examines the dual graph restricted to the cells in `subset`.
   * If the subgraph is disconnected, each connected component is assigned a
   * new, unique label. This is often used as a finalization step in recursive
   * strategies.
   *
   * @param subset    The set of cell IDs to process.
   * @param[in,out] indicator The global label tracker, which will be updated.
   * @param[in,out] max_id    The last used label ID; it is incremented for each
   * new component found.
   */
  void connectedComponents(
      const IndVec& subset, IndexTrackerType& indicator, index_t& max_id);

  /**
   * @brief Post-processes a binary labeling to ensure two connected partitions.
   *
   * Given a provisional two-class labeling for a `subset` of cells, this method
   * refines the labels to ensure that the resulting two partitions are each
   * internally connected. It can relabel "islands" of cells to join the
   * surrounding partition.
   *
   * @param subset    The set of cell IDs under consideration.
   * @param classes   A vector of provisional binary labels for the cells in
   * `subset`.
   * @param[in,out] indicator The global label tracker to update with the final
   * bisection.
   * @param new_id    The fresh label ID to be assigned to one of the two final
   * partitions.
   */
  void groupToBisection(
      const IndVec& subset,
      const IndVec& classes,
      IndexTrackerType& indicator,
      index_t new_id);

 protected:
  //! The dual graph of the mesh, cached for performance.
  MapType m_dual_map;
};

/// \cond DO_NOT_DOCUMENT
extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
extern template class AbstractAgglomerationModel<Mesh3D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;
/// \endcond

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_ABS_AGG_MODEL_HPP_
