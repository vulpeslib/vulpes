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

#ifndef VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_

#include <iostream>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/geometry/agglomeration/abs_agg_model.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {
/**
 * @brief K-Means algorithm types.
 *
 * - Base: single-threaded baseline;
 * - Parallel: multi-rank Elkan-style parallelization.
 */
enum class KMeansAlgType : u_int32_t { Base, Parallel };
/**
 * @brief Agglomeration model that clusters cell barycenters with K-Means.
 *
 * Implements the low-level split primitive @ref bisectSubGraph() via 2-means
 * and a direct @ref directKWay() partition via k-means on the selected cells.
 * High-level strategies (e.g., BisectNRef, MultFactor) are inherited from
 * @ref AbstractAgglomerationModel.
 *
 * @see AbstractAgglomerationModel, MethodType, KMeansAlgType,
 * vulpes::geometry::kmeans
 */
template <typename MeshType>
class KMeansAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using ClassFloatType = typename AbstractAgglomerationModel<MeshType>::float_t;
  using ClassIndexType = typename AbstractAgglomerationModel<MeshType>::index_t;
  using MapType = typename AbstractAgglomerationModel<MeshType>::MapType;

  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;

  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using MatType =
      Eigen::Matrix<ClassFloatType, MeshType::self_dim, Eigen::Dynamic>;
  using IndexTrackerType =
      typename AbstractAgglomerationModel<MeshType>::IndexTrackerType;

  using ParamType = typename AbstractAgglomerationModel<MeshType>::ParamType;

  static constexpr ClassIndexType dim = MeshType::self_dim;

  /**
   * @brief Construct a K-Means agglomerator.
   * @param alg_t    Algorithm variant (Base or Parallel). Default: Parallel.
   * @param max_iter Maximum k-means iterations (1e6 by default).
   * @param tol      Convergence tolerance on centroid updates.
   * @param seed     RNG seed for centroid initialization.
   */
  explicit KMeansAgglomeration(
      KMeansAlgType alg_t = KMeansAlgType::Base,
      size_t max_iter = 1e6,
      ClassFloatType tol = 1e-6,
      size_t seed = 0)
      : m_alg_t(alg_t), m_max_iter(max_iter), m_tol(tol), m_seed(seed) {};
  /**
   * @brief Agglomerate a mesh using a selected high-level strategy.
   *
   * Delegates to the base-class dispatcher and uses K-Means for the underlying
   * splits/partitions.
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

  /**
   * @brief Direct k-way partition via K-Means on barycenters.
   *
   * Runs k-means with k=@p k on the barycenters of @p subset (or all cells)
   * and returns a dense label vector.
   *
   * @param mesh        The input mesh.
   * @param n_groups    The target number of partitions.
   * @param[in,out] indicator The label tracker. It can be pre-filled to provide
   * a warm start. It will be updated with the final labels.
   * @param agglomerate A boolean vector where the i-th element indicates if the
   * i-th class in the initial `indicator` should be re-partitioned.
   */
  void directKWay(
      const MeshType& mesh,
      std::size_t n_groups,
      IndexTrackerType& indicator,
      const std::vector<bool>& agglomerate) override;

 private:
  /**
   * @brief Bisect a subgraph by clustering barycenters with 2-means.
   *
   * Computes the barycenter matrix for @p subset and runs k-means with k=2.
   * One class is assigned to @p new_id, the other retains the previous id
   * in @p indicator.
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

  /// Cached barycenter matrix used in the current call.
  MatType m_barycenters_mat;
  /// Selected K-Means algorithm family.
  KMeansAlgType m_alg_t;
  /// Maximum number of Lloyd/Elkan iterations.
  size_t m_max_iter;
  /// Convergence tolerance on centroids.
  float_t m_tol;
  /// Random seed for initialization.
  size_t m_seed;
};

extern template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
// extern template class KMeansAgglomeration<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_AGGLOMERATION_KMEANS_AGGLOMERATION_HPP_
