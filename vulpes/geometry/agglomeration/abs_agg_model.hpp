#ifndef VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
#define VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_

#include <algorithm>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/index_tracker.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum MethodType { BisectNRef, MultFactor, DirectKWay, SegregateBisection };

template <typename MeshType>
class AbstractAgglomerationModel;

namespace internal {

/**
 * @brief Re-type a CRS map to a different integral index/value type.
 *
 * If @p Dst == @p Src, returns @p map unchanged (by value). Otherwise,
 * constructs a new CRS map by element-wise casting of both the data and
 * index arrays.
 *
 * @tparam Dst Destination integral type.
 * @tparam Src Source integral type.
 * @param map  Input CRS map with data and indices of type @p Src.
 * @return Either the input map (when Dst==Src) or a retyped copy.
 *
 * @warning Potential narrowing if values do not fit in @p Dst.
 * @complexity O(nnz + nidx) to copy/cast underlying arrays.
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
 * @brief Collect positions whose label equals @p id.
 *
 * Scans @p indicator and returns all indices @c i such that
 * @c indicator[i] == @p id, preserving the original order.
 *
 * @tparam index_t Integral index/label type.
 * @param indicator Vector mapping positions → label ids.
 * @param id        Label to match.
 * @return Vector of matching positions.
 * @complexity O(N).
 */

// Temp extract indexes
template <typename index_t>
std::vector<index_t> extractIndexes(
    const std::vector<index_t>& indicator, index_t id) {
  std::vector<index_t> result;

  for (index_t ocid = 0; ocid < indicator.size(); ++ocid) {
    if (indicator[ocid] == id) {
      result.push_back(ocid);
    }
  }
  return result;
}

/**
 * @brief Emit a warning if any label in [0, k) is empty.
 *
 * Checks whether each class id in [0, @p k) appears at least once in
 * @p labels. Prints a single warning to @c std::cerr if an empty set exists.
 *
 * @tparam VecType Random-access container with @c size() and @c operator[].
 * @param labels   Partition labels (values expected in [0, k)).
 * @param k        Number of expected classes.
 * @complexity O(k · N).
 * @note No side effects other than a diagnostic message.
 */

template <typename VecType>
void checkEmptySets(const VecType& labels, size_t k) {
  bool empty_exists = false;
  for (size_t i = 0; i < k; i++) {
    bool visited = false;
    for (size_t j = 0; j < labels.size(); j++) {
      if (labels[j] == i) {
        visited = true;
      }
    }
    if (!visited) {
      empty_exists = true;
    }
  }
  if (empty_exists) {
    std::cerr << "WARNING: There are some empty labels" << std::endl;
  }
}

template <typename index_t>
datastructure::CrsMap<index_t, index_t> buildSubDual(
    const datastructure::CrsMap<index_t, index_t>& dual_map,
    const std::vector<index_t>& subset_idxs);

template <typename index_t>
void removeEmptySets(std::vector<index_t>& labels);

}  // namespace internal

/**
 * @brief Abstract interface for mesh agglomeration / partition strategies.
 *
 * This class factors common logic used by multiple agglomeration backends
 * (e.g., K-Means, ParMETIS, GNN-based), and exposes a uniform entry point
 * to compute a labeling of cells and build the corresponding agglomerated mesh.
 *
 * The high-level strategies supported by @c MethodType are:
 * - BisectNRef: recursive bisection applied N_ref times, producing up to
 * 2^{N_ref} parts;
 * - MultFactor: recursively split any group whose geometric spread exceeds a
 * fraction (mult_fact) of the global mesh diameter, then finalize by
 * connectivity;
 * - DirectKWay: single-shot k-way partition (not supported by every backend);
 * - SegregateBisection: start from physical/material tags (class-per-tag),
 * refine by connected components, then apply the multiplicative-factor rule per
 * class.
 *
 * Derived classes must implement at least one of the following:
 * the low-level bisection primitive @ref bisectSubGraph() or the direct k-way
 * routine @ref directKWay() (optionally both).
 *
 * @tparam MeshType  Concrete mesh type (e.g., Mesh2D, Mesh3D).
 *
 * @see agglomerate(), invokeMethod(), bisectNRef(), multFactor(),
 * bisectSegregated()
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
   * @brief Agglomerate a mesh according to the selected strategy.
   *
   * Dispatches to the chosen @c method_type using @c params, optionally
   * restricted to a @p subset of cell ids. Builds and returns the new
   * (coarsened/partitioned) mesh.
   *
   * @param mesh        Input mesh to agglomerate.
   * @param method_type Selection among {BisectNRef, MultFactor, DirectKWay,
   * SegregateBisection}.
   * @param params      Strategy parameter:
   *                    - BisectNRef:     index_t n_refs  (how many bisection
   * levels);
   *                    - MultFactor:     float_t mult_fact in (0,1);
   *                    - DirectKWay:     index_t k (number of parts);
   *                    - SegregateBisection: float_t mult_fact (used in the
   * refinement stage).
   * @param subset      Optional list of cell ids to agglomerate; if empty, the
   * whole mesh is used.
   *
   * @return The agglomerated mesh.
   *
   * @pre For MultFactor/SegregateBisection, 0 < mult_fact < 1.
   * @pre For DirectKWay, k >= 1 and k ≤ #cells in @p subset (or in the whole
   * mesh if @p subset is empty).
   * @note Implementations typically:
   *       (1) compute a label vector via @ref invokeMethod(); (2) call @c
   * mesh.agglomerateBase(old_to_new, ...).
   * @see invokeMethod(), directKWay(), multFactor(), bisectNRef(),
   * bisectSegregated()
   */

  virtual MeshType agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {}) = 0;

  /**
   * @brief Batch agglomeration over a dataset of meshes.
   *
   * Applies @ref agglomerate() with identical @p method_type and @p params
   * to each mesh in @p meshes and returns the list of agglomerated meshes.
   *
   * @param meshes      Vector of input meshes.
   * @param method_type Strategy to apply.
   * @param params      Strategy parameter (see @ref agglomerate()).
   * @return Vector of agglomerated meshes, one per input.
   */

  std::vector<MeshType> agglomerateDataSet(
      const std::vector<MeshType>& meshes,
      MethodType method_type,
      ParamType params);

 protected:
  /**
   * @brief Partition by physical tags, enforce connectivity, then refine by
   * diameter.
   *
   * Uses the (single) cell-level physical attribute at dimension @c dim to seed
   * labels, splits each tag into connected components on the dual graph, then
   * calls
   * @ref multFactor() with @p mult_fact to further bisect oversized parts.
   * Returns the final label vector.
   *
   * @param mesh      Input mesh.
   * @param mult_fact Diameter fraction in (0,1) for refinement.
   * @return Label vector (size = #cells) with contiguous ids.
   * @pre Exactly one cell-level physical attribute at @c dim; 0 < @p mult_fact
   * < 1.
   * @see connectedComponents(), multFactor(), IndexTrackerType
   */
  IndVec bisectSegregated(const MeshType& mesh, float_t mult_fact);

  /**
   * @brief Strategy dispatcher: compute labels according to @p method_type and
   * @p params.
   *
   * Wrapper used by @ref agglomerate(). Restricts the computation to @p subset
   * if non-empty.
   *
   * @param mesh        Input mesh.
   * @param method_type Strategy to apply.
   * @param params      Strategy parameter (see @ref agglomerate()).
   * @param subset      Optional subset of cell ids to operate on (const ref).
   * @return Label vector (size = #cells). Cells not in @p subset keep label -1
   * or are mapped pass-through, depending on the implementation contract of the
   * derived class.
   */

  IndVec invokeMethod(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {});  // Ref here

  /**
   * @brief Direct k-way partition on the (sub)mesh.
   *
   * Must be implemented by backends that support single-shot k-way partitioning
   * (e.g., K-Means, ParMETIS). Backends that only support bisection should
   * throw or signal unsupported.
   *
   * @param mesh   Input mesh.
   * @param k      Number of parts (k >= 2).
   * @param subset Optional subset to partition (empty = all cells).
   * @return Label vector over #cells (or over @p subset domain, depending on
   * backend contract).
   *
   * @see bisectSubGraph()
   */

  virtual IndVec directKWay(
      const MeshType& mesh, const index_t k, const IndVec& subset = {}) = 0;

  /**
   * @brief Multiplicative-factor partitioning.
   *
   * Iteratively bisects any group whose vertex–vertex diameter exceeds
   * @c mult_fact × (global mesh diameter), then finalizes each group by
   * connected components. Uses @ref bisectSubGraph() as the splitting
   * primitive.
   *
   * @param mesh        Input mesh.
   * @param mult_fact   Target diameter fraction in (0,1).
   * @param parts       In/out work-queue of subsets:
   *                    - Input: seed subsets to check (use {{0..#cells-1}} for
   * whole mesh).
   *                    - Output: used internally as a queue; content is not
   * preserved.
   * @param indicator   Optional ownership of an @ref IndexTrackerType used to
   * track labels; if null, an internal tracker is created.
   * @return Final label vector over #cells.
   *
   * @pre 0 < mult_fact < 1.
   * @see connectedComponents(), bisectSubGraph()
   */

  IndVec multFactor(
      const MeshType& mesh,
      const float_t mult_fact,
      std::vector<IndVec>& parts,  // Ref here
      std::unique_ptr<IndexTrackerType> indicator = nullptr);

  /**
   * @brief Recursive bisection applied N_ref times starting from @p parts.
   *
   * Applies @ref bisectSubGraph() on each input subset for @p n_refs
   * levels, splitting it into two at each level; base cases are finalized via
   * @ref connectedComponents(). Returns a global label vector.
   *
   * @param mesh   Input mesh.
   * @param n_refs Number of recursive bisection levels (n_refs >= 0).
   * @param parts  Initial disjoint subsets to be refined (const ref).
   * @return Label vector over #cells (up to 2^{n_refs} non-empty labels).
   *
   * @see bisectNRefRecursive(), bisectSubGraph(), connectedComponents()
   */

  IndVec bisectNRef(
      const MeshType& mesh,
      const index_t n_refs,
      const std::vector<IndVec>& parts);

  /**
   * @brief Internal function for @ref bisectNRef(): split a @p subset or
   * finalize it.
   *
   * If @p n_ref > 0 and @p subset has size > 1, this calls @ref
   * bisectSubGraph() to split the subset into two new ids, collects the indices
   * belonging to each id by querying @p indicator, and recurses on both halves.
   * Otherwise, the subset is finalized via @ref connectedComponents().
   *
   * @param mesh      Input mesh.
   * @param n_ref     Remaining recursion depth.
   * @param subset    Current subset of cell ids to split/finalize.
   * @param indicator Index tracker holding current labels (old→new and
   * new→old).
   * @param max_id    Last used label id; incremented in-place whenever a new id
   * is created.
   */

  void bisectNRefRecursive(
      const MeshType& mesh,
      const index_t n_ref,
      const IndVec& subset,
      IndexTrackerType& indicator,
      index_t& max_id);

  /**
   * @brief Primitive “bisect this subgraph” operation implemented by the
   * backend.
   *
   * Given a set of cell ids @p subgraph, assign them to exactly two new labels
   * in
   * @p indicator by marking one side with @p new_id and keeping the other side
   * in the original id of @p subgraph[0]
   *
   * Typical implementations run a 2-way clustering/partitioner on the
   * barycenters or on the dual graph restricted to @p subgraph (or both).
   *
   * @param mesh      Input mesh.
   * @param subgraph  Cell ids to split into two classes.
   * @param indicator Index tracker to update with the two classes.
   * @param new_id    Fresh id to use for one of the two classes (the other
   * class keeps its prior id).
   *
   * @post The indicator maps each i∈subgraph to either {old_id, new_id}.
   */

  virtual void bisectSubGraph(
      const MeshType& mesh,
      const IndVec& subgraph,
      IndexTrackerType& indicator,
      index_t new_id) = 0;

  /**
   * @brief Ensure contiguity: split a (sub)set into connected components.
   *
   * Scans the dual graph restricted to @p subset and, for each disconnected
   * piece, assigns a fresh label id via @p indicator, updating @p max_id
   * accordingly. Used as the base case of recursive strategies and at the end
   * of geometric rules.
   *
   * @param subset    Subset to be split by connectivity in the dual graph.
   * @param indicator Index tracker to update.
   * @param max_id    Last used id; incremented for each new component.
   */

  void connectedComponents(
      const IndVec& subset, IndexTrackerType& indicator, index_t& max_id);

  /**
   * @brief Turn an arbitrary 2-class labeling into a proper bisection (two
   * connected parts).
   *
   * Given a @p subset and a provisional class assignment @p classes (e.g., the
   * output of a clustering step), detect “outliers” (cells surrounded by the
   * opposite class) and relabel them so that the final partition consists of
   * two connected groups. One of the groups is assigned the provided @p new_id.
   *
   * @param subset    Cells under consideration.
   * @param classes   Provisional binary labels per cell in @p subset (same
   * order).
   * @param indicator Index tracker to update in-place.
   * @param new_id    Fresh id for the second group.
   *
   * @note This is a local post-processing step to enforce bisection
   * connectivity.
   */

  void groupToBisection(
      const IndVec& subset,
      const IndVec& classes,
      IndexTrackerType& indicator,
      index_t new_id);

 protected:
  MapType m_dual_map;
};

extern template class AbstractAgglomerationModel<Mesh2D<double, int32_t>>;
// extern template class AbstractAgglomerationModel<Mesh2D<double, int64_t>>;

// A lot of writing ! Do i just put it somewhere else?
extern template datastructure::CrsMap<int32_t, int32_t>
internal::buildSubDual<int32_t>(
    const datastructure::CrsMap<int32_t, int32_t>&,
    const std::vector<int32_t>&);
extern template datastructure::CrsMap<int64_t, int64_t>
internal::buildSubDual<int64_t>(
    const datastructure::CrsMap<int64_t, int64_t>&,
    const std::vector<int64_t>&);

extern template void internal::removeEmptySets<int32_t>(
    std::vector<int32_t>& labels);

extern template void internal::removeEmptySets<int64_t>(
    std::vector<int64_t>& labels);
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_ABS_AGG_MODEL_HPP_
