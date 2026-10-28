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

#ifndef VULPES_DATASTRUCTURE_KDTREE_HPP_
#define VULPES_DATASTRUCTURE_KDTREE_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "vulpes/datastructure/ckdtree/ckdtree_decl.hpp"

namespace vulpes {
namespace datastructure {

/**
 * @brief KDTree is a data structure for efficiently querying nearest neighbors
 * and performing spatial searches in a k-dimensional space.
 *
 * This class template provides an interface for constructing a KD-tree
 * from a set of points in k-dimensional space, and supports various
 * spatial queries such as k-nearest neighbor searches and ball queries.
 * The implementation relies on a code inspired by `scipy.spatial.cKDTree`.
 *
 * The algorithm used is described in Maneewongvatana and Mount 1999. The
 * general idea is that the kd-tree is a binary tree, each of whose nodes
 * represents an axis-aligned hyperrectangle. Each node specifies an axis and
 * splits the set of points based on whether their coordinate along that axis is
 * greater than or less than a particular value. During construction, the axis
 * and splitting point are chosen by the "sliding midpoint" rule, which ensures
 * that the cells do not all become long and thin. The tree can be queried for
 * the r closest neighbors of any given point (optionally returning only those
 * within some maximum distance of the point). It can also be queried, with a
 * substantial gain in efficiency, for the r approximate closest neighbors. For
 * large dimensions (20 is already large) do not expect this to run
 * significantly faster than brute force. High-dimensional nearest-neighbor
 * queries are a substantial open problem in computer science.
 *
 * @tparam Dim The number of dimensions in the data points (k-dimensions).
 *
 * @note The algorithm is particularly suited for bulk-loading data.
 * If your task necessitates re-building the tree (e.g. to track particles)
 * better suited datastuctures are the R-tree and quadtree/octree
 */
template <int64_t Dim>
class KDTree {
 public:
  /**
   * @brief Constructs a KDTree from a vector of data points.
   *
   * Each point is represented as a std::array<double, Dim>.
   * The data is copied internally.
   *
   * @param data A vector of k-dimensional data points.
   */
  explicit KDTree(const std::vector<std::array<double, Dim>>& data)
      : m_indices(data.size()), m_raw_data_size(data.size() * Dim) {
    std::iota(m_indices.begin(), m_indices.end(), 0);
    for (const auto& pt : data) {
      for (double v : pt) {
        m_data.push_back(v);
      }
    }
    // during the pushback the pointer changes, we cannot initialize it before
    // NOLINTBEGIN(cppcoreguidelines-prefer-member-initializer)
    m_raw_data = m_data.data();
    // NOLINTEND(cppcoreguidelines-prefer-member-initializer)
  }

  /**
   * @brief Constructs a KDTree using a raw pointer to the data.
   *
   * This constructor is useful if the data is already available
   * in a contiguous array of doubles. The KDTree will use the
   * raw data directly, without copying.
   *
   * @param data A pointer to the raw data array.
   * @param size The number of doubles in the data array.
   */
  explicit KDTree(const double* data, int64_t size)
      : m_indices(size / Dim), m_raw_data(data), m_raw_data_size(size) {
    assert(size % Dim == 0);
    std::iota(m_indices.begin(), m_indices.end(), 0);
  }

  /**
   * @brief Constructs a KDTree using a raw pointer to the data.
   *
   * This constructor is useful if the data is already available
   * in a sparse array of doubles. The KDTree will use the
   * raw data directly, without copying.
   *
   * @param data A pointer to the raw data array.
   * @param indices The indices of the points.
   *
   */
  explicit KDTree(const double* data, const std::vector<int64_t>& indices)
      : m_indices(indices),
        m_raw_data(data),
        m_raw_data_size(m_indices.size() * Dim) {}

  /**
   * @brief Builds the KDTree.
   *
   * This function constructs the tree structure. The tree can be built
   * using either a median-based or sliding-midpoint strategy for
   * splitting nodes, and the user can choose to compact the data.
   *
   * @param leafsize The maximum number of points in a leaf node.
   * @param median If true, the tree will use median-based splitting.
   * @param compact If true,  the kd-tree is built to shrink the hyperrectangles
   * to the actual data range. This usually gives a more compact tree that is
   * robust against degenerated input data and gives faster queries at the
   * expense of longer build time.
   */
  void build(int64_t leafsize, bool median, bool compact) {
    m_leafsize = leafsize;
    m_tree.raw_boxsize_data = nullptr;
    buildRun(median, compact);
  }

  /**
   * @brief Builds the KDTree with specified bounding box sizes.
   *
   * This version of the build method allows specifying a bounding
   * box size, which is necessary for periodic boundary conditions.
   *
   * @param boxsize Apply a m-d toroidal topology to the KDTree. The topology
   * is generated by $x_i + n_i L_i$ where $n_i$ are integers and $L_i$ is the
   * boxsize along i-th dimension. The input data shall be wrapped into $[0,
   * L_i)$.
   * @param leafsize The maximum number of points in a leaf node.
   * @param median If true, the tree will use median-based splitting.
   * @param compact If true,  the kd-tree is built to shrink the hyperrectangles
   * to the actual data range. This usually gives a more compact tree that is
   * robust against degenerated input data and gives faster queries at the
   * expense of longer build time.
   */
  void build(
      const std::array<double, 2 * Dim>& boxsize,
      int64_t leafsize,
      bool median,
      bool compact) {
    m_leafsize = leafsize;
    m_boxsize = boxsize;
    m_tree.raw_boxsize_data = m_boxsize.data();
    buildRun(median, compact);
  }

  /**
   * @brief Queries the KDTree for k-nearest neighbors (KNN) of a set of points.
   *
   * Finds the k-nearest neighbors for a set of input points, using
   * a specified distance metric (PNorm). This version allows querying
   * with raw data pointers.
   *
   * @tparam PNorm The p-norm to use for distance calculation (e.g., 2.0 for
   * Euclidean).
   * @tparam Periodic Whether to use periodic boundary conditions.
   * @param points Pointer to the input vector of points.
   * @param n_points The number of input points.
   * @param k The number of nearest neighbors to find.
   * @param eps Approximate nearest neighbor search tolerance (default is exact
   * search).
   * @param distance_upper_bound Upper bound on the search radius.
   * @return A pair of matrices, where the first matrix contains distances
   * and the second matrix contains indices of the nearest neighbors.
   */
  template <double PNorm, bool Periodic = false>
  std::pair<Eigen::MatrixXd, Eigen::Matrix<int64_t, -1, -1>> queryKnn(
      const double* points,
      int64_t n_points,
      int64_t k,
      double eps = 0,
      double distance_upper_bound = std::numeric_limits<double>::max()) const {
    assert(m_is_built);
    // each column is a point
    Eigen::MatrixXd distances(k, n_points);
    Eigen::Matrix<int64_t, -1, -1> indices(k, n_points);

    std::vector<int64_t> ks(k);
    std::iota(ks.begin(), ks.end(), 1);

    scipy::query_knn<Dim, PNorm, Periodic>(
        &m_tree, distances.data(), indices.data(), points, n_points, ks.data(),
        k, k, eps, distance_upper_bound);

    return {distances, indices};
  }

  /**
   * @brief Queries the KDTree for k-nearest neighbors (KNN) of a set of points.
   *
   * This overload allows querying with std::vector data, which is useful
   * when the data is in std::array format.
   *
   * @tparam PNorm The p-norm to use for distance calculation.
   * @tparam Periodic Whether to use periodic boundary conditions.
   * @param points The input points stored in a std::vector.
   * @param k The number of nearest neighbors to find.
   * @param eps Approximate nearest neighbor search tolerance (default is exact
   * search).
   * @param distance_upper_bound Upper bound on the search radius.
   * @return A pair of matrices, where the first matrix contains distances
   * and the second matrix contains indices of the nearest neighbors.
   */
  template <double PNorm, bool Periodic = false>
  std::pair<Eigen::MatrixXd, Eigen::Matrix<int64_t, -1, -1>> queryKnn(
      const std::vector<std::array<double, Dim>>& points,
      int64_t k,
      double eps = 0,
      double distance_upper_bound = std::numeric_limits<double>::max()) const {
    assert(m_is_built);
    return queryKnn<PNorm, Periodic>(
        &points[0][0], points.size(), k, eps, distance_upper_bound);
  }
  /**
   * @brief Queries the KDTree for all points within a given radius of a set of
   * input points.
   *
   * This method finds all points within a specified radius around each
   * query point. It uses the specified p-norm for distance calculations.
   *
   * @tparam PNorm The p-norm to use for distance calculation.
   * @tparam Periodic Whether to use periodic boundary conditions.
   * @param points Pointer to the input vector or points.
   * @param radiuses Pointer to the array of radius values.
   * @param n_queries The number of query points.
   * @param eps Approximation tolerance (default is exact search).
   * @param return_length Whether to return the length of each result set.
   * @param sort_output Whether to sort the output by distance.
   * @return A vector of vectors containing the indices of points found within
   * each radius.
   */
  template <double PNorm, bool Periodic = false>
  std::vector<std::vector<scipy::ckdtree_intp_t>> queryBall(
      const double* points,
      const double* radiuses,
      int64_t n_queries,
      double eps = 0.0,
      bool return_length = false,
      bool sort_output = true) const {
    assert(m_is_built);
    std::vector<std::vector<scipy::ckdtree_intp_t>> results(n_queries);
    scipy::query_ball_point<Dim, PNorm, Periodic>(
        &m_tree, points, radiuses, eps, n_queries, results.data(),
        return_length, sort_output);
    return results;
  }

  /**
   * @brief Queries the KDTree for all points within a given radius of a set of
   * input points.
   *
   * This overload allows querying with std::vector data.
   *
   * @tparam PNorm The p-norm to use for distance calculation.
   * @tparam Periodic Whether to use periodic boundary conditions.
   * @param points The input points stored in a std::vector.
   * @param radiuses A vector containing radius values for each point.
   * @param eps Approximation tolerance (default is exact search).
   * @param return_length Whether to return the length of each result set.
   * @param sort_output Whether to sort the output by distance.
   * @return A vector of vectors containing the indices of points found within
   * each radius.
   */
  template <double PNorm, bool Periodic = false>
  std::vector<std::vector<scipy::ckdtree_intp_t>> queryBall(
      const std::vector<std::array<double, Dim>>& points,
      const std::vector<double>& radiuses,
      double eps = 0.0,
      bool return_length = false,
      bool sort_output = true) const {
    assert(m_is_built);
    assert(points.size() == radiuses.size());
    std::vector<std::vector<scipy::ckdtree_intp_t>> results(points.size());
    scipy::query_ball_point<Dim, PNorm, Periodic>(
        &m_tree, &points[0][0], radiuses.data(), eps, points.size(),
        results.data(), return_length, sort_output);
    return results;
  }

  /**
   * @brief Finds all pairs of points whose distance is within a given radius.
   *
   * This method queries the KDTree for all pairs of points whose
   * distances are within a specified radius `r`.
   *
   * @tparam PNorm The p-norm to use for distance calculation.
   * @tparam Periodic Whether to use periodic boundary conditions.
   * @param r The radius within which to search for pairs.
   * @param eps Approximation tolerance (default is exact search).
   * @return A vector of pairs (indices) representing the points within the
   * radius.
   */
  template <double PNorm, bool Periodic = false>
  std::vector<scipy::ordered_pair> queryPairs(
      double r, double eps = 0.0) const {
    assert(m_is_built);
    std::vector<scipy::ordered_pair> result;
    scipy::query_pairs<Dim, PNorm, Periodic>(&m_tree, r, eps, &result);
    return result;
  }

  /**
   * @brief Finds all points within a given radius from another KDTree.
   *
   * This method performs a ball query between the KDTree and another
   * KDTree, finding all points within the given radius `r` across the two
   * trees.
   *
   * @tparam PNorm The p-norm to use for distance calculation.
   * @tparam Periodic Whether to use periodic boundary conditions.
   * @param other The other KDTree to query against.
   * @param r The radius within which to search.
   * @param eps Approximation tolerance (default is exact search).
   * @return A vector of indices representing the points found in both trees
   * within the radius.
   */
  template <double PNorm, bool Periodic = false>
  std::vector<std::vector<scipy::ckdtree_intp_t>> queryBallTree(
      const KDTree<Dim>& other, double r, double eps = 0.0) const {
    assert(m_is_built);
    std::vector<std::vector<scipy::ckdtree_intp_t>> result(m_tree.n);
    scipy::query_ball_tree<Dim, PNorm, Periodic>(
        &m_tree, &other.m_tree, r, eps, result.data());
    return result;
  }

 protected:
  /**
   * @brief Internal function to build the KDTree.
   *
   * This function is responsible for setting up the KDTree structure,
   * computing the bounds for the points, and invoking the tree building
   * process.
   *
   * @param median If true, the tree will use median-based splitting.
   * @param compact If true, the tree will compact the data to minimize memory
   * usage.
   */
  void buildRun(bool median, bool compact) {
    double maxs[Dim];
    double mins[Dim];

    m_tree.raw_data = m_raw_data;
    m_tree.tree_buffer = &m_tree_buffer;
    m_tree.leafsize = m_leafsize;
    m_tree.n = m_raw_data_size / Dim;
    m_tree.raw_maxes = maxs;
    m_tree.raw_mins = mins;
    m_tree.raw_indices = m_indices.data();
    scipy::build_ckdtree(
        &m_tree, 0, m_tree.n, m_tree.raw_maxes, m_tree.raw_mins, median,
        compact);
    m_tree.ctree = m_tree_buffer.data();

    compututeBounds();
    m_tree.raw_maxes = m_maxs.data();
    m_tree.raw_mins = m_mins.data();
    postInitTraverse(m_tree.ctree, m_tree.ctree);
    m_is_built = true;
  }

  /**
   * @brief Performs post-initialization traversal of the tree to adjust node
   * pointers.
   *
   * Fixes the pointers within the KDTree nodes.
   * The pointers are meaningless if the underlying vector reallocates the
   * buffer during the resize. Thus everything must be fixex once the tree stops
   * growing. The same is done in the cython code used in scipy
   *
   * @param root Pointer to the root node of the KDTree.
   * @param node Pointer to the current node being processed.
   */
  void postInitTraverse(scipy::ckdtreenode* root, scipy::ckdtreenode* node) {
    if (node->split_dim == -1) {
      node->less = nullptr;
      node->greater = nullptr;
    } else {
      // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)
      using int_t = scipy::ckdtree_intp_t;
      node->less = root + reinterpret_cast<int_t>(node->less);
      node->greater = root + reinterpret_cast<int_t>(node->greater);
      // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
      postInitTraverse(root, node->less);
      postInitTraverse(root, node->greater);
    }
  }

  /**
   * @brief Computes the bounding box (max and min values) for the data points.
   *
   * This function calculates the minimum and maximum coordinates in
   * each dimension, which are used to bound the KDTree.
   */
  void compututeBounds() {
    if (m_raw_data_size) {
      for (int64_t i = 0; i < Dim; ++i) {
        m_maxs[i] = m_raw_data[i];
        m_mins[i] = m_raw_data[i];
      }
      const int64_t size = m_raw_data_size / Dim;
      for (int64_t i = 1; i < size; ++i) {
        for (int64_t d = 0; d < Dim; ++d) {
          m_maxs[d] = std::max(m_maxs[d], m_raw_data[i * Dim + d]);
          m_mins[d] = std::min(m_mins[d], m_raw_data[i * Dim + d]);
        }
      }
    }
  }

  // The Kd-tree has been built
  bool m_is_built = false;
  // The maximum number of points allowed in a leaf node.
  int64_t m_leafsize = -1;
  // Buffer for storing the tree nodes.
  std::vector<scipy::ckdtreenode> m_tree_buffer;
  // Internal storage of the data points, is empty if we do not own the data.
  std::vector<double> m_data;
  // Indices of the data points.
  std::vector<int64_t> m_indices;
  // Pointer to raw data array (external or internal).
  const double* m_raw_data = nullptr;
  // The size of the raw data array (number of doubles).
  int64_t m_raw_data_size = 0;

  // Maximum values in each dimension.
  std::array<double, Dim> m_maxs{{-std::numeric_limits<double>::max()}};
  // Minimum values in each dimension.
  std::array<double, Dim> m_mins{{std::numeric_limits<double>::max()}};
  // Bounding box size for periodic boundary conditions.
  std::array<double, 2 * Dim> m_boxsize = {0};
  // The underlying SciPy KDTree structure.
  scipy::ckdtree<Dim> m_tree;
};

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_KDTREE_HPP_
