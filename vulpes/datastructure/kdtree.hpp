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

#ifndef VULPES_DATASTRUCTURE_KDTREE_HPP_
#define VULPES_DATASTRUCTURE_KDTREE_HPP_

#include <Eigen/Core>
#include <limits>

#include "vulpes/datastructure/ckdtree/ckdtree_decl.hpp"

namespace vulpes {
namespace datastructure {

template <int64_t Dim>
class KDTree {
 public:
  explicit KDTree(const std::vector<std::array<double, Dim>> &data)
      : m_indices(data.size()) {
    std::iota(m_indices.begin(), m_indices.end(), 0);
    for (const auto &pt : data)
      for (double v : pt) m_data.push_back(v);
    m_raw_data = m_data.data();
    m_raw_data_size = m_data.size();
  }

  explicit KDTree(double *data, int64_t size) : m_indices(size / Dim) {
    std::iota(m_indices.begin(), m_indices.end(), 0);
    m_raw_data = data;
    m_raw_data_size = size;
  }

  void build(int64_t leafsize, bool median, bool compact) {
    m_leafsize = leafsize;
    m_tree.raw_boxsize_data = nullptr;
    buildRun(median, compact);
  }

  void build(const std::array<double, 2 * Dim> &boxsize, int64_t leafsize,
             bool median, bool compact) {
    m_leafsize = leafsize;
    m_boxsize = boxsize;
    m_tree.raw_boxsize_data = m_boxsize.data();
    buildRun(median, compact);
  }

  template <double PNorm, bool Periodic = false>
  std::pair<Eigen::MatrixXd, Eigen::Matrix<int64_t, -1, -1>> queryKnn(
      const std::vector<std::array<double, Dim>> &points, int64_t k,
      double eps = 0,
      double distance_upper_bound = std::numeric_limits<double>::max()) const {
    // each column is a point
    Eigen::MatrixXd distances(k, points.size());
    Eigen::Matrix<int64_t, -1, -1> indices(k, points.size());

    std::vector<int64_t> ks(k);
    std::iota(ks.begin(), ks.end(), 1);

    scipy::query_knn<Dim, PNorm, Periodic>(
        &m_tree, distances.data(), indices.data(), &(points[0][0]),
        points.size(), ks.data(), k, k, eps, distance_upper_bound);

    return {distances, indices};
  }

  template <double PNorm, bool Periodic = false>
  std::pair<Eigen::MatrixXd, Eigen::Matrix<int64_t, -1, -1>> queryKnn(
      const double *points, int64_t n_points, int64_t k, double eps = 0,
      double distance_upper_bound = std::numeric_limits<double>::max()) const {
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

 protected:
  void buildRun(bool median, bool compact) {
    double maxs[Dim], mins[Dim];

    m_tree.raw_data = m_raw_data;
    m_tree.tree_buffer = &m_tree_buffer;
    m_tree.leafsize = m_leafsize;
    m_tree.n = m_raw_data_size / Dim;
    m_tree.raw_maxes = maxs;
    m_tree.raw_mins = mins;
    m_tree.raw_indices = m_indices.data();
    scipy::build_ckdtree(&m_tree, 0, m_tree.n, m_tree.raw_maxes,
                         m_tree.raw_mins, median, compact);
    m_tree.ctree = m_tree_buffer.data();

    compututeBounds();
    m_tree.raw_maxes = m_maxs.data();
    m_tree.raw_mins = m_mins.data();
    postInitTraverse(m_tree.ctree, m_tree.ctree);
  }

  // this function fixes std::vector reallocating underlying buffer
  void postInitTraverse(scipy::ckdtreenode *root, scipy::ckdtreenode *node) {
    if (node->split_dim == -1) {
      node->less = nullptr;
      node->greater = nullptr;
    } else {
      node->less = root + node->_less;
      node->greater = root + node->_greater;
      postInitTraverse(root, node->less);
      postInitTraverse(root, node->greater);
    }
  }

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

  int64_t m_leafsize;
  std::vector<scipy::ckdtreenode> m_tree_buffer;
  std::vector<double> m_data;
  std::vector<int64_t> m_indices;
  const double *m_raw_data = nullptr;
  int64_t m_raw_data_size;

  std::array<double, Dim> m_maxs;
  std::array<double, Dim> m_mins;
  std::array<double, 2 * Dim> m_boxsize;

  scipy::ckdtree<Dim> m_tree;
};

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_KDTREE_HPP_