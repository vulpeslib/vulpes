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

#include "vulpes/geometry/kmeans.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "vulpes/utils/eigen.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

template <typename T, size_t Dim>
Eigen::Matrix<T, Dim, Eigen::Dynamic> centersRandomPointPick(
    const Eigen::Matrix<T, Dim, Eigen::Dynamic>& X,
    size_t K,
    int32_t seed = 0) {
  Eigen::Matrix<T, Dim, Eigen::Dynamic> initialized_centers(Dim, K);

  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, X.cols() - 1);
  std::set<size_t> sampled_indices;

  for (size_t j = 0; j < K; j++) {
    auto idx = dist(gen);
    while (sampled_indices.find(idx) != sampled_indices.end()) {
      idx = dist(gen);
    }
    sampled_indices.insert(idx);
    initialized_centers.col(j) = X.col(idx);
  }

  return initialized_centers;
};

template <typename T, int Dim>
Eigen::Matrix<T, Dim, Eigen::Dynamic> centersRandomPointPickMap(
    Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>> X,
    size_t K,
    int32_t seed = 0) {
  Eigen::Matrix<T, Dim, Eigen::Dynamic> initialized_centers(Dim, K);

  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, X.cols() - 1);
  std::set<size_t> sampled_indices;

  for (size_t j = 0; j < K; j++) {
    auto idx = dist(gen);
    while (sampled_indices.find(idx) != sampled_indices.end()) {
      idx = dist(gen);
    }
    sampled_indices.insert(idx);
    initialized_centers.col(j) = X.col(idx);
  }

  return initialized_centers;
};

template <typename T, int Dim>
Eigen::Matrix<T, Dim, Eigen::Dynamic> centersKMeansPP(
    Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>> X,
    size_t K,
    int32_t seed = 0) {
  Eigen::Matrix<T, Dim, Eigen::Dynamic> initialized_centers(Dim, K);

  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, X.cols() - 1);

  // Pick first centroid randomly
  size_t first_idx = dist(gen);
  initialized_centers.col(0) = X.col(first_idx);

  // Store distances of all points to nearest chosen center
  Eigen::VectorXd min_dist_sq(X.cols());
  for (int i = 0; i < X.cols(); i++) {
    min_dist_sq(i) = (X.col(i) - initialized_centers.col(0)).squaredNorm();
  }

  for (size_t j = 1; j < K; j++) {
    // Weighted probability proportional to squared distance
    std::discrete_distribution<> weighted_dist(
        min_dist_sq.data(), min_dist_sq.data() + min_dist_sq.size());
    size_t next_idx = weighted_dist(gen);
    initialized_centers.col(j) = X.col(next_idx);

    // Update min distances
    for (int i = 0; i < X.cols(); i++) {
      double d = (X.col(i) - initialized_centers.col(j)).squaredNorm();
      if (d < min_dist_sq(i)) {
        min_dist_sq(i) = d;
      }
    }
  }

  return initialized_centers;
}

template <typename T, int Dim>
Eigen::Matrix<T, Dim, Eigen::Dynamic> centersMaximin(
    Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>> X,
    size_t K,
    int32_t seed = 0) {
  Eigen::Matrix<T, Dim, Eigen::Dynamic> initialized_centers(Dim, K);

  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, X.cols() - 1);

  // Pick first centroid randomly
  size_t first_idx = dist(gen);
  initialized_centers.col(0) = X.col(first_idx);

  // Distances of points to nearest chosen center
  Eigen::VectorXd min_dist_sq(X.cols());
  for (int i = 0; i < X.cols(); i++) {
    min_dist_sq(i) = (X.col(i) - initialized_centers.col(0)).squaredNorm();
  }

  for (size_t j = 1; j < K; j++) {
    // Pick farthest point from any existing center
    Eigen::Index farthest_idx;
    min_dist_sq.maxCoeff(&farthest_idx);
    initialized_centers.col(j) = X.col(farthest_idx);

    // Update min distances
    for (int i = 0; i < X.cols(); i++) {
      double d = (X.col(i) - initialized_centers.col(j)).squaredNorm();
      if (d < min_dist_sq(i)) {
        min_dist_sq(i) = d;
      }
    }
  }

  return initialized_centers;
}

template <typename T, int Dim>
std::vector<T> computeClosestCtrToCtrDist(
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>& mat) {
  const auto n_cols = mat.cols();
  // we can compute the minimum in place
  std::vector<T> res(n_cols, std::numeric_limits<T>::max());

  // Verify matrix layout
  static_assert(
      !std::decay_t<decltype(mat)>::IsRowMajor,
      "computeClosestCtrCtr input matrix must be column-major");
  assert(
      mat.cols() == mat.rows() &&
      "computeClosestCtrCtr admits only square matrices");

  for (size_t i = 0; i < n_cols; i++) {
    for (size_t j = 0; j < n_cols; j++) {
      // NOTE: we know the minimum is on the diagonal ;)
      if (i != j) {
        res[i] = std::min(res[i], mat(i, j));
      }
    }
  }
  return res;
};

template <typename T, size_t Dim>
void KMeansNaive<T, Dim>::fit() {
  CentersType new_centers(Dim, this->m_n_clusters);
  std::vector<size_t> cluster_size(this->m_n_clusters);
  this->m_centroids = centersKMeansPP(m_data_points, this->m_n_clusters);
  T err = std::numeric_limits<T>::max();

  while (err > this->m_tol && this->m_n_iter < this->m_max_iter) {
    // Compute new labels
    for (size_t j = 0; j < this->m_n_samples; j++) {
      T best_distance = std::numeric_limits<T>::max();
      for (size_t h = 0; h < this->m_n_clusters; h++) {
        const T distance =
            (m_data_points.col(j) - this->m_centroids.col(h)).squaredNorm();
        if (distance < best_distance) {
          best_distance = distance;
          this->m_labels[j] = h;
        }
      }
    }

    // Compute new centers
    std::fill(cluster_size.begin(), cluster_size.end(), 0);
    new_centers.setZero();
    for (size_t j = 0; j < this->m_n_samples; j++) {
      new_centers.col(this->m_labels[j]) += m_data_points.col(j);
      cluster_size[this->m_labels[j]]++;
    }

    for (size_t j = 0; j < this->m_n_clusters; ++j) {
      if (cluster_size[j] > 0) {
        new_centers.col(j) /= cluster_size[j];
      } else {
        new_centers.col(j) = centersRandomPointPickMap(
            m_data_points, 1, this->m_seed + j * this->m_n_iter);
      }
    }

    // Check and compute exit conditions
    err = (this->m_centroids - new_centers).colwise().norm().sum();
    std::swap(this->m_centroids, new_centers);
    this->m_n_iter++;
    std::cout << "KMeans it: " << this->m_n_iter << " err: " << err
              << std::endl;
  }
};

// template class KMeansNaive<float, 1>;
template class KMeansNaive<float, 2>;
// template class KMeansNaive<float, 3>;
// template class KMeansNaive<double, 1>;
template class KMeansNaive<double, 2>;
template class KMeansNaive<double, 3>;

}  // namespace geometry
}  // namespace vulpes
