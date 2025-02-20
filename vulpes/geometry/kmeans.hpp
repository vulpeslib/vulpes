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

#ifndef VULPES_GEOMETRY_KMEANS_HPP_
#define VULPES_GEOMETRY_KMEANS_HPP_

#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Dense>

namespace vulpes {
namespace geometry {

/**
 * @brief Performs K-means clustering on the given dataset.
 *
 * @tparam T The data type (e.g., float, double) used for computations.
 * @tparam Size The fixed dimensionality of the data points.
 * @param data The input dataset as an Eigen::Map to a matrix of size (Size x
 * dynamic columns).
 * @param k The number of clusters to partition the data into.
 * @param toll The convergence tolerance for centroid updates (default is 10 *
 * machine epsilon for T).
 * @param max_iters The maximum number of iterations to perform (default is
 * 100).
 * @param seed The seed for random centroid initialization (default is 0).
 * @return A pair consisting of:
 *         - A vector of size_t representing the cluster assignment for each
 * data point.
 *         - An Eigen::Matrix of size (Size x k) containing the final cluster
 * centroids.
 */
template <typename T, int Size>
std::pair<std::vector<size_t>, Eigen::Matrix<T, Size, -1>> kmeans(
    Eigen::Map<const Eigen::Matrix<T, Size, Eigen::Dynamic>> data,
    size_t k,
    T toll = 10 * std::numeric_limits<T>::epsilon(),
    size_t max_iters = 100,
    size_t seed = 0) {
  size_t num_points = data.cols();
  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, num_points - 1);

  Eigen::Matrix<T, Size, -1> centroids(k);
  Eigen::Matrix<T, Size, -1> new_centroids(k);
  std::vector<size_t> cluster_sizes(k, 0);
  std::vector<size_t> cluster_assignment(num_points);
  for (size_t i = 0; i < k; ++i) {
    centroids.col(i) = data.col(dist(gen));
  }

  T err = std::numeric_limits<T>::max();
  size_t iter = 0;
  while ((err > toll) && (iter < max_iters)) {
    for (size_t i = 0; i < num_points; ++i) {
      T best_distance = std::numeric_limits<T>::max();
      for (size_t j = 0; j < k; ++j) {
        const T distance = (data.col(i) - centroids.col(j)).squaredNorm();
        if (distance < best_distance) {
          best_distance = distance;
          cluster_assignment[i] = j;
        }
      }
    }

    std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);
    new_centroids.setZero();
    for (size_t i = 0; i < num_points; ++i) {
      size_t cluster = cluster_assignment[i];
      new_centroids.col(cluster) += data.col(i);
      ++cluster_sizes[cluster];
    }

    for (size_t j = 0; j < k; ++j) {
      if (cluster_sizes[j] > 0) {
        new_centroids.col(j) /= cluster_sizes[j];
      } else {
        new_centroids.col(j) = data.col(dist(gen));
      }
    }

    err = (centroids - new_centroids).norm();
    std::swap(centroids, new_centroids);
    ++iter;
  }

  return {cluster_assignment, centroids};
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_KMEANS_HPP_
