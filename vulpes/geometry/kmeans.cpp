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
void ParallelKMeansElkan<T, Dim>::computeHalfCCDistances(const auto& ctrs) {
  // Compute lower triangle (including diagonal) and the copy to lower triangle
  for (size_t i = 0; i < this->m_n_clusters; i++) {
    m_half_cc_distances(i, i) = 0.0;
    for (size_t j = 0; j < i; j++) {
      const auto dij = (ctrs.col(i) - ctrs.col(j)).norm() / 2.0;
      m_half_cc_distances(i, j) = dij;
      m_half_cc_distances(j, i) = dij;
    }
  }
}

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
    err = (this->m_centroids - new_centers).norm();
    std::swap(this->m_centroids, new_centers);
    this->m_n_iter++;
    std::cout << "KMeans it: " << this->m_n_iter << " err: " << err
              << std::endl;
  }
};

template <typename T, size_t Dim>
ParallelKMeansElkan<T, Dim>::ParallelKMeansElkan(
    const Eigen::Matrix<T, Dim, Eigen::Dynamic>& X,
    size_t K,
    size_t max_iter,
    T tol,
    int32_t seed)
    : KMeansBase<T, Dim>(K, max_iter, tol, seed) {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  if (my_rank == 0) {
    this->m_n_samples = X.cols();
  }

  mpi::bcast(this->m_n_samples, 0);

  const int32_t chunck_sz = this->m_n_samples / comm_sz;
  const int32_t last_chunck_sz = this->m_n_samples % comm_sz;
  m_n_local_samples = chunck_sz + ((my_rank < last_chunck_sz) ? 1 : 0);

  m_displacement.resize(comm_sz);
  m_send_count.resize(comm_sz);

  for (int i = 0; i < comm_sz; i++) {
    m_send_count[i] = Dim * (chunck_sz + ((i < last_chunck_sz) ? 1 : 0));
  }

  m_displacement[0] = 0;
  for (int i = 1; i < comm_sz; i++) {
    m_displacement[i] = m_displacement[i - 1] + m_send_count[i - 1];
  }

  m_local_data_points.resize(Dim, m_n_local_samples);

  mpi::scatterv<T>(
      X.data(), m_send_count.data(), m_displacement.data(),
      m_local_data_points.data(), m_n_local_samples * Dim, 0);

  m_label_send_count.resize(comm_sz);
  m_label_displacement.resize(comm_sz);

  for (int32_t i = 0; i < comm_sz; i++) {
    m_label_send_count[i] = chunck_sz + ((i < last_chunck_sz) ? 1 : 0);
  }

  m_label_displacement[0] = 0;
  for (int32_t i = 1; i < comm_sz; i++) {
    m_label_displacement[i] =
        m_label_displacement[i - 1] + m_label_send_count[i - 1];
  }

  // Initialize centers
  this->m_centroids.resize(Dim, this->m_n_clusters);

  if (my_rank == 0) {
    this->m_centroids = centersRandomPointPick<T, Dim>(X, this->m_n_clusters);
    vulpes::mpi::bcast(this->m_centroids.data(), this->m_centroids.size(), 0);
  } else {
    vulpes::mpi::bcast(this->m_centroids.data(), this->m_centroids.size(), 0);
  }

  // Initializing size of the necessary datastructure
  m_new_centroids.resize(Dim, this->m_n_clusters);
  m_half_cc_distances.resize(this->m_n_clusters, this->m_n_clusters);
  m_lower_bounds.resize(m_n_local_samples, this->m_n_clusters);
  m_centroids_shift.resize(this->m_n_clusters);
  m_upper_bounds.resize(m_n_local_samples, 0);
  this->m_labels.resize(m_n_local_samples, 0);

  // Zero initialize where needed
  m_centroids_shift.setZero();
  m_new_centroids.setZero();
  m_half_cc_distances.setZero();
  m_lower_bounds.setZero();

  this->m_n_iter = 0;
};

template <typename T, size_t Dim>
void ParallelKMeansElkan<T, Dim>::fit() {
  const auto my_rank = mpi::rank();

  computeHalfCCDistances(this->m_centroids);
  m_dist_closest_ctr_to_ctr_dist =
      computeClosestCtrToCtrDist<T, Dim>(m_half_cc_distances);

  initializeBounds();

  for (this->m_n_iter = 0; this->m_n_iter < this->m_max_iter;
       this->m_n_iter++) {
    iterate();

    computeHalfCCDistances(m_new_centroids);
    m_dist_closest_ctr_to_ctr_dist =
        computeClosestCtrToCtrDist<T, Dim>(m_half_cc_distances);

    for (size_t i = 0; i < this->m_n_clusters; i++) {
      m_centroids_shift(i) =
          (m_new_centroids.col(i) - this->m_centroids.col(i)).norm();
    }

    for (size_t i = 0; i < this->m_n_local_samples; i++) {
      m_upper_bounds[i] += m_centroids_shift(this->m_labels[i]);

      for (size_t j = 0; j < this->m_n_clusters; j++) {
        m_lower_bounds(i, j) -= m_centroids_shift(j);
        if (m_lower_bounds(i, j) < 0) {
          m_lower_bounds(i, j) = 0;
        }
      }
    }

    const T err = this->m_centroids_shift.squaredNorm();
    std::swap(this->m_centroids, m_new_centroids);

    if (err < this->m_tol) {
      break;
    }
  }

  m_global_labels.resize(this->m_n_samples);

  vulpes::mpi::gatherv(
      this->m_labels.data(), m_n_local_samples, m_global_labels.data(),
      m_label_send_count.data(), m_label_displacement.data(), 0);

  this->m_centroids = m_new_centroids;
}

template <typename T, size_t Dim>
void ParallelKMeansElkan<T, Dim>::iterate() {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  std::vector<size_t> n_local_cluster_elems(this->m_n_clusters, 0),
      n_gloabal_cluster_elems(this->m_n_clusters, 0);
  Eigen::Matrix<T, Dim, Eigen::Dynamic> local_weighted_centers(
      Dim, this->m_n_clusters),
      global_weighted_centers(Dim, this->m_n_clusters);

  local_weighted_centers.setZero();
  global_weighted_centers.setZero();

  std::mt19937 gen(this->m_seed);
  std::uniform_int_distribution<size_t> distribution(
      0, m_local_data_points.cols() - 1);

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    auto& upper_bound = m_upper_bounds[loc_i];
    auto& label = this->m_labels[loc_i];

    if (upper_bound > m_dist_closest_ctr_to_ctr_dist[label]) {
      bool is_bound_tight = false;
      for (size_t j = 0; j < this->m_n_clusters; j++) {
        if (j != label && upper_bound > m_lower_bounds(loc_i, j) &&
            upper_bound > m_half_cc_distances(label, j)) {
          if (!is_bound_tight) {
            upper_bound =
                (m_local_data_points.col(loc_i) - this->m_centroids.col(label))
                    .norm();
            m_lower_bounds(loc_i, label) = upper_bound;
            is_bound_tight = true;
          }

          if (upper_bound > m_lower_bounds(loc_i, j) &&
              upper_bound > m_half_cc_distances(label, j)) {
            const T dist =
                (m_local_data_points.col(loc_i) - this->m_centroids.col(j))
                    .norm();
            m_lower_bounds(loc_i, j) = dist;

            if (dist < upper_bound) {
              upper_bound = dist;
              label = j;
            }
          }
        }
      }
    }
    n_local_cluster_elems[label]++;
    local_weighted_centers.col(label) += m_local_data_points.col(loc_i);
  }

  mpi::reduce(
      n_local_cluster_elems.data(), n_gloabal_cluster_elems.data(),
      this->m_n_clusters, MPI_SUM, 0);
  mpi::reduce(
      local_weighted_centers.data(), global_weighted_centers.data(),
      this->m_n_clusters * Dim, MPI_SUM, 0);

  if (my_rank == 0) {
    for (size_t i = 0; i < this->m_n_clusters; i++) {
      if (n_gloabal_cluster_elems[i] != 0) {
        m_new_centroids.col(i) =
            global_weighted_centers.col(i) / n_gloabal_cluster_elems[i];
      } else {
        m_new_centroids.col(i) = m_local_data_points.col(distribution(gen));
      }
    }
  }

  mpi::bcast(m_new_centroids.data(), this->m_n_clusters * Dim, 0);
};

template <typename T, size_t Dim>
void ParallelKMeansElkan<T, Dim>::initializeBounds() {
  const auto my_rank = vulpes::mpi::rank();
  const auto comm_sz = vulpes::mpi::size();

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    // Asign to the first center
    this->m_labels[loc_i] = 0;
    T min_dist =
        (m_local_data_points.col(loc_i) - this->m_centroids.col(0)).norm();
    m_lower_bounds(loc_i, 0) = min_dist;
    // Check all the others
    for (size_t c = 1; c < this->m_n_clusters; c++) {
      if (min_dist > m_half_cc_distances(this->m_labels[loc_i], c)) {
        const T dist =
            (m_local_data_points.col(loc_i) - this->m_centroids.col(c)).norm();
        m_lower_bounds(loc_i, c) = dist;
        if (dist < min_dist) {
          this->m_labels[loc_i] = c;
          min_dist = dist;
        }
      }
    }
    m_upper_bounds[loc_i] = min_dist;
  }
};

// template class KMeansNaive<float, 1>;
template class KMeansNaive<float, 2>;
// template class KMeansNaive<float, 3>;
// template class KMeansNaive<double, 1>;
template class KMeansNaive<double, 2>;
template class KMeansNaive<double, 3>;

// template class ParallelKMeansElkan<float, 1>;
// template class ParallelKMeansElkan<float, 2>;
// template class ParallelKMeansElkan<float, 3>;
// template class ParallelKMeansElkan<double, 1>;
template class ParallelKMeansElkan<double, 2>;
// template class ParallelKMeansElkan<double, 3>;

}  // namespace geometry
}  // namespace vulpes
