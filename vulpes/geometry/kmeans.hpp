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

#include "vulpes/utils/mpi_wrappers.hpp"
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

enum class CenterSelect { Current, Old };

template <typename T, int Dim>
Eigen::Matrix<T, Dim, Eigen::Dynamic> CentersRandomPointPick(
    Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>> X,
    size_t K,
    T seed = 0) {
  Eigen::Matrix<T, Dim, Eigen::Dynamic> initialized_centers(Dim, K);

  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, X.cols() - 1);

  for (size_t j = 0; j < K; j++) {
    initialized_centers.col(j) = X.col(dist(gen));
  }

  return initialized_centers;
};

template <typename T, int Dim>
class KMeansBase {
 public:
  using LabelType = std::vector<size_t>;
  using DataType = Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>>;
  using CentersType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;

  static inline T dummy_data[Dim] = {0};

  KMeansBase(DataType x, size_t k, size_t max_iter, T tol = 10e-5, T seed = 0)
      : m_fitted(false),
        m_x(x),
        K(k),
        m_max_iter(max_iter),
        m_tol(tol),
        m_seed(seed),
        m_n_iter(0) {
    m_n_samples = x.cols();
  };

  KMeansBase() : m_x(dummy_data, Dim, 0) {};

  virtual void fit() = 0;

  int getIterNum() const { return m_n_iter; };
  T getInertia() const { return m_inertia; };
  LabelType getLabels() const { return m_labels; };
  CentersType getCentroids() const { return m_centroids; };

 protected:
  bool m_fitted;

  DataType m_x;
  size_t K;
  size_t m_max_iter;
  T m_tol;
  size_t m_seed;
  CentersType m_centers_init;

  size_t m_n_samples;

  size_t m_n_iter;
  T m_inertia;
  CentersType m_centroids;
  LabelType m_labels;

 private:
};

template <typename T, int Dim>
class KMeansNaive : public KMeansBase<T, Dim> {
 public:
  using LabelType = std::vector<size_t>;
  using DataType = Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>>;
  using CentersType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;

  KMeansNaive(DataType x, size_t k, size_t max_iter, T tol = 10e-5, T seed = 0)
      : KMeansBase<T, Dim>(x, k, max_iter, tol, seed) {};

  void fit() override;
};

template <typename T, int Dim>
void KMeansNaive<T, Dim>::fit() {
  size_t i = 0;
  bool converged = false;

  std::vector<size_t> old_labels(this->m_n_samples);
  std::vector<size_t> labels(this->m_n_samples);

  CentersType centers(Dim, this->K);
  CentersType new_centers(Dim, this->K);

  std::vector<size_t> cluster_size(this->K);

  centers = CentersRandomPointPick(this->m_x, this->K);

  T err = std::numeric_limits<T>::max();

  while (err > this->m_tol && i < this->m_max_iter) {
    // Compute new labels

    for (size_t j = 0; j < this->m_n_samples; j++) {
      T best_distance = std::numeric_limits<T>::max();
      T distance;

      for (size_t h = 0; h < this->K; h++) {
        distance = (this->m_x.col(j) - new_centers.col(h)).squaredNorm();

        if (distance < best_distance) {
          best_distance = distance;
          labels[j] = h;
        }
      }
    }

    // Compute new centers

    std::fill(cluster_size.begin(), cluster_size.end(), 0);
    new_centers.setZero();
    for (size_t j = 0; j < this->m_n_samples; j++) {
      new_centers.col(labels[j]) += this->m_x.col(j);
      cluster_size[labels[j]]++;
    }

    for (size_t j = 0; j < this->K; ++j) {
      if (cluster_size[j] > 0) {
        new_centers.col(j) /= cluster_size[j];
      } else {
        // We can also pick a random point
        new_centers.col(j) = this->m_x.col(0);
      }
    }

    // Check and copute exit conditions
    err = (centers - new_centers).norm();
    std::swap(centers, new_centers);
    i++;
  }

  this->m_n_iter = i;
  this->m_centroids = centers;
  this->m_labels = labels;
};

template <typename T, int Dim>
class KMeansElkan : public KMeansBase<T, Dim> {
 public:
  using LabelType = std::vector<size_t>;
  using LowerBoundMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using CenterDistancesMatrix =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using UpperBoundVector = std::vector<T>;
  using CentersType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;
  using DataType = Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>>;

  KMeansElkan(
      DataType x,
      size_t k,
      size_t max_iter,
      T tol,
      T seed,
      size_t n_local_samples,
      std::vector<int> displacements,
      std::vector<int> send_count,
      std::vector<int> lab_displacements,
      std::vector<int> lab_send_count)
      : KMeansBase<T, Dim>(x, k, max_iter, tol, seed),
        m_n_local_samples(n_local_samples),
        m_displacement(displacements),
        m_send_count(send_count),
        m_label_displacement(lab_displacements),
        m_label_send_count(lab_send_count) {
    // Initialize matrices with proper sizes first
    m_centers.resize(Dim, this->K);
    m_new_centers.resize(Dim, this->K);
    m_centers_shift.resize(this->K);
    m_half_cc_distances.resize(this->K, this->K);
    m_lower_bounds.resize(m_n_local_samples, this->K);
    m_upper_bounds.resize(m_n_local_samples);
    m_labels.resize(m_n_local_samples);
    m_old_labels.resize(m_n_local_samples);

    // Zero initialize where needed
    m_new_centers.setZero();
    m_half_cc_distances.setZero();
    m_lower_bounds.setZero();
  };

  void fit() override;
  LabelType getGlobalLabels() { return m_global_labels; }

 private:
  template <CenterSelect center_s>
  void computeHalfCCDistances();
  void initializeBounds();
  void iterate();
  void iterate_chunck();

 private:
  CentersType m_centers;
  CentersType m_new_centers;

  LabelType m_old_labels;
  LabelType m_labels;

  LowerBoundMatrix m_lower_bounds;
  UpperBoundVector m_upper_bounds;

  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>
      m_half_cc_distances;
  std::vector<T> m_dist_closest_ctr_to_ctr_dist;
  Eigen::Vector<T, Eigen::Dynamic> m_centers_shift;
  LabelType m_global_labels;
  size_t m_n_local_samples;
  std::vector<int> m_displacement;
  std::vector<int> m_send_count;
  std::vector<int> m_label_displacement;
  std::vector<int> m_label_send_count;
};

template <typename T, int Dim>
std::vector<T> computeClosestCtrToCtrDist(
    const Eigen::Matrix<T, Dim, -1>& mat) {
  const auto n_cols = mat.cols();
  std::vector<T> res(n_cols);
  auto it = mat.data();

  T smallest = std::numeric_limits<T>::max(),
    second_smallest = std::numeric_limits<T>::max();

  // Verify matrix layout
  static_assert(
      !std::decay_t<decltype(mat)>::IsRowMajor,
      "computeClosestCtrCtr input matrix must be column-major");
  assert(
      mat.cols() == mat.rows() &&
      "computeClosestCtrCtr admits only square matrices");

  for (size_t i = 0; i < n_cols; i++) {
    for (size_t j = 0; j < n_cols; j++) {
      if (*it < second_smallest) {
        if (*it < smallest) {
          second_smallest = smallest;
          smallest = *it;
        } else {
          second_smallest = *it;
        }
      }
          it++;
    }

    res[i] = second_smallest;
    smallest = std::numeric_limits<T>::max();
    second_smallest = std::numeric_limits<T>::max();

  }
  return res;
};

template <typename T, int Dim>
template <CenterSelect center_s>
void KMeansElkan<T, Dim>::computeHalfCCDistances() {
  const auto& ctrs =
      (center_s == CenterSelect::Current) ? m_centers : m_new_centers;

  // Compute lower triangle (including diagonal)
  for (size_t i = 0; i < this->K; i++) {
    for (size_t j = 0; j <= i; j++) {
      m_half_cc_distances(i, j) =
          (ctrs.col(i) - ctrs.col(j)).squaredNorm() / 2.0;
    }
  }

  // Copy the upper triangle
  for (size_t i = 0; i < this->K; i++) {
    for (size_t j = i + 1; j < this->K; j++) {
      m_half_cc_distances(i, j) = m_half_cc_distances(j, i);
    }
  }
}

template <typename T, int Dim>
void KMeansElkan<T, Dim>::fit() {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  // Initialize centers
  if (my_rank == 0) {
    m_centers = CentersRandomPointPick(this->m_x, this->K);
    vulpes::mpi::bcast(m_centers.data(), Dim * this->K, 0);
  } else {
    vulpes::mpi::bcast(m_centers.data(), Dim * this->K, 0);
  }

  // Expensive calls!
  computeHalfCCDistances<CenterSelect::Current>();
  m_new_centers.setZero();
  m_dist_closest_ctr_to_ctr_dist = computeClosestCtrToCtrDist(m_half_cc_distances);

  initializeBounds();

  size_t it;
  for (it = 0; it < this->m_max_iter; it++) {
    iterate();

    computeHalfCCDistances<CenterSelect::Old>();
    m_dist_closest_ctr_to_ctr_dist = computeClosestCtrToCtrDist(m_half_cc_distances);

    for (size_t i = 0; i < this->K; i++) {
      m_centers_shift(i) =
          (m_new_centers.col(i) - m_centers.col(i)).squaredNorm();
    }

    for (size_t i = 0; i < this->K; i++) {
      m_upper_bounds[i] += m_centers_shift(i);
    }

    for (size_t i = 0; i < m_n_local_samples; i++) {
      for (size_t j = 0; j < this->K; j++) {
        m_lower_bounds(i, j) += m_centers_shift(j);
      }
    }

    T err = this->m_centers_shift.squaredNorm();
    std::swap(m_centers, m_new_centers);

    if (err < this->m_tol) {
      std::cout << "Tol exit!" << std::endl;
      break;
    }

    m_old_labels = m_labels;  // Useless
  }
  // We can add an attribute

  T min_distance;
  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    min_distance = std::numeric_limits<T>::max();
    for (size_t j = 0; j < this->K; j++) {
      T current_dist =
          (this->m_x.col(loc_i) - m_new_centers.col(j)).squaredNorm();
      if (current_dist < min_distance) {
        min_distance = current_dist;
        m_labels[loc_i] = j;
      }
    }
  }

  // Resize global labels vector only on root
  if (my_rank == 0) {
    size_t total_samples = 0;
    for (const auto& count : m_send_count) {
      total_samples += count;
    }
    total_samples /= Dim;
    m_global_labels.resize(total_samples);
  }

  // Gather labels using MPI wrapper instead of direct MPI call
  vulpes::mpi::gatherv(
      m_labels.data(), m_n_local_samples, m_global_labels.data(),
      m_label_send_count.data(), m_label_displacement.data(), 0);

  this->m_centroids = m_new_centers;
  this->m_n_iter = it;
}

template <typename T, int Dim>
void KMeansElkan<T, Dim>::iterate() {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  T upper_bound;
  T dist;
  bool is_bound_tight;
  size_t label;

  std::vector<size_t> n_local_cluster_elems(this->K, 0),
      n_gloabal_cluster_elems(this->K, 0);
  Eigen::Matrix<T, Dim, Eigen::Dynamic> local_weighted_centers(Dim, this->K),
      global_weighted_centers(Dim, this->K);

  local_weighted_centers.setZero();
  global_weighted_centers.setZero();

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    upper_bound = m_upper_bounds[loc_i];
    label = m_labels[loc_i];
    is_bound_tight = false;

    if (upper_bound > m_dist_closest_ctr_to_ctr_dist[label]) {
      for (size_t j = 0; j < this->K; j++) {
        if (j != label && upper_bound > m_lower_bounds(loc_i, j) &&
            upper_bound > m_half_cc_distances(label, j)) {
          if (!is_bound_tight) {
            upper_bound =
                (this->m_x.col(loc_i) - m_centers.col(label)).squaredNorm();
            m_lower_bounds(loc_i, label) = upper_bound;
            is_bound_tight = true;
          }

          if (upper_bound > m_lower_bounds(loc_i, j) &&
              upper_bound > m_half_cc_distances(label, j)) {
            dist = (this->m_x.col(loc_i) - m_centers.col(j)).squaredNorm();
            m_lower_bounds(loc_i, j) = dist;

            if (dist < upper_bound) {
              upper_bound = dist;
              label = j;
            }
          }
        }
      }
      m_labels[loc_i] = label;
      m_upper_bounds[loc_i] = upper_bound;
    }
    n_local_cluster_elems[label]++;
    local_weighted_centers.col(label) += this->m_x.col(loc_i);
  }

  mpi::reduce(
      n_local_cluster_elems.data(), n_gloabal_cluster_elems.data(), this->K,
      MPI_SUM, 0);
  mpi::reduce(
      local_weighted_centers.data(), global_weighted_centers.data(),
      this->K * Dim, MPI_SUM, 0);

  if (my_rank == 0) {
    for (size_t i = 0; i < this->K; i++) {
      if (n_gloabal_cluster_elems[i] != 0) {
        m_new_centers.col(i) =
            global_weighted_centers.col(i) / n_gloabal_cluster_elems[i];
      } else {
        std::mt19937 gen(this->m_seed);
        std::uniform_int_distribution<size_t> dist(0, this->m_x.cols() - 1);
        m_new_centers.col(i) = this->m_x.col(dist(gen));
      }
    }
  }

  mpi::bcast(m_new_centers.data(), this->K * Dim, 0);
};

template <typename T, int Dim>
void KMeansElkan<T, Dim>::initializeBounds() {
  const auto my_rank = vulpes::mpi::rank();
  const auto comm_sz = vulpes::mpi::size();

  T min_dist, dist;

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    // Asign to the first center
    m_labels[loc_i] = 0;
    min_dist = (this->m_x.col(loc_i) - m_centers.col(0)).squaredNorm();
    m_upper_bounds[loc_i] = min_dist;
    // Check all the others
    for (size_t c = 1; c < this->K; c++) {
      if (m_upper_bounds[loc_i] > m_half_cc_distances(m_labels[loc_i], c)) {
        dist = (this->m_x.col(loc_i) - m_centers.col(c)).squaredNorm();
        m_lower_bounds(loc_i, c) = dist;
        if (dist < min_dist) {
          m_labels[loc_i] = c;
          min_dist = dist;
          m_upper_bounds[loc_i] = min_dist;
        }
      }
    }
  }
};

template <typename T, int Dim>
std::pair<std::vector<size_t>, Eigen::Matrix<T, Dim, Eigen::Dynamic>>
parallelFit(
    const Eigen::Matrix<T, Dim, Eigen::Dynamic>& X,
    size_t K,
    size_t max_iter,
    T tol,
    int seed) {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  int n_samples = 0;

  if (my_rank == 0) {
    n_samples = X.cols();
  }

  mpi::bcast(n_samples, 0);

  size_t chunck_sz = n_samples / comm_sz;
  size_t last_chunck_sz = n_samples % comm_sz;
  size_t n_local_samples = chunck_sz + ((my_rank < last_chunck_sz) ? 1 : 0);

  Eigen::Matrix<T, Dim, Eigen::Dynamic> local_X;
  local_X.resize(Dim, n_local_samples);

  std::vector<int> displacement(comm_sz);
  std::vector<int> send_count(comm_sz);

  for (int i = 0; i < comm_sz; i++) {
    send_count[i] = Dim * n_local_samples;
  }

  displacement[0] = 0;
  for (int i = 1; i < comm_sz; i++) {
    displacement[i] = displacement[i - 1] + send_count[i - 1];
  }

  mpi::scatterv<T>(
      X.data(), send_count.data(), displacement.data(), local_X.data(),
      n_local_samples * Dim, 0);

  std::vector<int> lab_send_count(comm_sz);
  std::vector<int> lab_displacement(comm_sz);

  for (int i = 0; i < comm_sz; i++) {
    lab_send_count[i] = chunck_sz + ((i < last_chunck_sz) ? 1 : 0);
  }

  lab_displacement[0] = 0;
  for (int i = 1; i < comm_sz; i++) {
    lab_displacement[i] = lab_displacement[i - 1] + lab_send_count[i - 1];
  }

  KMeansElkan<T, Dim> kmeans(
      {local_X.data(), local_X.rows(), local_X.cols()}, K, max_iter, tol, 0,
      n_local_samples, displacement, send_count, lab_displacement,
      lab_send_count);

  kmeans.fit();

  if (my_rank == 0) {
    return std::make_pair(kmeans.getGlobalLabels(), kmeans.getCentroids());
  } else {
    return std::make_pair(
        std::vector<size_t>{},  // Empty vector
        Eigen::Matrix<T, Dim, Eigen::Dynamic>(
            Dim, 0)  // Empty matrix with 0 columns
    );
  }
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_KMEANS_HPP_
