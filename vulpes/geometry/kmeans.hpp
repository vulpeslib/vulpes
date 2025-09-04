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
#include <queue>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief Base class template for KMeans clustering algorithms.
 *
 * This class defines the shared interface and common attributes for all
 * KMeans-based clustering algorithms, such as @c ParallelKMeansElkan and @c
 * KMeansNaive. It provides type definitions, constructors, and accessors for
 * cluster labels, centroids, and algorithm parameters. Derived classes should
 * implement the clustering logic by overriding the pure virtual @c fit()
 * method.
 *
 * @tparam T   Floating point type for the input data (e.g., float, double).
 * @tparam Dim Dimensionality of the input data
 */

template <typename T, size_t Dim>
class KMeansBase {
 public:
  using LabelType = std::vector<size_t>;
  using CentersType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;
  using DataType = Eigen::Map<const CentersType>;

  KMeansBase(size_t k, size_t max_iter = 1e6, T tol = 1e-6, size_t seed = 0)
      : m_fitted(false),
        m_n_clusters(k),
        m_max_iter(max_iter),
        m_tol(tol),
        m_seed(seed),
        m_n_iter(0) {
    m_n_samples = 0;
  };

  KMeansBase() {};

  /**
   * @brief Runs the KMeans clustering algorithm on the input data.
   *
   * This method must be implemented by derived classes. It performs clustering
   * and updates the centroids and labels accordingly.
   */

  virtual void fit() = 0;

  int getIterNum() const { return m_n_iter; };
  T getInertia() const { return m_inertias; };
  const LabelType& getLabels() const { return m_labels; };
  const CentersType& getCentroids() const { return m_centroids; };

 protected:
  bool m_fitted;
  size_t m_n_clusters;
  size_t m_max_iter;
  T m_tol;
  size_t m_seed;
  size_t m_n_samples;
  size_t m_n_iter;
  T m_inertias;
  CentersType m_centroids;
  LabelType m_labels;
};

/**
 * @brief Implementation of the Lloyd algorithm (also known as the naive KMeans)
 * for clustering.
 *
 * This class provides a straightforward implementation of the classic Lloyd's
 * algorithm to solve the KMeans clustering problem. It iteratively assigns each
 * data point to the nearest centroid and updates centroids as the mean of their
 * assigned points, converging to a local minimum of the KMeans objective. The
 * class inherits from @c KMeansBase and uses its interface and types.
 *
 * @tparam T   Floating point type for the input data (e.g., float, double).
 * @tparam Dim Dimensionality of the input data
 */

template <typename T, size_t Dim>
class KMeansNaive : public KMeansBase<T, Dim> {
 public:
  using LabelType = KMeansBase<T, Dim>::LabelType;
  using DataType = KMeansBase<T, Dim>::DataType;
  using CentersType = KMeansBase<T, Dim>::CentersType;

  KMeansNaive(
      DataType x,
      size_t k,
      size_t max_iter = 1e6,
      T tol = 1e-6,
      std::size_t seed = 0)
      : KMeansBase<T, Dim>(k, max_iter, tol, seed), m_data_points(x) {
    assert(x.cols() >= k);
    this->m_n_samples = x.cols();
    this->m_centroids.resize(Dim, k);
    this->m_labels.resize(this->m_n_samples);
  };

  void fit() override;

 private:
  DataType m_data_points;
};

/**
 * @brief Parallel implementation of the Elkan-accelerated KMeans algorithm.
 *
 * This class template implements the Elkan optimization for Lloyd's KMeans
 * algorithm in a parallel (MPI-based) fashion. The Elkan algorithm accelerates
 * KMeans by using the triangle inequality to avoid unnecessary distance
 * computations, significantly improving performance for large datasets and high
 * cluster counts.
 *
 * Parallelization is achieved using MPI: the dataset is distributed across
 * processes, and each process works on a local subset of the data.
 * Communication and synchronization of centroids and labels are handled
 * internally. Before constructing an instance of this class, the user must call
 * @c mpi::init() to initialize the MPI environment.
 *
 * The class inherits from @c KMeansBase and provides the same interface,
 * including the @c fit() method for clustering. Additional methods and members
 * are provided for managing bounds, centroid distances, and distributed data.
 *
 * @tparam T   Floating point type for the input data (e.g., float, double).
 * @tparam Dim Dimensionality of the input data
 */

template <typename T, size_t Dim>
class ParallelKMeansElkan : public KMeansBase<T, Dim> {
 public:
  using LabelType = KMeansBase<T, Dim>::LabelType;
  using CentersType = KMeansBase<T, Dim>::CentersType;
  using DataType = KMeansBase<T, Dim>::DataType;

  using LowerBoundMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using CenterDistancesMatrix =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using UpperBoundVector = std::vector<T>;
  using LocalDataType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;

  ParallelKMeansElkan(
      const Eigen::Matrix<T, Dim, Eigen::Dynamic>& X,
      size_t K,
      size_t max_iter = 1e6,
      T tol = 1e-6,
      int32_t seed = 0);

  void fit() override;
  LabelType getGlobalLabels() { return m_global_labels; }

 private:
  void computeHalfCCDistances(const auto& ctrs);
  void initializeBounds();
  void iterate();
  void iterate_chunck();

 private:
  LocalDataType m_local_data_points;

  CentersType m_new_centroids;

  LowerBoundMatrix m_lower_bounds;
  UpperBoundVector m_upper_bounds;

  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>
      m_half_cc_distances;
  std::vector<T> m_dist_closest_ctr_to_ctr_dist;
  Eigen::Vector<T, Eigen::Dynamic> m_centroids_shift;
  LabelType m_global_labels;
  size_t m_n_local_samples;
  std::vector<int32_t> m_displacement;
  std::vector<int32_t> m_send_count;
  std::vector<int32_t> m_label_displacement;
  std::vector<int32_t> m_label_send_count;
};

// extern template class KMeansNaive<float, 1>;
extern template class KMeansNaive<float, 2>;
// extern template class KMeansNaive<float, 3>;
// extern template class KMeansNaive<double, 1>;
extern template class KMeansNaive<double, 2>;
extern template class KMeansNaive<double, 3>;

// extern template class ParallelKMeansElkan<float, 1>;
// extern template class ParallelKMeansElkan<float, 2>;
// extern template class ParallelKMeansElkan<float, 3>;
// extern template class ParallelKMeansElkan<double, 1>;
extern template class ParallelKMeansElkan<double, 2>;
// extern template class ParallelKMeansElkan<double, 3>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_KMEANS_HPP_
