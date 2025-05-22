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

// NOTE: TODO: if the template class has template arguments that are easily
//       known (like this case, Dim = 1, 2, 3, T = double, float). Prefer to
//       separate the code in hpp/cpp see for e.g. the cell.hpp or mesh_*d.hpp
//       classes. In these cases you use explicit instantiation at the end of
//       the cpp file and indicate its presence with the `extern` keywork at the
//       end of the hpp file.

enum class CenterSelect { Current, Old };

// NOTE: for convention Dim we use size_t
// NOTE: functions have camelCase (first letter in lower)
// NOTE: TODO: try to always use integers with fixed bit sizes e.g., int32_t
template <typename T, size_t Dim>
Eigen::Matrix<T, Dim, Eigen::Dynamic> centersRandomPointPick(
    Eigen::Map<const Eigen::Matrix<T, Dim, Eigen::Dynamic>> X,
    size_t K,
    // NOTE: the seed should be an integer
    size_t seed = 0) {
  Eigen::Matrix<T, Dim, Eigen::Dynamic> initialized_centers(Dim, K);

  std::mt19937 gen(seed);
  std::uniform_int_distribution<size_t> dist(0, X.cols() - 1);

  for (size_t j = 0; j < K; j++) {
    initialized_centers.col(j) = X.col(dist(gen));
  }

  return initialized_centers;
};

template <typename T, size_t Dim>
class KMeansBase {
 public:
  using LabelType = std::vector<size_t>;
  using CentersType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;
  using DataType = Eigen::Map<const CentersType>;

  KMeansBase(
      DataType x, size_t k, size_t max_iter, T tol = 10e-5, size_t seed = 0)
      : m_fitted(false),
        m_data_points(x),
        m_num_clusters(k),
        m_max_iter(max_iter),
        m_tol(tol),
        m_seed(seed),
        m_n_iter(0) {
    m_n_samples = x.cols();
  };

  KMeansBase() : m_data_points(nullptr, Dim, 0) {};

  virtual void fit() = 0;

  int getIterNum() const { return m_n_iter; };
  T getInertia() const { return m_inertia; };
  // NOTE: return const reference to avoid copy
  const LabelType& getLabels() const { return m_labels; };
  const CentersType& getCentroids() const { return m_centroids; };

 protected:
  bool m_fitted;

  // NOTE: use names that are more explicative than `m_x`
  DataType m_data_points;
  size_t m_num_clusters;
  size_t m_max_iter;
  T m_tol;
  size_t m_seed;
  size_t m_n_samples;
  size_t m_n_iter;
  T m_inertia;
  CentersType m_centroids;
  LabelType m_labels;
};

template <typename T, size_t Dim>
class KMeansNaive : public KMeansBase<T, Dim> {
 public:
  // NOTE: define types using the base class
  //       in this way you can only change them in the base class
  //       and they propagate
  using LabelType = KMeansBase<T, Dim>::LabelType;
  using DataType = KMeansBase<T, Dim>::DataType;
  using CentersType = KMeansBase<T, Dim>::CentersType;

  KMeansNaive(
      DataType x,
      size_t k,
      size_t max_iter,
      T tol = 10e-5,
      std::size_t seed = 0)
      : KMeansBase<T, Dim>(x, k, max_iter, tol, seed) {};

  void fit() override;
};

template <typename T, size_t Dim>
void KMeansNaive<T, Dim>::fit() {
  this->m_n_iter = 0;
  // NOTE: avoid evitables copies, work direcly on members
  this->m_labels.resize(this->m_n_samples);
  // NOTE: put together initialization and declaration if possible
  this->m_centroids =
      centersRandomPointPick<T, Dim>(this->m_data_points, this->m_num_clusters);
  CentersType new_centers(Dim, this->m_num_clusters);
  std::vector<size_t> cluster_size(this->m_num_clusters);
  T err = std::numeric_limits<T>::max();
  while (err > this->m_tol && this->m_n_iter < this->m_max_iter) {
    // Compute new labels
    for (size_t j = 0; j < this->m_n_samples; j++) {
      T best_distance = std::numeric_limits<T>::max();
      for (size_t h = 0; h < this->m_num_clusters; h++) {
        // NOTE: minimize the scope of the variables (for `distance`)
        // NOTE: the distance is computed with respect to the old centers
        //       the new one contain the old old after the swap
        const T distance =
            (this->m_data_points.col(j) - this->m_centroids.col(h))
                .squaredNorm();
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
      new_centers.col(this->m_labels[j]) += this->m_data_points.col(j);
      cluster_size[this->m_labels[j]]++;
    }

    for (size_t j = 0; j < this->m_num_clusters; ++j) {
      if (cluster_size[j] > 0) {
        new_centers.col(j) /= cluster_size[j];
      } else {
        // We can also pick a random point
        new_centers.col(j) = this->m_data_points.col(0);
      }
    }

    // Check and compute exit conditions
    err = (this->m_centroids - new_centers).norm();
    std::swap(this->m_centroids, new_centers);
    this->m_n_iter++;
  }
};

template <typename T, size_t Dim>
class KMeansElkan : public KMeansBase<T, Dim> {
 public:
  using LabelType = KMeansBase<T, Dim>::LabelType;
  using CentersType = KMeansBase<T, Dim>::CentersType;
  using DataType = KMeansBase<T, Dim>::DataType;

  using LowerBoundMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using CenterDistancesMatrix =
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using UpperBoundVector = std::vector<T>;

  KMeansElkan(
      DataType x,
      size_t k,
      size_t max_iter,
      T tol,
      size_t seed,
      size_t n_local_samples,
      // NOTE: pass object always as const & if their size is larger than 64bit
      // NOTE: TODO: I would hide the explicit necessity of these vectors from
      //       the user bring the `parallelFit` function inside the constructor
      //       and remove these from here
      const std::vector<int>& displacements,
      const std::vector<int>& send_count,
      const std::vector<int>& lab_displacements,
      const std::vector<int>& lab_send_count)
      : KMeansBase<T, Dim>(x, k, max_iter, tol, seed),
        m_n_local_samples(n_local_samples),
        m_displacement(displacements),
        m_send_count(send_count),
        m_label_displacement(lab_displacements),
        m_label_send_count(lab_send_count) {
    // Initialize matrices with proper sizes first
    m_centers.resize(Dim, this->m_num_clusters);
    m_new_centers.resize(Dim, this->m_num_clusters);
    m_centers_shift.resize(this->m_num_clusters);
    m_half_cc_distances.resize(this->m_num_clusters, this->m_num_clusters);
    m_lower_bounds.resize(m_n_local_samples, this->m_num_clusters);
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
  void computeHalfCCDistances(const auto& ctrs);
  void initializeBounds();
  void iterate();
  void iterate_chunck();

 private:
  // NOTE: TODO: we already have `m_centroids` in the base class
  //       are these really needed?
  CentersType m_centers;
  CentersType m_new_centers;

  LabelType m_old_labels;
  LabelType m_labels;

  LowerBoundMatrix m_lower_bounds;
  UpperBoundVector m_upper_bounds;

  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>
      m_half_cc_distances;
  std::vector<T> m_dist_closest_ctr_to_ctr;
  Eigen::Vector<T, Eigen::Dynamic> m_centers_shift;
  LabelType m_global_labels;
  size_t m_n_local_samples;
  std::vector<int> m_displacement;
  std::vector<int> m_send_count;
  std::vector<int> m_label_displacement;
  std::vector<int> m_label_send_count;
};


// NOTE: TODO: I think something in this function is wrong.
//       You use it by passing `m_half_cc_distances`, which is a square matrix
//       with fully dynamic size (# clusters, # clustes), instead the argument 
//       here has a static number of rows equal to Dim
template <typename T, size_t Dim>
std::vector<T> computeClosestCtrToCtr(const Eigen::Matrix<T, Dim, -1>& cc_mat) {
  // NOTE: this copy is not usefull, we are not changing the contents of cc_mat
  // auto mat = c_mat;
  const auto n_cols = mat.cols();
  // NOTE: we initialze it with max, so that we can find the minimum in place
  std::vector<T> res(n_cols, std::numeric_limits<T>::max());
  // auto row_begin = mat.data();

  // Verify matrix layout
  static_assert(
      !std::decay_t<decltype(mat)>::IsRowMajor, "Matrix must be column-major");
  assert(
      mat.cols() == mat.rows() &&
      "computeClosestCtrCtr admits only square matrices");
  
  // NOTE: use integers types of the same types in the loop
  //       Here the size of the matrix is given in the `Eigen::Index`
  for (Eigen::Index i = 0; i < n_cols; i++) {
    // NOTE: std::nth_element is a very nice function from the std
    //       library and in many applications like this one is useful.
    //       However, here we know where the minimum is!
    //       We can just skip it in a linear search.
    // std::nth_element(row_begin, row_begin + 1, row_begin + n_cols);
    // res[i] = *(row_begin + 1);
    // row_begin += n_cols;
    for(Eigen::Index j = 0; j < n_cols; ++j) {
      if(i != j) {
        res[i] = std::min(res[i], cc_mat(i, j));
      }
    }
  }

  return res;
};

// NOTE: this template policy function is a really nice idea
//       However in this case I would avoid it, since it makes sense
//       if the function is called at least million of times per second
//       In particular, here I would prefer to pass a const reference to
//       the centers instead of adding this template argument
template <typename T, size_t Dim>
// template <CenterSelect center_s>
void KMeansElkan<T, Dim>::computeHalfCCDistances(const auto& ctrs) {
  // const auto& ctrs =
  //     (center_s == CenterSelect::Current) ? m_centers : m_new_centers;

  // Compute lower triangle (including diagonal)
  for (size_t i = 0; i < this->m_num_clusters; i++) {
    // NOTE: if i == j then the distance is zero, set it and remove the equal
    m_half_cc_distances(i, i) = 0.0;
    for (size_t j = 0; j < i; j++) {
      const auto dij = (ctrs.col(i) - ctrs.col(j)).squaredNorm() / 2.0;
      m_half_cc_distances(i, j) = dij;
      m_half_cc_distances(j, i) = dij;
    }
  }

  // NOTE: you can do this in one loop (less code). see above
  // // Copy the upper triangle
  // for (size_t i = 0; i < this->m_num_clusters; i++) {
  //   for (size_t j = i + 1; j < this->m_num_clusters; j++) {
  //     m_half_cc_distances(i, j) = m_half_cc_distances(j, i);
  //   }
  // }
}

template <typename T, size_t Dim>
void KMeansElkan<T, Dim>::fit() {
  const auto my_rank = mpi::rank();

  // Initialize centers
  if (my_rank == 0) {
    m_centers = centersRandomPointPick<T, Dim>(
        this->m_data_points, this->m_num_clusters);
    // NOTE: if you use size, you are sure the size is correct!
    vulpes::mpi::bcast(m_centers.data(), m_centers.size(), 0);
  } else {
    vulpes::mpi::bcast(m_centers.data(), m_centers.size(), 0);
  }

  // Expensive calls!
  computeHalfCCDistances(m_centers);
  m_new_centers.setZero();
  m_dist_closest_ctr_to_ctr =
      computeClosestCtrToCtr<T, Dim>(m_half_cc_distances);

  initializeBounds();

  // NOTE: use directly members of the class (or their reference) when possible
  for (this->m_n_iter = 0; this->m_n_iter < this->m_max_iter;
       this->m_n_iter++) {
    iterate();

    computeHalfCCDistances(m_new_centers);
    m_dist_closest_ctr_to_ctr =
        computeClosestCtrToCtr<T, Dim>(m_half_cc_distances);

    for (size_t i = 0; i < this->m_num_clusters; i++) {
      // NOTE: TODO: be really carefull here, you are using the norm squared,
      //       which I think is wrong since you want the Euclidean distance.
      //       It is fine to use the squared distance if you want to find the
      //       minimal distance (like in the naive iteration, line 149 of this
      //       file), however here you use it to update the bounds and the
      //       centers. Beware that this happens in many points see:
      //       https://github.com/scikit-learn/scikit-learn/blob/98ed9dc73a86f5f11781a0e21f24c8f47979ec67/sklearn/cluster/_k_means_common.pyx#L311
      m_centers_shift(i) =
          (m_new_centers.col(i) - m_centers.col(i)).squaredNorm();
    }

    for (size_t i = 0; i < this->m_num_clusters; i++) {
      m_upper_bounds[i] += m_centers_shift(i);
    }

    for (size_t i = 0; i < m_n_local_samples; i++) {
      for (size_t j = 0; j < this->m_num_clusters; j++) {
        m_lower_bounds(i, j) += m_centers_shift(j);
      }
    }
    // NOTE: put const when possible
    const T err = this->m_centers_shift.squaredNorm();
    std::swap(m_centers, m_new_centers);

    if (err < this->m_tol) {
      std::cout << "Tol exit!" << std::endl;
      break;
    }

    m_old_labels = m_labels;
  }
  // We can add an attribute

  T min_distance;
  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    min_distance = std::numeric_limits<T>::max();
    for (size_t j = 0; j < this->m_num_clusters; j++) {
      T current_dist =
          (this->m_data_points.col(loc_i) - m_new_centers.col(j)).squaredNorm();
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
}

template <typename T, size_t Dim>
void KMeansElkan<T, Dim>::iterate() {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  // NOTE: minimize the scope of variables in static memory
  // T upper_bound;
  // T dist;
  // bool is_bound_tight;
  // size_t label;

  std::vector<size_t> n_local_cluster_elems(this->m_num_clusters, 0),
      n_gloabal_cluster_elems(this->m_num_clusters, 0);
  Eigen::Matrix<T, Dim, Eigen::Dynamic> local_weighted_centers(
      Dim, this->m_num_clusters),
      global_weighted_centers(Dim, this->m_num_clusters);

  local_weighted_centers.setZero();
  global_weighted_centers.setZero();

  // NOTE: it is not cheap to initialize this objects
  //       we put them in an outer scope
  std::mt19937 gen(this->m_seed);
  std::uniform_int_distribution<size_t> distribution(
      0, this->m_data_points.cols() - 1);

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    // NOTE: you can take the reference to the object to avoid
    //       assigning to them again the value later
    auto& upper_bound = m_upper_bounds[loc_i];
    auto& label = m_labels[loc_i];
    bool is_bound_tight = false;

    if (upper_bound > m_dist_closest_ctr_to_ctr[label]) {
      for (size_t j = 0; j < this->m_num_clusters; j++) {
        if (j != label && upper_bound > m_lower_bounds(loc_i, j) &&
            upper_bound > m_half_cc_distances(label, j)) {
          if (!is_bound_tight) {
            upper_bound =
                (this->m_data_points.col(loc_i) - m_centers.col(label))
                    .squaredNorm();
            m_lower_bounds(loc_i, label) = upper_bound;
            is_bound_tight = true;
          }

          if (upper_bound > m_lower_bounds(loc_i, j) &&
              upper_bound > m_half_cc_distances(label, j)) {
            const T dist = (this->m_data_points.col(loc_i) - m_centers.col(j))
                               .squaredNorm();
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
    local_weighted_centers.col(label) += this->m_data_points.col(loc_i);
  }

  mpi::reduce(
      n_local_cluster_elems.data(), n_gloabal_cluster_elems.data(),
      this->m_num_clusters, MPI_SUM, 0);
  mpi::reduce(
      local_weighted_centers.data(), global_weighted_centers.data(),
      this->m_num_clusters * Dim, MPI_SUM, 0);

  if (my_rank == 0) {
    for (size_t i = 0; i < this->m_num_clusters; i++) {
      if (n_gloabal_cluster_elems[i] != 0) {
        m_new_centers.col(i) =
            global_weighted_centers.col(i) / n_gloabal_cluster_elems[i];
      } else {
        m_new_centers.col(i) = this->m_data_points.col(distribution(gen));
      }
    }
  }

  mpi::bcast(m_new_centers.data(), this->m_num_clusters * Dim, 0);
};

template <typename T, size_t Dim>
void KMeansElkan<T, Dim>::initializeBounds() {
  const auto my_rank = vulpes::mpi::rank();
  const auto comm_sz = vulpes::mpi::size();

  // NOTE: minimize the scope of the variables
  // T min_dist, dist;

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    // Asign to the first center
    m_labels[loc_i] = 0;
    T min_dist =
        (this->m_data_points.col(loc_i) - m_centers.col(0)).squaredNorm();
    m_upper_bounds[loc_i] = min_dist;
    // Check all the others
    for (size_t c = 1; c < this->m_num_clusters; c++) {
      if (m_upper_bounds[loc_i] > m_half_cc_distances(m_labels[loc_i], c)) {
        const T dist =
            (this->m_data_points.col(loc_i) - m_centers.col(c)).squaredNorm();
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

// NOTE: TODO: integrate this call inside the class for the kmeans
//       From a design point of view I think this makes the usage
//       of kmeans less clear from the perspective of the user
//       since it can be called both from a class and a function
template <typename T, size_t Dim>
std::pair<std::vector<size_t>, Eigen::Matrix<T, Dim, Eigen::Dynamic>>
parallelFit(
    const Eigen::Matrix<T, Dim, Eigen::Dynamic>& X,
    size_t K,
    size_t max_iter,
    T tol,
    size_t seed) {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  int n_samples = 0;

  if (my_rank == 0) {
    n_samples = X.cols();
  }

  mpi::bcast(n_samples, 0);

  // NOTE: use constant when possible
  const size_t chunck_sz = n_samples / comm_sz;
  const size_t last_chunck_sz = n_samples % comm_sz;
  const size_t n_local_samples =
      chunck_sz + ((my_rank < last_chunck_sz) ? 1 : 0);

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
