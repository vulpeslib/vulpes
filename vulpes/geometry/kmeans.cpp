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

#include "kmeans.hpp"

namespace vulpes {
namespace geometry {
// NOTE: TODO: I think something in this function is wrong.
//       You use it by passing `m_half_cc_distances`, which is a square matrix
//       with fully dynamic size (# clusters, # clustes), instead the argument
//       here has a static number of rows equal to Dim

// NOTE: TODO: integrate this call inside the class for the kmeans
//       From a design point of view I think this makes the usage
//       of kmeans less clear from the perspective of the user
//       since it can be called both from a class and a function

/*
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

  ParallelKMeansElkan<T, Dim> kmeans(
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
*/

template <typename T, int Dim>
std::vector<T> computeClosestCtrToCtrDist(
    const Eigen::Matrix<T, Dim, -1>& mat) {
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

// NOTE: this template policy function is a really nice idea
//       However in this case I would avoid it, since it makes sense
//       if the function is called at least million of times per second
//       In particular, here I would prefer to pass a const reference to
//       the centers instead of adding this template argument
template <typename T, size_t Dim>
// template <CenterSelect center_s>
void ParallelKMeansElkan<T, Dim>::computeHalfCCDistances(const auto& ctrs) {
  // const auto& ctrs =
  //     (center_s == CenterSelect::Current) ? m_centers : m_new_centers;

  // Compute lower triangle (including diagonal)
  for (size_t i = 0; i < this->m_n_clusters; i++) {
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
  // for (size_t i = 0; i < this->m_n_clusters; i++) {
  //   for (size_t j = i + 1; j < this->m_n_clusters; j++) {
  //     m_half_cc_distances(i, j) = m_half_cc_distances(j, i);
  //   }
  // }
}

template <typename T, size_t Dim>
void ParallelKMeansElkan<T, Dim>::fit() {
  const auto my_rank = mpi::rank();

  // Initialize centers
  if (my_rank == 0) {
    m_centers =
        centersRandomPointPick<T, Dim>(m_local_data_points, this->m_n_clusters);
    // NOTE: if you use size, you are sure the size is correct!
    vulpes::mpi::bcast(m_centers.data(), m_centers.size(), 0);
  } else {
    vulpes::mpi::bcast(m_centers.data(), m_centers.size(), 0);
  }

  // Expensive calls!
  computeHalfCCDistances(m_centers);
  m_new_centers.setZero();
  m_dist_closest_ctr_to_ctr_dist =
      computeClosestCtrToCtrDist(m_half_cc_distances);

  initializeBounds();

  // NOTE: use directly members of the class (or their reference) when possible
  for (this->m_n_iter = 0; this->m_n_iter < this->m_max_iter;
       this->m_n_iter++) {
    iterate();

    computeHalfCCDistances(m_new_centers);
    m_dist_closest_ctr_to_ctr_dist =
        computeClosestCtrToCtrDist(m_half_cc_distances);

    for (size_t i = 0; i < this->m_n_clusters; i++) {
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

    for (size_t i = 0; i < this->m_n_clusters; i++) {
      m_upper_bounds[i] += m_centers_shift(i);
    }

    for (size_t i = 0; i < m_n_local_samples; i++) {
      for (size_t j = 0; j < this->m_n_clusters; j++) {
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

  }
  // We can add an attribute

  T min_distance;
  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    min_distance = std::numeric_limits<T>::max();
    for (size_t j = 0; j < this->m_n_clusters; j++) {
      T current_dist =
          (m_local_data_points.col(loc_i) - m_new_centers.col(j)).squaredNorm();
      if (current_dist < min_distance) {
        min_distance = current_dist;
        this->m_labels[loc_i] = j;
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
      this->m_labels.data(), m_n_local_samples, m_global_labels.data(),
      m_label_send_count.data(), m_label_displacement.data(), 0);

  this->m_centroids = m_new_centers;
}

template <typename T, size_t Dim>
void ParallelKMeansElkan<T, Dim>::iterate() {
  const auto my_rank = mpi::rank();
  const auto comm_sz = mpi::size();

  // NOTE: minimize the scope of variables in static memory
  // T upper_bound;
  // T dist;
  // bool is_bound_tight;
  // size_t label;

  std::vector<size_t> n_local_cluster_elems(this->m_n_clusters, 0),
      n_gloabal_cluster_elems(this->m_n_clusters, 0);
  Eigen::Matrix<T, Dim, Eigen::Dynamic> local_weighted_centers(
      Dim, this->m_n_clusters),
      global_weighted_centers(Dim, this->m_n_clusters);

  local_weighted_centers.setZero();
  global_weighted_centers.setZero();

  // NOTE: it is not cheap to initialize this objects
  //       we put them in an outer scope
  std::mt19937 gen(this->m_seed);
  std::uniform_int_distribution<size_t> distribution(
      0, m_local_data_points.cols() - 1);

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    // NOTE: you can take the reference to the object to avoid
    //       assigning to them again the value later
    auto& upper_bound = m_upper_bounds[loc_i];
    auto& label = this->m_labels[loc_i];
    bool is_bound_tight = false;

    if (upper_bound > m_dist_closest_ctr_to_ctr_dist[label]) {
      for (size_t j = 0; j < this->m_n_clusters; j++) {
        if (j != label && upper_bound > m_lower_bounds(loc_i, j) &&
            upper_bound > m_half_cc_distances(label, j)) {
          if (!is_bound_tight) {
            upper_bound =
                (m_local_data_points.col(loc_i) - m_centers.col(label))
                    .squaredNorm();
            m_lower_bounds(loc_i, label) = upper_bound;
            is_bound_tight = true;
          }

          if (upper_bound > m_lower_bounds(loc_i, j) &&
              upper_bound > m_half_cc_distances(label, j)) {
            const T dist = (m_local_data_points.col(loc_i) - m_centers.col(j))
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
        m_new_centers.col(i) =
            global_weighted_centers.col(i) / n_gloabal_cluster_elems[i];
      } else {
        m_new_centers.col(i) = m_local_data_points.col(distribution(gen));
      }
    }
  }

  mpi::bcast(m_new_centers.data(), this->m_n_clusters * Dim, 0);
};

template <typename T, size_t Dim>
void ParallelKMeansElkan<T, Dim>::initializeBounds() {
  const auto my_rank = vulpes::mpi::rank();
  const auto comm_sz = vulpes::mpi::size();

  // NOTE: minimize the scope of the variables
  // T min_dist, dist;

  for (size_t loc_i = 0; loc_i < m_n_local_samples; loc_i++) {
    // Asign to the first center
    this->m_labels[loc_i] = 0;
    T min_dist =
        (m_local_data_points.col(loc_i) - m_centers.col(0)).squaredNorm();
    m_upper_bounds[loc_i] = min_dist;
    // Check all the others
    for (size_t c = 1; c < this->m_n_clusters; c++) {
      if (m_upper_bounds[loc_i] > m_half_cc_distances(this->m_labels[loc_i], c)) {
        const T dist =
            (m_local_data_points.col(loc_i) - m_centers.col(c)).squaredNorm();
        m_lower_bounds(loc_i, c) = dist;
        if (dist < min_dist) {
          this->m_labels[loc_i] = c;
          min_dist = dist;
          m_upper_bounds[loc_i] = min_dist;
        }
      }
    }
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

  // NOTE: use constant when possible CHECK
  const int32_t chunck_sz = this->m_n_samples / comm_sz;
  const int32_t last_chunck_sz = this->m_n_samples % comm_sz;
  m_n_local_samples = chunck_sz + ((my_rank < last_chunck_sz) ? 1 : 0);

  m_displacement.resize(comm_sz);
  m_send_count.resize(comm_sz);

  for (int i = 0; i < comm_sz; i++) {
    m_send_count[i] = Dim * m_n_local_samples;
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
    m_label_displacement[i] = m_label_displacement[i - 1] + m_label_send_count[i - 1];
  }

  // Initializing size of the necessary datastructure
  m_centers.resize(Dim, this->m_n_clusters);
  m_new_centers.resize(Dim, this->m_n_clusters);
  m_centers_shift.resize(this->m_n_clusters);
  m_half_cc_distances.resize(this->m_n_clusters, this->m_n_clusters);
  m_lower_bounds.resize(m_n_local_samples, this->m_n_clusters);
  m_upper_bounds.resize(m_n_local_samples);
  this->m_labels.resize(m_n_local_samples);

  // Zero initialize where needed
  m_new_centers.setZero();
  m_half_cc_distances.setZero();
  m_lower_bounds.setZero();
};

template class KMeansNaive<float, 1>;
template class KMeansNaive<float, 2>;
template class KMeansNaive<float, 3>;
template class KMeansNaive<double, 1>;
template class KMeansNaive<double, 2>;
template class KMeansNaive<double, 3>;

template class ParallelKMeansElkan<float, 1>;
template class ParallelKMeansElkan<float, 2>;
template class ParallelKMeansElkan<float, 3>;
template class ParallelKMeansElkan<double, 1>;
template class ParallelKMeansElkan<double, 2>;
template class ParallelKMeansElkan<double, 3>;

}  // namespace geometry
}  // namespace vulpes
