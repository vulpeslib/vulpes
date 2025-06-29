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

//------------------------------------------------------------------------------
// NOTE: TODO: if the template class has template arguments that are easily
//       known (like this case, Dim = 1, 2, 3, T = double, float). Prefer to
//       separate the code in hpp/cpp see for e.g. the cell.hpp or mesh_*d.hpp
//       classes. In these cases you use explicit instantiation at the end of
//       the cpp file and indicate its presence with the `extern` keywork at the
//       end of the hpp file.

// NOTE: for convention Dim we use size_t
// NOTE: functions have camelCase (first letter in lower)
//-------------------------------------------------------------------------------------
// NOTE: TODO: try to always use integers with fixed bit sizes e.g., int32_t

template <typename T, size_t Dim>
class KMeansBase {
 public:
  using LabelType = std::vector<size_t>;
  using CentersType = Eigen::Matrix<T, Dim, Eigen::Dynamic>;
  using DataType = Eigen::Map<const CentersType>;

  KMeansBase(size_t k, size_t max_iter, T tol = 10e-5, size_t seed = 0)
      : m_fitted(false),
        m_n_clusters(k),
        m_max_iter(max_iter),
        m_tol(tol),
        m_seed(seed),
        m_n_iter(0) {
    m_n_samples = 0;
  };

  KMeansBase() {};

  virtual void fit() = 0;

  int getIterNum() const { return m_n_iter; };
  T getInertia() const { return m_inertias; };
  //-------------------------------------------------------
  // NOTE: return const reference to avoid copy
  const LabelType& getLabels() const { return m_labels; };
  const CentersType& getCentroids() const { return m_centroids; };

 protected:
  bool m_fitted;
  //-------------------------------------------------
  // NOTE: use names that are more explicative than `m_x`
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

template <typename T, size_t Dim>
class KMeansNaive : public KMeansBase<T, Dim> {
 public:
  //-------------------------------------------------------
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
      : KMeansBase<T, Dim>(k, max_iter, tol, seed), m_data_points(x) {
    this->m_n_samples = x.cols();
    this->m_centroids.resize(Dim, k);
    this->m_labels.resize(this->m_n_samples);
  };

  void fit() override;

 private:
  DataType m_data_points;
};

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
      size_t max_iter,
      T tol,
      int32_t seed);

  void fit() override;
  LabelType getGlobalLabels() { return m_global_labels; }

 private:
  void computeHalfCCDistances(const auto& ctrs);
  void initializeBounds();
  void iterate();
  void iterate_chunck();

 private:
  //----------------------------------------------------------
  // NOTE: TODO: we already have `m_centroids` in the base class
  //       are these really needed?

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

enum class AlgType : u_int32_t { Base, Parallel };

template <typename MeshType, AlgType AlgT = AlgType::Base>
std::pair<MeshType, std::vector<typename MeshType::index_t>>
agglomerateWithKMeans(
    const MeshType& mesh,
    size_t k,
    size_t max_iter = 10e6,
    typename MeshType::float_t tol = 10e-6,
    size_t seed = 0) {
  // Extraction of the barycenter matrix

  using float_t = typename MeshType::float_t;
  using index_t = typename MeshType::index_t;

  constexpr static index_t dim = MeshType::self_dim;

  using CellType = Cell<
      MeshType::self_dim, typename MeshType::float_t,
      typename MeshType::index_t>;

  std::vector<CellType> cell_v;
  size_t n_cells = mesh.numCells();

  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  Eigen::Matrix<float_t, dim, Eigen::Dynamic> centroid_mat(dim, n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    centroid_mat.col(i) = cell_v[i].barycenter();
  }

  // Creation of kmeans obj and computation of the labels

  std::vector<size_t> labels;

  if constexpr (AlgT == AlgType::Parallel) {
    ParallelKMeansElkan<float_t, dim> kmeans(
        centroid_mat, k, max_iter, tol, seed);
    kmeans.fit();
    labels = kmeans.getGlobalLabels();
  }
  if constexpr (AlgT == AlgType::Base) {
    KMeansNaive<float_t, dim> kmeans_naive(
        Eigen::Map<const Eigen::Matrix<float_t, dim, Eigen::Dynamic>>(
            centroid_mat.data(), centroid_mat.rows(), centroid_mat.cols()),
        k, max_iter, tol, seed);
    kmeans_naive.fit();
    labels = kmeans_naive.getLabels();
  }

  // Conversion of label to adequate type

  std::vector<index_t> labels_t(labels.size());

  std::transform(
      labels.begin(), labels.end(), labels_t.begin(),
      [](size_t elem) { return static_cast<index_t>(elem); });

  // NOTE: TODO: the idea is good but I think this is the wrong place
  // where to put this code. In particular, it could be very general and
  // should be put in the agglomeration method to automatically create new
  // partitions. As of now, it is a duplicate with the very similar code in
  // metis agg. Please, put one unique implementation in the mesh_base.hpp

  // Make connected-> if there are unconnected set of nodes in a partition
  // assign them a new partition

  // We first create new_to_old datastructure
  std::vector<std::vector<index_t>> new_to_old(k);
  for (index_t i = 0; i < labels_t.size(); i++) {
    new_to_old[labels_t[i]].push_back(i);
  }

  auto dual_map = mesh.getDualMap();
  std::vector<std::vector<index_t>> connected_comps;
  std::queue<index_t> node_queue;
  std::vector<index_t> current_comp;
  std::vector<bool> visited(labels_t.size(), false);
  index_t comp_idx = 0;

  for (index_t new_cid = 0; new_cid < k; new_cid++) {
    std::vector<index_t> old_cids(
        new_to_old[new_cid].begin(), new_to_old[new_cid].end());

    std::sort(old_cids.begin(), old_cids.end());

    for (auto cur_cid : old_cids) {
      if (!visited[cur_cid]) {
        visited[cur_cid] = true;
        node_queue.push(cur_cid);
        current_comp.push_back(cur_cid);

        while (!node_queue.empty()) {
          auto node = node_queue.front();
          node_queue.pop();

          for (index_t j = 0; j < dual_map[node].size(); j++) {
            auto next_node = dual_map[node][j];
            auto it =
                std::lower_bound(old_cids.begin(), old_cids.end(), next_node);
            if (!visited[next_node] &&
                (it != old_cids.end() && (*it == next_node))) {
              node_queue.push(next_node);
              visited[next_node] = true;
              current_comp.push_back(next_node);
            }
          }
        }
        connected_comps.push_back(current_comp);
        current_comp.clear();
      }
    }
  }

  // for all new groups
  std::vector<index_t> final_labels(labels_t.size());

  for (index_t i = 0; i < connected_comps.size(); i++) {
    for (index_t j = 0; j < connected_comps[i].size(); j++) {
      final_labels[connected_comps[i][j]] = i;
    }
  }

  return {mesh.agglomerate(final_labels), final_labels};
}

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
