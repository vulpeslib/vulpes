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

#include <array>
#include <fstream>
#include <random>

#include <Eigen/Dense>

#include <vulpes/geometry/kmeans.hpp>

int main() {
  //--------------------------------------------
  // Initialization
  //------------------------------------------------
  vulpes::mpi::MpiHandle::init();
  const auto rank = vulpes::mpi::rank();

  //--------------------------------------------
  // Data generation
  //------------------------------------------------
  const int32_t n_gaussians = 3;
  const int32_t n_samples = 100;

  Eigen::Matrix<double, 2, Eigen::Dynamic> feature_matrix(
      2, n_samples * n_gaussians);

  if (rank == 0) {
    std::random_device rd;
    std::mt19937 gen(rd());

    std::normal_distribution<double> gaussian(0, 0.3);
    std::uniform_real_distribution<double> uniform(-5, 5);

    for (int32_t gauss_id = 0; gauss_id < n_gaussians; gauss_id++) {
      std::array<double, 2> gauss_ctr{uniform(gen), uniform(gen)};

      for (int32_t i = 0; i < n_samples; i++) {
        feature_matrix(0, gauss_id * n_samples + i) =
            gaussian(gen) + gauss_ctr[0];
        feature_matrix(1, gauss_id * n_samples + i) =
            gaussian(gen) + gauss_ctr[1];
      }
    }
  }

  //--------------------------------------------
  // KMeans call
  //------------------------------------------------
  using namespace vulpes::geometry;
  ParallelKMeansElkan<double, 2> kmeans(feature_matrix, n_gaussians);

  kmeans.fit();
  auto labels = kmeans.getGlobalLabels();

  //-------------------------------------------
  // Result logging
  //------------------------------------------
  if (rank == 0) {
    std::ofstream file("kmeans_on_gaussian.csv");
    file << "x,y,label,true_gaussian_id" << std::endl;

    for (int32_t gauss_id = 0; gauss_id < n_gaussians; gauss_id++) {
      for (int32_t i = 0; i < n_samples; i++) {
        file << feature_matrix(0, gauss_id * n_samples + i) << ','
             << feature_matrix(1, gauss_id * n_samples + i) << ','
             << labels[gauss_id * n_samples + i] << ',' << gauss_id
             << std::endl;
      }
    }
  }

  return 0;
}
