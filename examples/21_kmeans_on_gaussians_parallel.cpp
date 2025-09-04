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
