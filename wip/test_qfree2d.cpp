
#include <chrono>
#include <iostream>

#include "../vulpes/quadrature/qfree.hpp"

int main() {
  using namespace vulpes::qfree;

  constexpr size_t N_reps = 100000;
  constexpr size_t N_deg = 9;
  constexpr size_t poly_sizes[] = {3, 4, 6, 8, 12};

  std::cout << "quadratureFree2D_V0 constexpr Q" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I = quadratureFree2D_V0<true, double, uint32_t>(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D_V0 constexpr P" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I =
              quadratureFree2D_V0<false, double, uint32_t>(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D_V0 dynamic Q" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I =
              internal::quadratureFree2D_impl<true, 0, double, uint32_t>(cell,
                                                                         deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D_V0 dynamic P" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I =
              internal::quadratureFree2D_impl<false, 0, double, uint32_t>(cell,
                                                                          deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D Q OLD [dynamic]" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I = old::quadratureFree2D(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D Q NEW [dynamic]" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I = quadratureFree2D<true, double, uint32_t, 0>(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D P NEW [dynamic]" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < N_reps; i++) {
          const auto I =
              quadratureFree2D<false, double, uint32_t, 0>(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D Q NEW [constexpr]" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < N_reps; i++) {
          const auto I =
              quadratureFree2D_cnstxpr<true, double, uint32_t>(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  std::cout << "quadratureFree2D P NEW [constexpr]" << std::endl;
  {
    size_t total_time = 0;
    for (auto poly_size : poly_sizes) {
      Cell2D<double, uint32_t> cell = {
          .vtxs = Eigen::Matrix<double, 2, -1>::Random(2, poly_size)};
      for (uint32_t deg = 1; deg < N_deg; ++deg) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < N_reps; i++) {
          const auto I =
              quadratureFree2D_cnstxpr<false, double, uint32_t>(cell, deg);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                      .count();
        std::cout << dt << " " << std::flush;
        total_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << "total: " << total_time << std::endl;
  }

  // {
  //   Cell2D<double, uint32_t> cell;
  //   cell.vtxs.resize(2, 3);
  //   cell.vtxs << 0.5, -1., 1.5, 1., -1., -1.;
  //   const auto I = quadratureFree2D<true, double, uint32_t, 0>(cell, 1);

  //   std::cout << I.first << std::endl;
  //   std::cout << std::endl;
  //   std::cout << I.second << std::endl;
  // }

  return 0;
}