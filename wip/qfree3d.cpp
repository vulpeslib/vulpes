#include <Eigen/Core>
#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <unsupported/Eigen/CXX11/Tensor>
#include <vector>

#include "../vulpes/quadrature/qfree.hpp"
#include "profiler.h"
#include "sukumar_v0.hpp"
#include "sukumar_v1.hpp"
#include "sukumar_v2.hpp"
#include "sukumar_v3.hpp"

/*****************************************************************************\
|* main: computes monomial integrals over a cube                             *|
\*****************************************************************************/
int main() {
  using namespace std::chrono;
  size_t deg = 8;
  size_t reps = 20000;
  // Compute integrals and print results //////////////////////////////////////

  for (const auto &f :
       {computeIntegrals_V3, computeIntegrals_V2, computeIntegrals_V1}) {
    Polyhedron polyhedron;
    polyhedron.coords = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
                         {1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0},
                         {0.0, 1.0, 1.0}, {1.0, 1.0, 1.0}};
    polyhedron.edges = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {4, 5}, {6, 7},
                        {4, 6}, {5, 7}, {0, 4}, {2, 6}, {1, 5}, {3, 7}};
    polyhedron.faces = {{2, 1, 3, 0},  {4, 7, 5, 6}, {0, 10, 4, 8},
                        {9, 5, 11, 1}, {8, 6, 9, 2}, {3, 11, 7, 10}};
    polyhedron.faces_dir = {{1, 1, -1, -1}, {1, 1, -1, -1}, {1, 1, -1, -1},
                            {1, 1, -1, -1}, {1, 1, -1, -1}, {1, 1, -1, -1}};
    std::vector<std::vector<double>> integrals;
    const auto t0 = high_resolution_clock::now();
    for (size_t i = 0; i < reps; ++i) integrals = f(polyhedron, deg);
    const auto t1 = high_resolution_clock::now();
    const auto dt = duration_cast<milliseconds>(t1 - t0).count();
    std::cout << dt << " " << std::endl;
    std::cout << "Volume of the cube = " << integrals[0][0] << std::endl;
  }

  vulpes::qfree::Cell3D<double, uint32_t> poly1({{0, 2, 4, 1},
                                                 {0, 3, 5, 2},
                                                 {0, 1, 6, 3},
                                                 {7, 5, 3, 6},
                                                 {7, 4, 2, 5},
                                                 {7, 6, 1, 4}},
                                                {{0.0, 0.0, 0.0},
                                                 {1.0, 0.0, 0.0},
                                                 {0.0, 1.0, 0.0},
                                                 {0.0, 0.0, 1.0},
                                                 {1.0, 1.0, 0.0},
                                                 {0.0, 1.0, 1.0},
                                                 {1.0, 0.0, 1.0},
                                                 {1.0, 1.0, 1.0}});

  vulpes::qfree::Cell3D<double, uint32_t> poly2(
      {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}},
      {{-1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}});

  vulpes::qfree::Cell3D<double, uint32_t> poly3(
      {
          {0, 1, 2, 3, 4, 5, 6, 7},
          {15, 14, 13, 12, 11, 10, 9, 8},
          {0, 8, 9, 1},
          {8, 0, 7, 15},
          {15, 7, 6, 14},
          {5, 13, 14, 6},
          {12, 13, 5, 4},
          {11, 12, 4, 3},
          {10, 11, 3, 2},
          {9, 10, 2, 1},
      },
      {
          {0.0, 0.0, 0.0},
          {0.0, 3.0, 0.0},
          {2.0, 3.0, 0.0},
          {2.0, 2.0, 0.0},
          {1.0, 2.0, 0.0},
          {1.0, 1.0, 0.0},
          {2.0, 1.0, 0.0},
          {2.0, 0.0, 0.0},
          {0.0, 0.0, 1.0},
          {0.0, 3.0, 1.0},
          {2.0, 3.0, 1.0},
          {2.0, 2.0, 1.0},
          {1.0, 2.0, 1.0},
          {1.0, 1.0, 1.0},
          {2.0, 1.0, 1.0},
          {2.0, 0.0, 1.0},
      });

  for (const auto &poly : {poly1, poly2, poly3}) {
    size_t total_time_q = 0, total_time_p = 0, total_time_q_prune = 0,
           total_time_p_prune = 0;
    for (uint32_t deg = 1; deg < 9; ++deg) {
      {
        const auto t0 = high_resolution_clock::now();
        for (size_t i = 0; i < reps; ++i)
          const auto integrals =
              vulpes::qfree::quadratureFree3D<true, false>(poly, deg);
        const auto t1 = high_resolution_clock::now();
        const auto dt = duration_cast<milliseconds>(t1 - t0).count();
        total_time_p += dt;
        std::cout << dt << " ";
      }
      {
        const auto t0 = high_resolution_clock::now();
        for (size_t i = 0; i < reps; ++i)
          const auto integrals =
              vulpes::qfree::quadratureFree3D<true, true>(poly, deg);
        const auto t1 = high_resolution_clock::now();
        const auto dt = duration_cast<milliseconds>(t1 - t0).count();
        total_time_p_prune += dt;
        std::cout << dt << " ";
      }
      {
        const auto t0 = high_resolution_clock::now();
        for (size_t i = 0; i < reps; ++i)
          const auto integrals =
              vulpes::qfree::quadratureFree3D<false, false>(poly, deg);
        const auto t1 = high_resolution_clock::now();
        const auto dt = duration_cast<milliseconds>(t1 - t0).count();
        total_time_q += dt;
        std::cout << dt << " ";
      }
      {
        const auto t0 = high_resolution_clock::now();
        for (size_t i = 0; i < reps; ++i)
          const auto integrals =
              vulpes::qfree::quadratureFree3D<false, true>(poly, deg);
        const auto t1 = high_resolution_clock::now();
        const auto dt = duration_cast<milliseconds>(t1 - t0).count();
        total_time_q_prune += dt;
        std::cout << dt << " ";
      }
      std::cout << std::endl;
    }
    std::cout << "-------------" << std::endl;
    std::cout << total_time_q << " " << total_time_p << std::endl;
    std::cout << total_time_q_prune << " " << total_time_p_prune << std::endl;
    std::cout << "-------------" << std::endl;
    std::cout << "-------------" << std::endl;
  }

  return 0;
}
