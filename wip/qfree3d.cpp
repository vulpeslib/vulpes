/*****************************************************************************\
|* Authors: E. B. Chin and N. Sukumar                                        *|
|* Date   : May 2020                                                         *|
|* This code is provided as Supplementary Material to our paper contribution *|
|* in Computer Aided Geometric Design, 2020                                  *|
\*****************************************************************************/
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

#include "profiler.h"
#include "qfree3dmy.hpp"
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

  // for (const auto &f : {computeIntegrals_V3, computeIntegrals_V2,
  //                       computeIntegrals_V1, computeIntegrals}) {
  //   Polyhedron polyhedron;
  //   polyhedron.coords = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
  //                        {1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0},
  //                        {0.0, 1.0, 1.0}, {1.0, 1.0, 1.0}};
  //   polyhedron.edges = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {4, 5}, {6, 7},
  //                       {4, 6}, {5, 7}, {0, 4}, {2, 6}, {1, 5}, {3, 7}};
  //   polyhedron.faces = {{2, 1, 3, 0},  {4, 7, 5, 6}, {0, 10, 4, 8},
  //                       {9, 5, 11, 1}, {8, 6, 9, 2}, {3, 11, 7, 10}};
  //   polyhedron.faces_dir = {{1, 1, -1, -1}, {1, 1, -1, -1}, {1, 1, -1, -1},
  //                           {1, 1, -1, -1}, {1, 1, -1, -1}, {1, 1, -1, -1}};
  //   std::vector<std::vector<double>> integrals;
  //   const auto t0 = high_resolution_clock::now();
  //   for (size_t i = 0; i < reps; ++i) integrals = f(polyhedron, deg);
  //   const auto t1 = high_resolution_clock::now();
  //   const auto dt = duration_cast<milliseconds>(t1 - t0).count();
  //   std::cout << dt << " " << std::endl;
  //   std::cout << "Volume of the cube = " << integrals[0][0] << std::endl;
  // }

  {
    std::pair<AreaIntegral, EdgeIntegral> integrals;
    PolyhedronV2 poly({{0, 1, 4, 2},
                       {0, 2, 5, 3},
                       {0, 3, 6, 1},
                       {7, 6, 3, 5},
                       {7, 5, 2, 4},
                       {7, 4, 1, 6}},
                      {{0.0, 0.0, 0.0},
                       {1.0, 0.0, 0.0},
                       {0.0, 1.0, 0.0},
                       {0.0, 0.0, 1.0},
                       {1.0, 1.0, 0.0},
                       {0.0, 1.0, 1.0},
                       {1.0, 0.0, 1.0},
                       {1.0, 1.0, 1.0}});
    const auto t0 = high_resolution_clock::now();
    for (size_t i = 0; i < reps; ++i) integrals = quadratureFree3D(poly, deg);
    const auto t1 = high_resolution_clock::now();
    const auto dt = duration_cast<milliseconds>(t1 - t0).count();
    std::cout << dt << " " << std::endl;
  }
  Profiler::print();
  return 0;
}
