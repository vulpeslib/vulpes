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
#include "sukumar_v0.hpp"

/*****************************************************************************\
|* main: computes monomial integrals over a cube                             *|
\*****************************************************************************/
int main() {
  using namespace std::chrono;
  size_t deg = 2;
  size_t reps = 1;
  // Compute integrals and print results //////////////////////////////////////

  {
    Polyhedron polyhedron;
    polyhedron.coords = {
      {0.0, 0.0, 0.0}, 
      {0.0, 3.0, 0.0}, 
      {2.0, 3.0, 0.0},
      {2.0, 2.0, 0.0}, 
      {1.0, 2.0, 0.0}, 
      {1.0, 1.0, 0.0},
      {2.0, 1.0, 0.0}, 
      {2.0, 0.0, 0.0}
    };
    polyhedron.edges = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 0}};
    polyhedron.faces = {{0, 1, 2, 3, 4, 5, 6, 7}};
    polyhedron.faces_dir = {{1, 1, 1, 1, 1, 1, 1, 1}};
    std::vector<std::vector<double>> integrals;
    const auto t0 = high_resolution_clock::now();
    for (size_t i = 0; i < reps; ++i)
      integrals = computeIntegrals(polyhedron, deg);
    const auto t1 = high_resolution_clock::now();
    const auto dt = duration_cast<milliseconds>(t1 - t0).count();
    std::cout << dt << " " << std::endl;
    std::cout << "Volume of the cube = " << integrals[0][0] << std::endl;
  }

  return 0;
}
