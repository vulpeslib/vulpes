// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Test cases of the wave equation u_tt - c^2 Delta(u) = f.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_TEST_CASES_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_TEST_CASES_HPP_

#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace wave_example {

using ScalarFunction = std::function<double(double, double, double)>;

inline double zeroFunction(double, double, double) {
  return 0.0;
}

struct TestCase {
  unsigned id;
  std::string name;
  std::string description;
  /// Exact solution; without one (has_exact_solution = false) only its value at
  /// t = 0 is used, as the initial condition.
  ScalarFunction exact_solution;
  ScalarFunction exact_velocity = zeroFunction;
  ScalarFunction forcing_term = zeroFunction;
  /// Boundary data: u on Dirichlet faces, du/dn on Neumann faces.
  ScalarFunction bc = zeroFunction;
  /// Boundary condition on the bottom, right, top and left faces: d =
  /// Dirichlet, n = Neumann, p = periodic. Circles and polygons need dddd or
  /// nnnn.
  std::string face_type = "pppp";
  std::string mesh_kind = "tria";
  /// GeoJSON file of a polygonal domain, relative to the repository root.
  std::string vertices_file = "";
  double c_propagation_speed = 1.0;
  /// Vertices of the polygon kept when it is read: one out of sampling_stride.
  std::size_t sampling_stride = 1;
  /// Maximum number of iterations of the polygonal mesher.
  std::size_t max_iter = 200;
  bool has_exact_solution = true;
  /// No forcing and zero boundary data: the load vector is not assembled.
  bool homogeneous = false;
};

inline const std::vector<TestCase>& testCases() {
  // Solution for c = 1 of the manufactured cases on polygonal domains
  const ScalarFunction polygon_solution = [](double x, double y, double t) {
    return std::sin(M_PI * x) * std::cos(M_PI * y) *
           std::cos(std::sqrt(2.0) * M_PI * t);
  };
  const ScalarFunction polygon_velocity = [](double x, double y, double t) {
    const double omega = std::sqrt(2.0) * M_PI;
    return -omega * std::sin(M_PI * x) * std::cos(M_PI * y) *
           std::sin(omega * t);
  };

  static const std::vector<TestCase> test_cases = {
      {.id = 1,
       .name = "traveling wave",
       .description = "Periodic travelling wave with zero forcing term.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::cos(2.0 * pi * (x + y - std::sqrt(2.0) * t));
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 * pi * std::sqrt(2.0) *
                    std::sin(2.0 * pi * (x + y - std::sqrt(2.0) * t));
           },
       .face_type = "pppp",
       .mesh_kind = "periodic",
       .homogeneous = true},

      {.id = 2,
       .name = "standing wave",
       .description = "Standing wave mode with non-zero forcing term.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::cos(2.0 * pi * x) * std::cos(2.0 * pi * y) *
                    std::cos(2.0 * pi * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return -2.0 * pi * std::cos(2.0 * pi * x) *
                    std::cos(2.0 * pi * y) * std::sin(2.0 * pi * t);
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 4.0 * pi * pi * std::cos(2.0 * pi * x) *
                    std::cos(2.0 * pi * y) * std::cos(2.0 * pi * t);
           },
       .face_type = "pppp",
       .mesh_kind = "periodic"},

      {.id = 3,
       .name = "phase-shifted wave",
       .description =
           "Wave with a linear phase shift and a non-zero forcing term.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::sin(2.0 * pi * (x + y - 2.0 * t));
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return -4.0 * pi * std::cos(2.0 * pi * (x + y - 2.0 * t));
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return -8.0 * pi * pi * std::sin(2.0 * pi * (x + y - 2.0 * t));
           },
       .face_type = "pppp",
       .mesh_kind = "periodic"},

      {.id = 4,
       .name = "space-time mixed mode",
       .description =
           "Product of trigonometric spatial terms and a quadratic time "
           "factor.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y)) *
                    (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 * (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y)) * t;
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double term_t =
                 2.0 * (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y));
             const double term_space =
                 4.0 * pi * pi * (1.0 + t * t) *
                 (std::sin(2.0 * pi * x) + 4.0 * std::cos(4.0 * pi * y));
             return term_t + term_space;
           },
       .face_type = "pppp",
       .mesh_kind = "periodic"},

      {.id = 5,
       .name = "mixed standing/travelling mode",
       .description =
           "Combination of two spatial modes producing a nontrivial forcing "
           "term.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::cos(2.0 * pi * x) * std::sin(4.0 * pi * y) *
                        std::cos(2.0 * pi * t) +
                    std::sin(4.0 * pi * x) * std::cos(2.0 * pi * y) *
                        std::sin(2.0 * pi * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return -2.0 * pi * std::cos(2.0 * pi * x) *
                        std::sin(4.0 * pi * y) * std::sin(2.0 * pi * t) +
                    2.0 * pi * std::sin(4.0 * pi * x) * std::cos(2.0 * pi * y) *
                        std::cos(2.0 * pi * t);
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 16.0 * pi * pi *
                    (std::cos(2.0 * pi * x) * std::sin(4.0 * pi * y) *
                         std::cos(2.0 * pi * t) +
                     std::sin(4.0 * pi * x) * std::cos(2.0 * pi * y) *
                         std::sin(2.0 * pi * t));
           },
       .face_type = "pppp",
       .mesh_kind = "periodic"},

      {.id = 6,
       .name = "space-time mixed mode (Non-homogeneous Dirichlet BC)",
       .description =
           "Trigonometric spatial terms with non-zero boundary terms and a "
           "quadratic time factor.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x +
                     2.0 * y) *
                    (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 *
                    (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x +
                     2.0 * y) *
                    t;
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double spatial_base =
                 std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x + 2.0 * y;
             const double term_t = 2.0 * spatial_base;
             const double term_space =
                 4.0 * pi * pi * (1.0 + t * t) *
                 (std::sin(2.0 * pi * x) + 4.0 * std::cos(4.0 * pi * y));
             return term_t + term_space;
           },
       .bc =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x +
                     2.0 * y) *
                    (1.0 + t * t);
           },
       .face_type = "dddd",
       .mesh_kind = "tria"},

      {.id = 7,
       .name = "Homogeneous Dirichlet test case",
       .description =
           "Product of sine terms (zero on boundaries) and a quadratic time "
           "factor.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::sin(pi * x) * std::sin(pi * y) * (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 * std::sin(pi * x) * std::sin(pi * y) * t;
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double spatial = std::sin(pi * x) * std::sin(pi * y);
             const double term_t = 2.0 * spatial;
             const double term_space = 2.0 * pi * pi * (1.0 + t * t) * spatial;
             return term_t + term_space;
           },
       .bc =
           [](double x, double y, double t) {
             return 0.0 * x + 0.0 * y + 0.0 * t;  // Homogeneous Dirichlet BCs
           },
       .face_type = "dddd",
       .mesh_kind = "tria"},

      {.id = 8,
       .name = "Homogeneous Neumann test case",
       .description =
           "Product of cosine terms (zero normal derivative on boundaries) and"
           " a quadratic time factor.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::cos(pi * x) * std::cos(pi * y) * (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 * std::cos(pi * x) * std::cos(pi * y) * t;
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double spatial = std::cos(pi * x) * std::cos(pi * y);
             const double term_t = 2.0 * spatial;
             const double term_space = 2.0 * pi * pi * (1.0 + t * t) * spatial;
             return term_t + term_space;
           },
       .face_type = "nnnn",
       .mesh_kind = "tria"},

      {.id = 9,
       .name = "Non-homogeneous Neumann test case",
       .description =
           "Polynomial-trigonometric spatial terms with non-zero normal "
           "derivative and quadratic time factor.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return (std::cos(pi * x) + std::cos(pi * y) + x * x + y * y) *
                    (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 *
                    (std::cos(pi * x) + std::cos(pi * y) + x * x + y * y) * t;
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double spatial_base =
                 std::cos(pi * x) + std::cos(pi * y) + x * x + y * y;
             const double term_t = 2.0 * spatial_base;
             const double laplacian =
                 (pi * pi * (std::cos(pi * x) + std::cos(pi * y)) - 4.0) *
                 (1.0 + t * t);
             return term_t + laplacian;
           },
       .bc =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double du_dx =
                 (-pi * std::sin(pi * x) + 2.0 * x) * (1.0 + t * t);
             const double du_dy =
                 (-pi * std::sin(pi * y) + 2.0 * y) * (1.0 + t * t);
             constexpr double eps = 1e-12;

             if (std::abs(x - 1.0) < eps) {
               return du_dx;  // n = (1, 0)
             }
             if (std::abs(x - 0.0) < eps) {
               return -du_dx;  // n = (-1, 0)
             }
             if (std::abs(y - 1.0) < eps) {
               return du_dy;  // n = (0, 1)
             }
             if (std::abs(y - 0.0) < eps) {
               return -du_dy;  // n = (0, -1)
             }
             return 0.0;
           },
       .face_type = "nnnn",
       .mesh_kind = "tria"},

      {.id = 10,
       .name = "Mixed Dirichlet/Neumann test case",
       .description =
           "Zero boundary data with Dirichlet on x-faces and Neumann on "
           "y-faces.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return std::sin(pi * x) * std::cos(pi * y) * (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             return 2.0 * std::sin(pi * x) * std::cos(pi * y) * t;
           },
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double spatial = std::sin(pi * x) * std::cos(pi * y);
             const double term_t = 2.0 * spatial;
             const double term_space = 2.0 * pi * pi * (1.0 + t * t) * spatial;
             return term_t + term_space;
           },
       .face_type = "ndnd",
       .mesh_kind = "tria"},

      {.id = 11,
       .name = "Smooth polynomial mode (Dirichlet BC)",
       .description =
           "Low-gradient polynomial test case for wave equation with bounded "
           "derivatives.",
       // exact_solution: u(x, y, t) = (x^2 + y^2) * (1.0 + t)
       .exact_solution = [](double x, double y,
                            double t) { return (x * x + y * y) * (1.0 + t); },
       // exact_velocity: du/dt = x^2 + y^2
       .exact_velocity = [](double x, double y,
                            double) { return x * x + y * y; },
       // forcing_term: d2u/dt2 - laplacian(u) = -4.0 * (1.0 + t)
       .forcing_term = [](double, double,
                          double t) { return -4.0 * (1.0 + t); },
       // bc: equal to the exact solution on Dirichlet boundaries
       .bc = [](double x, double y,
                double t) { return (x * x + y * y) * (1.0 + t); },
       .face_type = "dddd",
       .mesh_kind = "tria"},

      {.id = 12,
       .name = "Smooth exponential-trigonometric mode (Dirichlet BC)",
       .description =
           "Non-polynomial test case with bounded exponential spatial growth "
           "and unit frequency time variation.",
       // exact_solution: u(x, y, t) = exp(0.5 * x) * cos(y) * cos(t)
       .exact_solution =
           [](double x, double y, double t) {
             return std::exp(0.5 * x) * std::cos(y) * std::cos(t);
           },
       // exact_velocity: du/dt = -exp(0.5 * x) * cos(y) * sin(t)
       .exact_velocity =
           [](double x, double y, double t) {
             return -std::exp(0.5 * x) * std::cos(y) * std::sin(t);
           },
       // forcing_term: d2u/dt2 - laplacian(u) = -0.25 * exp(0.5 * x) * cos(y) *
       // cos(t)
       .forcing_term =
           [](double x, double y, double t) {
             return -0.25 * std::exp(0.5 * x) * std::cos(y) * std::cos(t);
           },
       // bc: equal to the exact solution
       .bc =
           [](double x, double y, double t) {
             return std::exp(0.5 * x) * std::cos(y) * std::cos(t);
           },
       .face_type = "dddd",
       .mesh_kind = "tria"},

      {.id = 13,
       .name = "Mixed Non-Homogeneous Neumann-Dirichlet Mode (ndnd)",
       .description =
           "Non-polynomial test case with non-homogeneous mixed Neumann and "
           "Dirichlet boundary conditions.",
       // exact_solution: u(x, y, t) = exp(0.5 * x) * cos(y) * cos(t)
       .exact_solution =
           [](double x, double y, double t) {
             return std::exp(0.5 * x) * std::cos(y) * std::cos(t);
           },
       // exact_velocity: du/dt
       .exact_velocity =
           [](double x, double y, double t) {
             return -std::exp(0.5 * x) * std::cos(y) * std::sin(t);
           },
       // forcing_term: d2u/dt2 - laplacian(u) = -0.25 * exp(0.5 * x) * cos(y) *
       // cos(t)
       .forcing_term =
           [](double x, double y, double t) {
             return -0.25 * std::exp(0.5 * x) * std::cos(y) * std::cos(t);
           },
       // bc: g(x, y, t) for ordered faces (bottom, right, top, left)
       .bc =
           [](double x, double y, double t) {
             constexpr double tol = 1e-6;

             // Face 0: Bottom (y = 0) -> Neumann: -du/dy
             if (std::abs(y - 0.0) < tol) {
               return std::exp(0.5 * x) * std::sin(0.0) *
                      std::cos(t);  // Gives 0.0
             }
             // Face 1: Right (x = 1) -> Dirichlet: u(1, y, t)
             if (std::abs(x - 1.0) < tol) {
               return std::exp(0.5 * 1.0) * std::cos(y) * std::cos(t);
             }
             // Face 2: Top (y = 1) -> Neumann: du/dy
             if (std::abs(y - 1.0) < tol) {
               return -std::exp(0.5 * x) * std::sin(1.0) * std::cos(t);
             }
             // Face 3: Left (x = 0) -> Dirichlet: u(0, y, t)
             if (std::abs(x - 0.0) < tol) {
               return std::exp(0.5 * 0.0) * std::cos(y) * std::cos(t);
             }

             return 0.0;
           },
       .face_type = "ndnd",
       .mesh_kind = "tria"},

      {.id = 14,
       .name = "mixed Neumann, Dirichlet and periodic boundaries",
       .description = "2D wave equation on [0,1]x[0,1] with BCs: Left=Neumann, "
                      "Right=Dirichlet, Bottom/Top=Periodic",
       // Exact solution: u(x, y, t) = cos(pi/2 * x) * sin(2*pi * y) *
       // cos(omega * t), where omega = c * sqrt((pi/2)^2 + (2*pi)^2)
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double c = 1.0;
             const double omega =
                 c * std::sqrt(M_PI * M_PI / 4.0 + 4.0 * M_PI * M_PI);
             return std::cos(M_PI_2 * x) * std::sin(2.0 * M_PI * y) *
                    std::cos(omega * t);
           },
       // Exact velocity (time derivative of u): du/dt
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double c = 1.0;
             const double omega =
                 c * std::sqrt(M_PI * M_PI / 4.0 + 4.0 * M_PI * M_PI);
             return -omega * std::cos(M_PI_2 * x) * std::sin(2.0 * M_PI * y) *
                    std::sin(omega * t);
           },
       .face_type = "pdpn",
       .mesh_kind = "periodic_y",
       .homogeneous = true},

      {.id = 15,
       .name = "x-periodic wave with Neumann y-boundaries",
       .description =
           "Manufactured wave periodic in x with homogeneous Neumann "
           "conditions in y.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double omega = pi * std::sqrt(5.0);
             return std::sin(2.0 * pi * x) * std::cos(pi * y) *
                    std::cos(omega * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double pi = M_PI;
             const double omega = pi * std::sqrt(5.0);
             return -omega * std::sin(2.0 * pi * x) * std::cos(pi * y) *
                    std::sin(omega * t);
           },
       .face_type = "npnp",
       .mesh_kind = "periodic_x",
       .homogeneous = true},

      {.id = 16,
       .name = "manufactured wave on unit disk",
       .description =
           "Smooth radially symmetric manufactured solution on the unit disk "
           "with homogeneous Dirichlet boundary conditions.",
       // u(x, y, t) = (1 - r^2)^2 cos(omega t), r^2 = x^2 + y^2.
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double omega = 2.0 * M_PI;
             const double r2 = x * x + y * y;
             const double spatial = (1.0 - r2) * (1.0 - r2);
             return spatial * std::cos(omega * t);
           },
       // du/dt = -omega (1 - r^2)^2 sin(omega t).
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double omega = 2.0 * M_PI;
             const double r2 = x * x + y * y;
             const double spatial = (1.0 - r2) * (1.0 - r2);
             return -omega * spatial * std::sin(omega * t);
           },
       // f = u_tt - Delta(u) for c = 1, matching the leapfrog convention.
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double omega = 2.0 * M_PI;
             const double r2 = x * x + y * y;
             const double spatial = (1.0 - r2) * (1.0 - r2);
             const double laplacian = -8.0 + 16.0 * r2;
             return (-omega * omega * spatial - laplacian) *
                    std::cos(omega * t);
           },
       .face_type = "dddd",
       .mesh_kind = "circle"},

      {.id = 17,
       .name = "dam break: Gaussian pulse",
       .description =
           "Gaussian initial perturbation with zero velocity, zero forcing, "
           "and Dirichlet boundary conditions.",
       .exact_solution =
           [](double x, double y, double t) {
             if (t == 0.0) {
               constexpr double x0 = 0.5;
               constexpr double y0 = 0.5;
               constexpr double sigma = 0.05;
               return std::exp(
                   -((x - x0) * (x - x0) + (y - y0) * (y - y0)) /
                   (2.0 * sigma * sigma));
             }
             return 0.0;  // Set the exact solution to 0 for t > 0
           },
       .face_type = "dddd",
       .mesh_kind = "tria",
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 18,
       .name = "two peaks interference",
       .description =
           "Two initial Gaussian peaks generating an interference pattern.",
       .exact_solution =
           [](double x, double y, double t) {
             if (t == 0.0) {
               constexpr double sigma = 0.04;
               double g1 = std::exp(
                   -((x - 0.35) * (x - 0.35) + (y - 0.5) * (y - 0.5)) /
                   (2.0 * sigma * sigma));
               double g2 = std::exp(
                   -((x - 0.65) * (x - 0.65) + (y - 0.5) * (y - 0.5)) /
                   (2.0 * sigma * sigma));
               return g1 + g2;
             }
             return 0.0;
           },
       .face_type = "dddd",
       .mesh_kind = "tria",
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 19,
       .name = "Gaussian peak with reflecting walls",
       .description =
           "Gaussian peak with homogeneous Neumann boundary conditions "
           "(reflective walls).",
       .exact_solution =
           [](double x, double y, double t) {
             if (t == 0.0) {
               constexpr double x0 = 0.5;
               constexpr double y0 = 0.5;
               constexpr double sigma = 0.05;
               return std::exp(
                   -((x - x0) * (x - x0) + (y - y0) * (y - y0)) /
                   (2.0 * sigma * sigma));
             }
             return 0.0;
           },
       .face_type = "nnnn",
       .mesh_kind = "tria",
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 20,
       .name = "mixed sloshing",
       .description =
           "Gaussian wave guided between Neumann walls and Dirichlet ends "
           "(dndn).",
       .exact_solution =
           [](double x, double y, double t) {
             if (t == 0.0) {
               constexpr double x0 = 0.2;
               constexpr double y0 = 0.5;
               constexpr double sigma = 0.06;
               return std::exp(
                   -((x - x0) * (x - x0) + (y - y0) * (y - y0)) /
                   (2.0 * sigma * sigma));
             }
             return 0.0;
           },
       .face_type = "dndn",
       .mesh_kind = "tria",
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 21,
       .name = "vibrating drumhead",
       .description =
           "Fundamental axisymmetric vibration mode of a circular drumhead "
           "(Bessel function J0). Zero forcing.",
       // u(r, t) = J0(k01 * r) * cos(omega * t), where J0(k01) = 0 to satisfy
       // the Dirichlet condition at the boundary r = 1.
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double k01 =
                 2.404825557695773;  // First zero of the Bessel function J0
             constexpr double c = 1.0;
             const double omega = c * k01;
             const double r = std::sqrt(x * x + y * y);
             return std::cyl_bessel_j(0, k01 * r) * std::cos(omega * t);
           },
       // du/dt = -omega * J0(k01 * r) * sin(omega * t)
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double k01 = 2.404825557695773;
             constexpr double c = 1.0;
             const double omega = c * k01;
             const double r = std::sqrt(x * x + y * y);
             return -omega * std::cyl_bessel_j(0, k01 * r) *
                    std::sin(omega * t);
           },
       .face_type = "dddd",
       .mesh_kind = "circle",
       .homogeneous = true},

      {.id = 22,
       .name = "boundary-driven standing waves",
       .description =
           "Simulation of standing waves generated by oscillation at the left "
           "boundary (x=0). Rigid walls (Dirichlet = 0) on the right, top and "
           "bottom. Initial state at rest.",
       // analytically in advance)
       .exact_solution = [](double, double, double) { return 0.0; },
       // Boundary conditions on the four edges:
       // - Left (x = 0): Harmonic oscillation sin(2*pi*y) * sin(omega*t)
       // - Other edges (x=1, y=0, y=1): Homogeneous Dirichlet (0.0)
       .bc =
           [](double x, double y, double t) {
             constexpr double omega =
                 4.0 * M_PI;  // Angular frequency of the boundary oscillator

             // Left boundary (x = 0)
             if (std::abs(x) < 1e-6) {
               return std::sin(2.0 * M_PI * y) * std::sin(omega * t);
             }

             // Right boundary (x = 1), bottom (y = 0), top (y = 1)
             return 0.0;
           },
       .face_type = "dddd",
       .mesh_kind = "tria",
       .has_exact_solution = false},

      {.id = 23,
       .name = "Gaussian pulse in a disk",
       .description =
           "Propagation of a Gaussian pulse centered at the origin in a unit "
           "disk [R=1]. Rigid wall (homogeneous Dirichlet) on the circular "
           "boundary.",
       // Initial position u(x,y,0) = exp(-sigma * (x^2 + y^2))
       // (For t > 0, the exact solution is not known in closed form)
       .exact_solution =
           [](double x, double y, double t) {
             if (std::abs(t) < 1e-12) {
               constexpr double sigma =
                   40.0;  // Controls the width of the Gaussian
               const double r2 = x * x + y * y;
               return std::exp(-sigma * r2);
             }
             return 0.0;  // Dummy for t > 0
           },
       .face_type = "dddd",
       .mesh_kind = "circle",
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 24,
       .name = "dam break",
       .description =
           "2D dam-break simulation: release of an initial water step in a "
           "closed basin with rigid walls. Initial state at rest with a "
           "geometric discontinuity at x = 0.125.",
       // Configure the initial profile through exact_solution at time t = 0
       .exact_solution =
           [](double x, double, double t) {
             if (t < 1e-6) {
               // Initial step: higher on the left (x <= 0.125), lower on the
               // right
               return (x <= 0.125) ? 1.0 : 0.0;
             }
             return 0.0;  // Analytical solution is unknown for t > 0 in this
                          // simulation
           },
       .face_type = "nnnn",
       .mesh_kind = "tria",
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 25,
       .name = "Lake Como",
       .description =
           "Gaussian pulse in the south-western (Como) branch of Lake Como, "
           "closed shoreline and constant depth: a qualitative example.",
       .exact_solution =
           [](double x, double y, double t) {
             if (t == 0.0) {
               // Gaussian in the south-western (Como) branch of the lake, in
               // metres, in the local coordinates of the GeoJSON conversion.
               constexpr double x0 = 1650.0;
               constexpr double y0 = 4900.0;
               constexpr double sigma = 400.0;
               return 0.1 * std::exp(
                                -((x - x0) * (x - x0) + (y - y0) * (y - y0)) /
                                (2.0 * sigma * sigma));
             }
             return 0.0;
           },
       .face_type = "nnnn",
       .mesh_kind = "polygonal",
       .vertices_file = "examples/data/polygons/Lake_Como.geojson",
       .c_propagation_speed = std::sqrt(9.81 * 161.0),
       .sampling_stride = 12,
       .max_iter = 100,
       .has_exact_solution = false,
       .homogeneous = true},

      {.id = 26,
       .name = "wave on a pentagon",
       .description =
           "Manufactured wave on a convex polygon, with Dirichlet data from "
           "the exact solution.",
       .exact_solution = polygon_solution,
       .exact_velocity = polygon_velocity,
       .bc = polygon_solution,
       .face_type = "dddd",
       .mesh_kind = "polygonal",
       .vertices_file = "examples/data/polygons/Pentagon.geojson"},

      {.id = 27,
       .name = "wave on an L-shaped domain",
       .description =
           "Manufactured wave on a concave polygon, with Dirichlet data from "
           "the exact solution.",
       .exact_solution = polygon_solution,
       .exact_velocity = polygon_velocity,
       .bc = polygon_solution,
       .face_type = "dddd",
       .mesh_kind = "polygonal",
       .vertices_file = "examples/data/polygons/Concave_L.geojson"},

      {.id = 28,
       .name = "wave on a C-shaped domain",
       .description =
           "Manufactured wave on a polygon with several concave corners, with "
           "Dirichlet data from the exact solution.",
       .exact_solution = polygon_solution,
       .exact_velocity = polygon_velocity,
       .bc = polygon_solution,
       .face_type = "dddd",
       .mesh_kind = "polygonal",
       .vertices_file = "examples/data/polygons/Concave_C.geojson"},

      {.id = 29,
       .name = "quadrilateral standing wave with Dirichlet boundaries",
       .description =
           "Standing wave on the unit square with homogeneous Dirichlet "
           "boundaries and propagation speed c=2.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double c = 2.0;
             const double omega = c * M_PI * std::sqrt(2.0);
             return std::sin(M_PI * x) * std::sin(M_PI * y) *
                    std::cos(omega * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double c = 2.0;
             const double omega = c * M_PI * std::sqrt(2.0);
             return -omega * std::sin(M_PI * x) * std::sin(M_PI * y) *
                    std::sin(omega * t);
           },
       .face_type = "dddd",
       .mesh_kind = "quad",
       .c_propagation_speed = 2.0,
       .homogeneous = true},

      {.id = 30,
       .name = "quadrilateral standing wave with Neumann boundaries",
       .description =
           "Standing wave on the unit square with homogeneous Neumann "
           "boundaries and propagation speed c=2.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double c = 2.0;
             const double omega = c * M_PI * std::sqrt(2.0);
             return std::cos(M_PI * x) * std::cos(M_PI * y) *
                    std::cos(omega * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double c = 2.0;
             const double omega = c * M_PI * std::sqrt(2.0);
             return -omega * std::cos(M_PI * x) * std::cos(M_PI * y) *
                    std::sin(omega * t);
           },
       .face_type = "nnnn",
       .mesh_kind = "quad",
       .c_propagation_speed = 2.0,
       .homogeneous = true},

      {.id = 31,
       .name = "quadrilateral standing wave with periodic boundaries",
       .description =
           "Standing wave on the unit square with periodic boundaries and "
           "propagation speed c=2.",
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double c = 2.0;
             const double omega = c * 2.0 * M_PI * std::sqrt(2.0);
             return std::cos(2.0 * M_PI * x) * std::cos(2.0 * M_PI * y) *
                    std::cos(omega * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double c = 2.0;
             const double omega = c * 2.0 * M_PI * std::sqrt(2.0);
             return -omega * std::cos(2.0 * M_PI * x) *
                    std::cos(2.0 * M_PI * y) * std::sin(omega * t);
           },
       .face_type = "pppp",
       .mesh_kind = "periodic",
       .c_propagation_speed = 2.0,
       .homogeneous = true},

      {.id = 32,
       .name = "mixed non-homogeneous boundary data with c = 2",
       .description =
           "Dirichlet data on the right and left faces, Neumann data on the "
           "bottom and top faces, to check how the propagation speed enters "
           "the boundary terms.",
       // u(x, y, t) = (cos(pi x) + cos(pi y) + x^2 + y^2) (1 + t^2)
       .exact_solution =
           [](double x, double y, double t) {
             return (std::cos(M_PI * x) + std::cos(M_PI * y) + x * x + y * y) *
                    (1.0 + t * t);
           },
       .exact_velocity =
           [](double x, double y, double t) {
             return 2.0 *
                    (std::cos(M_PI * x) + std::cos(M_PI * y) + x * x + y * y) *
                    t;
           },
       // f = u_tt - c^2 Delta(u)
       .forcing_term =
           [](double x, double y, double t) {
             constexpr double c2 = 4.0;
             const double trig = std::cos(M_PI * x) + std::cos(M_PI * y);
             const double spatial = trig + x * x + y * y;
             const double laplacian = -M_PI * M_PI * trig + 4.0;
             return 2.0 * spatial - c2 * laplacian * (1.0 + t * t);
           },
       // Neumann faces: du/dn; Dirichlet faces: u
       .bc =
           [](double x, double y, double t) {
             constexpr double tol = 1e-12;
             const double time_factor = 1.0 + t * t;
             if (std::abs(y) < tol) {
               return (M_PI * std::sin(M_PI * y) - 2.0 * y) * time_factor;
             }
             if (std::abs(y - 1.0) < tol) {
               return (-M_PI * std::sin(M_PI * y) + 2.0 * y) * time_factor;
             }
             return (std::cos(M_PI * x) + std::cos(M_PI * y) + x * x + y * y) *
                    time_factor;
           },
       .face_type = "ndnd",
       .mesh_kind = "tria",
       .c_propagation_speed = 2.0}};
  return test_cases;
}

inline const TestCase& getTestCase(unsigned id) {
  for (const auto& test_case : testCases()) {
    if (test_case.id == id) {
      return test_case;
    }
  }
  throw std::invalid_argument("Test case " + std::to_string(id) + " not found");
}

}  // namespace wave_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_TEST_CASES_HPP_
