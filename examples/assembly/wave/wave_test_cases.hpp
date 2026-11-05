// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Andrea Cassarà <andrea.cassara@mail.polimi.it>
// Author: Samuele Vincenzo Angelone <samuele.vincenzo.angelone@mail.polimi.it>

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_TEST_CASES_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_TEST_CASES_HPP_

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace test_cases {

using scalar_function = std::function<double(double, double, double)>;

struct test_case {
  unsigned id;
  std::string name;
  std::string description;
  scalar_function exact_solution;
  scalar_function exact_velocity;
  scalar_function forcing_term;
  scalar_function bc = [](double, double, double) { return 0.0; };
  std::string face_type =
      "pppp";  // A string indicating the type of boundary conditions on each
               // face (p = periodic, d = Dirichlet, n = Neumann -> pppp means
               // all faces are periodic, dddd means all faces are Dirichlet,
               // nnnn means all faces are Neumann,
               // ndnd means mixed Neumann and Dirichlet: in order bottom face,
               // right face, top face, left face)
  std::string mesh_kind = "tria";
  std::string vertices_file = "NOT_USED";
  unsigned dim = 2;
  double c_propagation_speed = 1.0;
  size_t sampling_stride = 1;
  const size_t max_iter = 200;
};

inline const test_case& get_test_case(unsigned id) {
  static const std::vector<test_case> test_cases = {
      {1, "traveling wave", "Periodic travelling wave with zero forcing term.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::cos(2.0 * pi * (x + y - std::sqrt(2.0) * t));
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * pi * std::sqrt(2.0) *
                std::sin(2.0 * pi * (x + y - std::sqrt(2.0) * t));
       },
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; }, "pppp", "periodic"},

      {2, "standing wave", "Standing wave mode with non-zero forcing term.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::cos(2.0 * pi * x) * std::cos(2.0 * pi * y) *
                std::cos(2.0 * pi * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return -2.0 * pi * std::cos(2.0 * pi * x) * std::cos(2.0 * pi * y) *
                std::sin(2.0 * pi * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 4.0 * pi * pi * std::cos(2.0 * pi * x) *
                std::cos(2.0 * pi * y) * std::cos(2.0 * pi * t);
       },
       [](double, double, double) { return 0.0; }, "pppp", "periodic"},

      {3, "phase-shifted wave",
       "Wave with a linear phase shift and a non-zero forcing term.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::sin(2.0 * pi * (x + y - 2.0 * t));
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return -4.0 * pi * std::cos(2.0 * pi * (x + y - 2.0 * t));
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return -8.0 * pi * pi * std::sin(2.0 * pi * (x + y - 2.0 * t));
       },
       [](double, double, double) { return 0.0; }, "pppp", "periodic"},

      {4, "space-time mixed mode",
       "Product of trigonometric spatial terms and a quadratic time factor.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y)) *
                (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y)) * t;
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double term_t =
             2.0 * (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y));
         const double term_space =
             4.0 * pi * pi * (1.0 + t * t) *
             (std::sin(2.0 * pi * x) + 4.0 * std::cos(4.0 * pi * y));
         return term_t + term_space;
       },
       [](double, double, double) { return 0.0; }, "pppp", "periodic"},

      {5, "mixed standing/travelling mode",
       "Combination of two spatial modes producing a nontrivial forcing term.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::cos(2.0 * pi * x) * std::sin(4.0 * pi * y) *
                    std::cos(2.0 * pi * t) +
                std::sin(4.0 * pi * x) * std::cos(2.0 * pi * y) *
                    std::sin(2.0 * pi * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return -2.0 * pi * std::cos(2.0 * pi * x) * std::sin(4.0 * pi * y) *
                    std::sin(2.0 * pi * t) +
                2.0 * pi * std::sin(4.0 * pi * x) * std::cos(2.0 * pi * y) *
                    std::cos(2.0 * pi * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 16.0 * pi * pi *
                (std::cos(2.0 * pi * x) * std::sin(4.0 * pi * y) *
                     std::cos(2.0 * pi * t) +
                 std::sin(4.0 * pi * x) * std::cos(2.0 * pi * y) *
                     std::sin(2.0 * pi * t));
       },
       [](double, double, double) { return 0.0; }, "pppp", "periodic"},

      {6, "space-time mixed mode (Non-homogeneous Dirichlet BC)",
       "Trigonometric spatial terms with non-zero boundary terms and a "
       "quadratic time factor.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x +
                 2.0 * y) *
                (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 *
                (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x +
                 2.0 * y) *
                t;
       },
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
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x +
                 2.0 * y) *
                (1.0 + t * t);
       },
       "dddd", "tria"},

      {7, "Homogeneous Dirichlet test case",
       "Product of sine terms (zero on boundaries) and a quadratic time "
       "factor.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::sin(pi * x) * std::sin(pi * y) * (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * std::sin(pi * x) * std::sin(pi * y) * t;
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double spatial = std::sin(pi * x) * std::sin(pi * y);
         const double term_t = 2.0 * spatial;
         const double term_space = 2.0 * pi * pi * (1.0 + t * t) * spatial;
         return term_t + term_space;
       },
       [](double x, double y, double t) {
         return 0.0 * x + 0.0 * y + 0.0 * t;  // Homogeneous Dirichlet BCs
       },
       "dddd", "tria"},
      {8, "Homogeneous Neumann test case",
       "Product of cosine terms (zero normal derivative on boundaries) and a "
       "quadratic time factor.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::cos(pi * x) * std::cos(pi * y) * (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * std::cos(pi * x) * std::cos(pi * y) * t;
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double spatial = std::cos(pi * x) * std::cos(pi * y);
         const double term_t = 2.0 * spatial;
         const double term_space = 2.0 * pi * pi * (1.0 + t * t) * spatial;
         return term_t + term_space;
       },
       [](double, double, double) { return 0.0; }, "nnnn", "tria"},
      {9, "Non-homogeneous Neumann test case",
       "Polynomial-trigonometric spatial terms with non-zero normal derivative "
       "and quadratic time factor.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return (std::cos(pi * x) + std::cos(pi * y) + x * x + y * y) *
                (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * (std::cos(pi * x) + std::cos(pi * y) + x * x + y * y) * t;
       },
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
       "nnnn", "tria"},
      {10, "Mixed Dirichlet/Neumann test case",
       "Zero boundary data with Dirichlet on x-faces and Neumann on y-faces.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::sin(pi * x) * std::cos(pi * y) * (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * std::sin(pi * x) * std::cos(pi * y) * t;
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double spatial = std::sin(pi * x) * std::cos(pi * y);
         const double term_t = 2.0 * spatial;
         const double term_space = 2.0 * pi * pi * (1.0 + t * t) * spatial;
         return term_t + term_space;
       },
       [](double, double, double) { return 0.0; }, "ndnd", "tria"},

      {11, "Smooth polynomial mode (Dirichlet BC)",
       "Low-gradient polynomial test case for wave equation with bounded "
       "derivatives.",
       // exact_solution: u(x, y, t) = (x^2 + y^2) * (1.0 + t)
       [](double x, double y, double t) { return (x * x + y * y) * (1.0 + t); },
       // exact_velocity: du/dt = x^2 + y^2
       [](double x, double y, double) { return x * x + y * y; },
       // forcing_term: d2u/dt2 - laplacian(u) = -4.0 * (1.0 + t)
       [](double, double, double t) { return -4.0 * (1.0 + t); },
       // bc: equal to the exact solution on Dirichlet boundaries
       [](double x, double y, double t) { return (x * x + y * y) * (1.0 + t); },
       "dddd", "tria"},

      {12, "Smooth exponential-trigonometric mode (Dirichlet BC)",
       "Non-polynomial test case with bounded exponential spatial growth and "
       "unit frequency time variation.",
       // exact_solution: u(x, y, t) = exp(0.5 * x) * cos(y) * cos(t)
       [](double x, double y, double t) {
         return std::exp(0.5 * x) * std::cos(y) * std::cos(t);
       },
       // exact_velocity: du/dt = -exp(0.5 * x) * cos(y) * sin(t)
       [](double x, double y, double t) {
         return -std::exp(0.5 * x) * std::cos(y) * std::sin(t);
       },
       // forcing_term: d2u/dt2 - laplacian(u) = -0.25 * exp(0.5 * x) * cos(y) *
       // cos(t)
       [](double x, double y, double t) {
         return -0.25 * std::exp(0.5 * x) * std::cos(y) * std::cos(t);
       },
       // bc: equal to the exact solution
       [](double x, double y, double t) {
         return std::exp(0.5 * x) * std::cos(y) * std::cos(t);
       },
       "dddd", "tria"},

      {13, "Mixed Non-Homogeneous Neumann-Dirichlet Mode (ndnd)",
       "Non-polynomial test case with non-homogeneous mixed Neumann and "
       "Dirichlet boundary conditions.",
       // exact_solution: u(x, y, t) = exp(0.5 * x) * cos(y) * cos(t)
       [](double x, double y, double t) {
         return std::exp(0.5 * x) * std::cos(y) * std::cos(t);
       },
       // exact_velocity: du/dt
       [](double x, double y, double t) {
         return -std::exp(0.5 * x) * std::cos(y) * std::sin(t);
       },
       // forcing_term: d2u/dt2 - laplacian(u) = -0.25 * exp(0.5 * x) * cos(y) *
       // cos(t)
       [](double x, double y, double t) {
         return -0.25 * std::exp(0.5 * x) * std::cos(y) * std::cos(t);
       },
       // bc: g(x, y, t) for ordered faces (bottom, right, top, left)
       [](double x, double y, double t) {
         constexpr double tol = 1e-6;

         // Face 0: Bottom (y = 0) -> Neumann: -du/dy
         if (std::abs(y - 0.0) < tol) {
           return std::exp(0.5 * x) * std::sin(0.0) * std::cos(t);  // Gives 0.0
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
       "ndnd", "tria"},

      {.id = 14,
       .name = "wave_2d_mixed_bc",
       .description = "2D wave equation on [0,1]x[0,1] with BCs: "
                      "Left=Neumann, Right=Dirichlet, Bottom/Top=Periodic",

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

       // Forcing term f(x, y, t) = 0 because the solution satisfies
       // the homogeneous equation
       .forcing_term = [](double, double, double) { return 0.0; },

       // Value for the homogeneous Dirichlet condition on the right face
       // (x=1)
       .bc = [](double, double, double) { return 0.0; },

       // Face order: Bottom (p), right (d), top (p), left (n)
       .face_type = "pdpn",
       .mesh_kind = "periodic_y",
       .dim = 2,
       .c_propagation_speed = 1.0},

      {15, "x-periodic wave with Neumann y-boundaries",
       "Manufactured wave periodic in x with homogeneous Neumann conditions in "
       "y.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double omega = pi * std::sqrt(5.0);
         return std::sin(2.0 * pi * x) * std::cos(pi * y) * std::cos(omega * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double omega = pi * std::sqrt(5.0);
         return -omega * std::sin(2.0 * pi * x) * std::cos(pi * y) *
                std::sin(omega * t);
       },
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; }, "npnp", "periodic_x"},

      {16, "manufactured wave on unit disk",
       "Smooth radially symmetric manufactured solution on the unit disk with "
       "homogeneous Dirichlet boundary conditions.",
       // u(x, y, t) = (1 - r^2)^2 cos(omega t), r^2 = x^2 + y^2.
       [](double x, double y, double t) {
         constexpr double omega = 2.0 * M_PI;
         const double r2 = x * x + y * y;
         const double spatial = (1.0 - r2) * (1.0 - r2);
         return spatial * std::cos(omega * t);
       },
       // du/dt = -omega (1 - r^2)^2 sin(omega t).
       [](double x, double y, double t) {
         constexpr double omega = 2.0 * M_PI;
         const double r2 = x * x + y * y;
         const double spatial = (1.0 - r2) * (1.0 - r2);
         return -omega * spatial * std::sin(omega * t);
       },
       // f = u_tt - Delta(u) for c = 1, matching the leapfrog convention.
       [](double x, double y, double t) {
         constexpr double omega = 2.0 * M_PI;
         const double r2 = x * x + y * y;
         const double spatial = (1.0 - r2) * (1.0 - r2);
         const double laplacian = -8.0 + 16.0 * r2;
         return (-omega * omega * spatial - laplacian) * std::cos(omega * t);
       },
       [](double, double, double) { return 0.0; }, "dddd", "circle", "NOT_USED",
       2, 1.0},
      {17, "Dam Break: Gaussian",
       "Gaussian initial perturbation with zero velocity, zero forcing, and "
       "Dirichlet boundary conditions.",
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
       [](double, double, double) {
         return 0.0;  // v0 (zero initial velocity)
       },
       [](double, double, double) {
         return 0.0;  // zero forcing
       },
       [](double, double, double) {
         return 0.0;  // homogeneous Dirichlet BC
       },
       "dddd",  // All faces are Dirichlet (order: bottom, right, top, left)
       "tria", "NOT_USED", 2, 1.0},

      {18, "two_peaks_interference",
       "Two initial Gaussian peaks generating an interference pattern.",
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
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; }, "dddd", "tria", "NOT_USED",
       2, 1.0},

      {19, "gaussian_peak_neumann",
       "Gaussian peak with homogeneous Neumann boundary conditions (reflective "
       "walls).",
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
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; },
       [](double, double, double) {
         return 0.0;
       },       // Homogeneous Neumann: zero normal derivative
       "nnnn",  // All faces are Neumann (bottom, right, top, left)
       "tria", "NOT_USED", 2, 1.0},

      {20, "mixed_sloshing",
       "Gaussian wave guided between Neumann walls and Dirichlet ends (dndn).",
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
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; },
       [](double, double, double) { return 0.0; },
       "dndn",  // Order: bottom(d), right(n), top(d), left(n)
       "tria", "NOT_USED", 2, 1.0},

      {21, "vibrating_drumhead",
       "Fundamental axisymmetric vibration mode of a circular drumhead (Bessel "
       "function J0). Zero forcing.",
       // u(r, t) = J0(k01 * r) * cos(omega * t), where J0(k01) = 0 to satisfy
       // the Dirichlet condition at the boundary r = 1.
       [](double x, double y, double t) {
         constexpr double k01 =
             2.404825557695773;  // First zero of the Bessel function J0
         constexpr double c = 1.0;
         const double omega = c * k01;
         const double r = std::sqrt(x * x + y * y);
         return std::cyl_bessel_j(0, k01 * r) * std::cos(omega * t);
       },
       // du/dt = -omega * J0(k01 * r) * sin(omega * t)
       [](double x, double y, double t) {
         constexpr double k01 = 2.404825557695773;
         constexpr double c = 1.0;
         const double omega = c * k01;
         const double r = std::sqrt(x * x + y * y);
         return -omega * std::cyl_bessel_j(0, k01 * r) * std::sin(omega * t);
       },
       [](double, double, double) { return 0.0; },  // Zero forcing (f = 0)
       [](double, double, double) {
         return 0.0;
       },  // Homogeneous Dirichlet condition at the boundary r = 1
       "dddd", "circle", "NOT_USED", 2, 1.0},

      {.id = 22,
       .name = "wave_2d_standing_waves_simulation",
       .description =
           "Simulation of standing waves generated by "
           "oscillation at the left boundary (x=0). "
           "Rigid walls (Dirichlet = 0) on the right, top and bottom. "
           "Initial state at rest.",

       // Exact solution and velocity are set to nullptr / dummy (not known
       // analytically in advance)
       .exact_solution = [](double, double, double) { return 0.0; },
       .exact_velocity = [](double, double, double) { return 0.0; },

       // No forcing term inside the domain (f = 0)
       .forcing_term = [](double, double, double) { return 0.0; },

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

       // Face order: Bottom (d), right (d), top (d), left (d)
       .face_type = "dddd",
       .mesh_kind = "tria",
       .dim = 2,
       .c_propagation_speed = 1.0},

      {.id = 23,
       .name = "wave_2d_gaussian_disk",
       .description = "Propagation of a Gaussian pulse centered "
                      "at the origin in a unit disk "
                      "[R=1]. Rigid wall (homogeneous Dirichlet) on the "
                      "circular boundary.",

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

       // Initial velocity du/dt(x,y,0) = 0 (initially stationary pulse)
       .exact_velocity = [](double, double, double) { return 0.0; },

       // No forcing term inside the domain (f = 0)
       .forcing_term = [](double, double, double) { return 0.0; },

       // Homogeneous Dirichlet condition on the circular boundary (r = 1)
       .bc = [](double, double, double) { return 0.0; },

       // Boundary-condition notation: entirely Dirichlet boundary ('d')
       .face_type = "dddd",
       .mesh_kind = "circle",
       .dim = 2,
       .c_propagation_speed = 1.0

      },

      {.id = 24,
       .name = "dam_break_simulation",
       .description =
           "2D dam-break simulation: release of an initial water step "
           "in a closed basin with rigid walls. "
           "Initial state at rest with a geometric discontinuity at x = 0.125.",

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

       // Zero initial velocity (fluid initially at rest)
       .exact_velocity = [](double, double, double) { return 0.0; },

       // No forcing term inside the domain (f = 0)
       .forcing_term = [](double, double, double) { return 0.0; },

       // Boundary conditions: closed rigid walls (homogeneous Neumann -> zero
       // normal flux)
       .bc = [](double, double, double) { return 0.0; },

       // Face order: Bottom (n), right (n), top (n), left (n)
       .face_type = "nnnn",
       .mesh_kind = "tria",
       .dim = 2,
       .c_propagation_speed = 1.0},

      {.id = 25,
       .name = "polygonal_mesh_visualization",
       .description =
           "Zero solution test case used to inspect a polygonal mesh in "
           "ParaView.",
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
       .exact_velocity = [](double, double, double) { return 0.0; },
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "nnnn",
       .mesh_kind = "polygonal",
       .vertices_file =
           "examples/assembly/wave/vertices_files/Lake_Como_Vertices.geojson",
       .dim = 2,
       .c_propagation_speed = std::sqrt(9.81 * 161.0),
       .sampling_stride = 12,
       .max_iter = 100},

      {.id = 26,
       .name = "pentagon_mesh_visualization",
       .description =
           "Zero solution test case used to inspect a simple pentagonal mesh "
           "in ParaView.",
       .exact_solution = [](double, double, double) { return 0.0; },
       .exact_velocity = [](double, double, double) { return 0.0; },
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "dddd",
       .mesh_kind = "polygonal",
       .vertices_file =
           "examples/assembly/wave/vertices_files/Pentagon_vertices.geojson",
       .dim = 2,
       .c_propagation_speed = 1.0},

      {.id = 27,
       .name = "concave_polygon_mesh_visualization",
       .description =
           "Zero solution test case used to inspect a concave polygonal mesh "
           "in ParaView.",
       .exact_solution = [](double, double, double) { return 0.0; },
       .exact_velocity = [](double, double, double) { return 0.0; },
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "dddd",
       .mesh_kind = "polygonal",
       .vertices_file =
           "examples/assembly/wave/vertices_files/Concave_L_vertices.geojson",
       .dim = 2,
       .c_propagation_speed = 1.0},

      {.id = 28,
       .name = "complex_concave_mesh_visualization",
       .description =
           "Zero solution test case used to inspect a more complex concave "
           "polygonal mesh in ParaView.",
       .exact_solution = [](double, double, double) { return 0.0; },
       .exact_velocity = [](double, double, double) { return 0.0; },
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "dddd",
       .mesh_kind = "polygonal",
       .vertices_file =
           "examples/assembly/wave/vertices_files/Concave_C_vertices.geojson",
       .dim = 2,
       .c_propagation_speed = 1.0},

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
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "dddd",
       .mesh_kind = "quad",
       .dim = 2,
       .c_propagation_speed = 2.0},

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
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "nnnn",
       .mesh_kind = "quad",
       .dim = 2,
       .c_propagation_speed = 2.0},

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
       .forcing_term = [](double, double, double) { return 0.0; },
       .bc = [](double, double, double) { return 0.0; },
       .face_type = "pppp",
       .mesh_kind = "periodic",
       .dim = 2,
       .c_propagation_speed = 2.0}

  };

  for (const auto& test_case : test_cases) {
    if (test_case.id == id) {
      return test_case;
    }
  }
  throw std::invalid_argument("Test case " + std::to_string(id) + " not found");
}

}  // namespace test_cases

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_TEST_CASES_HPP_
