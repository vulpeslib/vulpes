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
  unsigned dim = 2;
  double c_propagation_speed = 1.0;
  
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
       // bc: uguale alla soluzione esatta sulle frontiere Dirichlet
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
       // bc: pari alla soluzione esatta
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
       // bc: g(x, y, t) per facce ordinate (bottom, right, top, left)
       [](double x, double y, double t) {
         constexpr double tol = 1e-6;

         // Face 0: Bottom (y = 0) -> Neumann: -du/dy
         if (std::abs(y - 0.0) < tol) {
           return std::exp(0.5 * x) * std::sin(0.0) * std::cos(t);  // Fa 0.0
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
       .description =
           "Equazione delle onde in 2D su [0,1]x[0,1] con BC: "
           "Sinistra=Neumann, Destra=Dirichlet, Sotto/Sopra=Periodiche",

       // Soluzione esatta: u(x, y, t) = cos(pi/2 * x) * sin(2*pi * y) *
       // cos(omega * t) dove omega = c * sqrt((pi/2)^2 + (2*pi)^2)
       .exact_solution =
           [](double x, double y, double t) {
             constexpr double c = 1.0;
             const double omega =
                 c * std::sqrt(M_PI * M_PI / 4.0 + 4.0 * M_PI * M_PI);
             return std::cos(M_PI_2 * x) * std::sin(2.0 * M_PI * y) *
                    std::cos(omega * t);
           },

       // Velocità esatta (derivata temporale di u): du/dt
       .exact_velocity =
           [](double x, double y, double t) {
             constexpr double c = 1.0;
             const double omega =
                 c * std::sqrt(M_PI * M_PI / 4.0 + 4.0 * M_PI * M_PI);
             return -omega * std::cos(M_PI_2 * x) * std::sin(2.0 * M_PI * y) *
                    std::sin(omega * t);
           },

       // Termine forzante f(x, y, t) = 0 poiché la soluzione soddisfa
       // l'equazione omogenea
       .forcing_term = [](double, double, double) { return 0.0; },

       // Valore per la condizione di Dirichlet omogenea sulla faccia destra
       // (x=1)
       .bc = [](double, double, double) { return 0.0; },

       // Ordine facce: Sotto (p), Destra (d), Sopra (p), Sinistra (n)
       .face_type = "pdpn", .mesh_kind = "periodic_y", .dim = 2,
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

       {
    .id = 16,
    .name = "wave_2d_disk_dirichlet",
    .description = "Equazione delle onde 2D sul disco unitario con BC Dirichlet omogenee e simmetria radiale",
    
    // Soluzione esatta: u(x, y, t) = J_0(alpha * r) * cos(c * alpha * t)
    .exact_solution = [](double x, double y, double t) {
        constexpr double c = 1.0;
        constexpr double alpha = 2.404825557695773; // Prima radice di J_0(x) = 0
        const double r = std::sqrt(x * x + y * y);
        
        // std::cyl_bessel_j richiede C++17 (<cmath>)
        return std::cyl_bessel_j(0, alpha * r) * std::cos(c * alpha * t);
    },

    // Velocità esatta du/dt = -c * alpha * J_0(alpha * r) * sin(c * alpha * t)
    .exact_velocity = [](double x, double y, double t) {
        constexpr double c = 1.0;
        constexpr double alpha = 2.404825557695773;
        const double r = std::sqrt(x * x + y * y);
        
        return -c * alpha * std::cyl_bessel_j(0, alpha * r) * std::sin(c * alpha * t);
    },

    // Termine forzante omogeneo f(x, y, t) = 0
    .forcing_term = [](double, double, double) { 
        return 0.0; 
    },

    // Condizione di Dirichlet omogenea sul bordo r = 1
    .bc = [](double, double, double) { 
        return 0.0; 
    },

    // Notazione per le condizioni al contorno: tutte le facce/bordi sono Dirichlet ('d')
    .face_type = "dddd", 
    .mesh_kind = "circle",
    .dim = 2,
    .c_propagation_speed = 1.0
}

  };

  return test_cases.at(id - 1);  // Assuming id matches the index + 1
}

}  // namespace test_cases

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_TEST_CASES_HPP_
