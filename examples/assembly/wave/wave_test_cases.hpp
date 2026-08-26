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
  bool periodic = true;
  unsigned dim = 2;
  double c_propagation_speed = 1.0;
};

inline const test_case& get_test_case(unsigned id) {
  static const std::vector<test_case> test_cases = {
      {1,
       "traveling wave",
       "Periodic travelling wave with zero forcing term.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return std::cos(2.0 * pi * (x + y - std::sqrt(2.0) * t));
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * pi * std::sqrt(2.0) *
                std::sin(2.0 * pi * (x + y - std::sqrt(2.0) * t));
       },
       [](double, double, double) { return 0.0; }},

      {2,
       "standing wave",
       "Standing wave mode with non-zero forcing term.",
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
       }},

      {3,
       "phase-shifted wave",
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
       }},

      {4,
       "space-time mixed mode",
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
         const double term_t = 2.0 * (std::sin(2.0 * pi * x) +
                                      std::cos(4.0 * pi * y));
         const double term_space = 4.0 * pi * pi * (1.0 + t * t) *
                                  (std::sin(2.0 * pi * x) +
                                   4.0 * std::cos(4.0 * pi * y));
         return term_t + term_space;
       }},

      {5,
       "mixed standing/travelling mode",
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
       }},
      
      {6,
       "space-time mixed mode (Non-homogeneous Dirichlet BC)",
       "Trigonometric spatial terms with non-zero boundary terms and a quadratic time factor.",
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x + 2.0 * y) *
                (1.0 + t * t);
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         return 2.0 * (std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x + 2.0 * y) * t;
       },
       [](double x, double y, double t) {
         constexpr double pi = M_PI;
         const double spatial_base = std::sin(2.0 * pi * x) + std::cos(4.0 * pi * y) + x + 2.0 * y;
         const double term_t = 2.0 * spatial_base;
         const double term_space = 4.0 * pi * pi * (1.0 + t * t) *
                                      (std::sin(2.0 * pi * x) + 4.0 * std::cos(4.0 * pi * y));
         return term_t + term_space;
      },
       false},
      {7,
        "Homogeneous Dirichlet test case",
        "Product of sine terms (zero on boundaries) and a quadratic time factor.",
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
        false}};

  return test_cases.at(id - 1);  // Assuming id matches the index + 1
}

}  // namespace test_cases

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_TEST_CASES_HPP_