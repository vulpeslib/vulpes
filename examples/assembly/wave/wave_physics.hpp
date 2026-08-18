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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Manufactured exact solutions and forcing terms for wave equation DG examples.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_

#include <cmath>
#include <cstdlib>

#include "vulpes/fe/fe_expression.hpp"

using namespace vulpes;

//unsigned test_case = 5; Choose among differet test cases (1,2,3,4)

template <std::size_t Dim> // Only 2D actually
struct WavePhysics {
  // Forcing term: f = -u_tt + c^2 * delta(u)
  static auto force(
      const std::size_t order, const double& time, const bool is_periodic, unsigned test_number) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, is_periodic, test_number](const auto& pt) {
          constexpr auto pi = M_PI;
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];

            if (is_periodic) {
              // u = cos(x + y - sqrt(2)*t) --> c = 1 only!
              // f = 0
              switch (test_number) {
                case 1:
                  return 0.0;
                case 2:
                  return 4 * pi * pi * std::cos(2 * pi * x) *
                         std::cos(2 * pi * y) * std::cos(2 * pi * time);
                case 3:
                  return -8 * pi * pi * std::sin(2 * pi * (x + y - 2.0 * time));
                case 4: {
                  double term_t =
                      2.0 * (std::sin(2 * pi * x) + std::cos(4 * pi * y));
                  double term_space =
                      4 * pi * pi * (1.0 + time * time) *
                      (std::sin(2 * pi * x) + 4.0 * std::cos(4 * pi * y));
                  return term_t + term_space;
                }
                case 5: {
                  return 16.0 * pi * pi *
                         (std::cos(2 * pi * x) * std::sin(4 * pi * y) *
                              std::cos(2 * pi * time) +
                          std::sin(4 * pi * x) * std::cos(2 * pi * y) *
                              std::sin(2 * pi * time));
                }
                default:
                  std::exit(-1);
              }
            }
          }
          std::exit(-1);  // Other options not implemented yet!
        },

        order + 2);
  }

  // Exact solution u(x, t)
  static auto exactSolution(
      const std::size_t order, const double& time, const bool is_periodic, unsigned test_number) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, is_periodic, test_number](const auto& pt) {
          constexpr auto pi = M_PI;
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            if (is_periodic) {
              switch (test_number) {
                case 1:
                  return std::cos(2 * pi * (x + y - std::sqrt(2.0) * time));
                case 2:
                  return std::cos(2 * pi * x) * std::cos(2 * pi * y) *
                         std::cos(2 * pi * time);
                case 3:
                  return std::sin(2 * pi * (x + y - 2.0 * time));
                case 4:
                  return (std::sin(2 * pi * x) + std::cos(4 * pi * y)) *
                         (1.0 + time * time);
                case 5:
                  return std::cos(2 * pi * x) * std::sin(4 * pi * y) *
                             std::cos(2 * pi * time) +
                         std::sin(4 * pi * x) * std::cos(2 * pi * y) *
                             std::sin(2 * pi * time);
                default:
                  std::exit(-1);
              }
            }
          }
          std::exit(-1);  // Other options not implemented yet!
        },
        order);
  }

  static auto exactVelocity(
<<<<<<< HEAD
      const std::size_t order, const double& time, const bool is_periodic, unsigned test_number) { // Exact velocity u_t(x, t)
        // Manually input the initial velocity

        return fe::FeExpressionFunctionWrapper<Dim>(
          [time, is_periodic, test_number](const auto& pt){
            if constexpr (Dim == 2){
              const auto x = pt[0];
              const auto y = pt[1];
              constexpr auto pi = M_PI;
            if (is_periodic){
              switch (test_number) {
=======
      const std::size_t order, const double& time, const bool is_periodic) {
    // Manually input the initial velocity

    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, is_periodic](const auto& pt) {
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            constexpr auto pi = M_PI;
            if (is_periodic) {
              switch (test_case) {
>>>>>>> 32f57d3d89e1ae2b4f92a98a108c8d6cc4942697
                case 1:
                  return 2 * pi * std::sqrt(2.0) *
                         std::sin(2 * pi * (x + y - std::sqrt(2.0) * time));
                case 2:
                  return -2 * pi * std::cos(2 * pi * x) * std::cos(2 * pi * y) *
                         std::sin(2 * pi * time);
                case 3:
                  return -4 * pi * std::cos(2 * pi * (x + y - 2.0 * time));
                case 4:
                  return 2.0 * (std::sin(2 * pi * x) + std::cos(4 * pi * y)) *
                         time;
                case 5:
                  return -2 * pi * std::cos(2 * pi * x) * std::sin(4 * pi * y) *
                             std::sin(2 * pi * time) +
                         2 * pi * std::sin(4 * pi * x) * std::cos(2 * pi * y) *
                             std::cos(2 * pi * time);
                default:
                  std::exit(-1);
              }
            }
          }
          std::exit(-1);  // Other options not implemented yet!
        },
        order);
  }
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
