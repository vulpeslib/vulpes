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

// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

// Manufactured exact solutions and forcing terms for heat equation DG examples.
// Templated on spatial dimension so that 2D and 3D share one file.
//
// Dim == 2, non-periodic:
//   u(x,y,t) = (cos(pi*x)*cos(pi*y) + 2) * exp(-t)
// Dim == 2, biperiodic:
//   u(x,y,t) = sin(2*pi*x) * sin(2*pi*y) * exp(-t)
// Dim == 3 (always non-periodic, zero-flux Neumann/Dirichlet on unit cube):
//   u(x,y,z,t) = cos(pi*x) * cos(pi*y) * cos(pi*z) * exp(-t)

#ifndef VULPES_EXAMPLES_ASSEMBLY_HEAT_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_HEAT_PHYSICS_HPP_

#include <cmath>

#include "vulpes/fe/fe_expression.hpp"

using namespace vulpes;

template <std::size_t Dim>
struct HeatPhysics {
  // Forcing term: f = -u_t + delta(u)
  static auto force(
      const std::size_t order, const double& time, const bool is_periodic) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, is_periodic](const auto& pt) {
          constexpr auto pi = M_PI;
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            if (is_periodic) {
              // u = sin(2*pi*x)*sin(2*pi*y)*exp(-t)
              // f = (8*pi^2 - 1) * sin(2*pi*x)*sin(2*pi*y)*exp(-t)
              return (8.0 * pi * pi - 1.0) * std::sin(2 * pi * x) *
                     std::sin(2 * pi * y) * std::exp(-time);
            } else {
              // u = (cos(pi*x)*cos(pi*y) + 2)*exp(-t)
              // f = -(cos*cos + 2)*exp(-t) + 2*pi^2*cos*cos*exp(-t)
              return -(std::cos(pi * x) * std::cos(pi * y) + 2) *
                         std::exp(-time) +
                     2 * pi * pi * std::cos(pi * x) * std::cos(pi * y) *
                         std::exp(-time);
            }
          } else {
            // Dim == 3: u = cos(pi*x)*cos(pi*y)*cos(pi*z)*exp(-t)
            // f = (-1 + 3*pi^2) * cos*cos*cos * exp(-t)
            const auto x = pt[0];
            const auto y = pt[1];
            const auto z = pt[2];
            return -(std::cos(pi * x) * std::cos(pi * y) * std::cos(pi * z)) *
                       std::exp(-time) +
                   3 * pi * pi * std::cos(pi * x) * std::cos(pi * y) *
                       std::cos(pi * z) * std::exp(-time);
          }
        },
        order + 2);
  }

  // The expressions keep a reference to the time: a temporary would dangle.
  static void force(std::size_t, double&&, bool) = delete;

  // Exact solution u(x, t); like force(), reads the time by reference
  static auto exactSolution(
      const std::size_t order, const double& time, const bool is_periodic) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, is_periodic](const auto& pt) {
          constexpr auto pi = M_PI;
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            if (is_periodic) {
              return std::sin(2 * pi * x) * std::sin(2 * pi * y) *
                     std::exp(-time);
            } else {
              return (std::cos(pi * x) * std::cos(pi * y) + 2) *
                     std::exp(-time);
            }
          } else {
            return std::cos(pi * pt[0]) * std::cos(pi * pt[1]) *
                   std::cos(pi * pt[2]) * std::exp(-time);
          }
        },
        order);
  }
  static void exactSolution(std::size_t, double&&, bool) = delete;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_HEAT_PHYSICS_HPP_
