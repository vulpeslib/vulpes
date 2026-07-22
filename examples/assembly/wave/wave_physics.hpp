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

// Manufactured exact solutions and forcing terms for wave equation DG examples.
// Templated on spatial dimension so that 2D and 3D share one file.
//
// Dim == 2, non-periodic:
//   u(x,y,t) = (cos(pi*x)*cos(pi*y) + 2) * exp(-t)
// Dim == 2, biperiodic:
//   u(x,y,t) = sin(2*pi*x) * sin(2*pi*y) * exp(-t)
// Dim == 3 (always non-periodic, zero-flux Neumann/Dirichlet on unit cube):
//   u(x,y,z,t) = cos(pi*x) * cos(pi*y) * cos(pi*z) * exp(-t)

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_

#include <cmath>
#include <cstdlib>

#include "vulpes/fe/fe_expression.hpp"

using namespace vulpes;

template <std::size_t Dim> // Only 2D actually
struct WavePhysics {
  // Forcing term: f = -u_tt + c^2 * delta(u)
  static auto force(
      const std::size_t order, const double& time, const bool is_periodic) {
    using PointType = Eigen::Matrix<double, Dim, 1>;
    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, is_periodic](const PointType& pt) -> double {
          (void)pt;
          (void)time;
          if constexpr (Dim == 2) {
            if (is_periodic) {
              // u = cos(x + y - sqrt(2)*t) --> c = 1 only!
              // f = 0
              return 0.0;
            }
          }
          std::exit(-1);  // Other options not implemented yet!
        },
        order + 2);
  }

  // Exact solution u(x, t)
  static auto exactSolution(
      const std::size_t order, const double& time, const bool is_periodic) {
    using PointType = Eigen::Matrix<double, Dim, 1>;
    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, is_periodic](const PointType& pt) -> double {
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            (void)pt;
            if (is_periodic) {
              return std::cos(x + y - std::sqrt(2.0) * time);
            }
          }
          std::exit(-1);  // Other options not implemented yet!
        },
        order);
  }

  static auto exactVelocity(
      const std::size_t order, const double& time, const bool is_periodic,
      [[maybe_unused]] const bool use_exact = true,
      [[maybe_unused]] const double dt = 1e-6) {
    using PointType = Eigen::Matrix<double, Dim, 1>;
    // Manually input the initial velocity
    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, is_periodic](const PointType& pt) -> double {
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            (void)pt;
            if (is_periodic) {
              return std::sqrt(2.0) * std::sin(x + y - std::sqrt(2.0) * time);
            }
          }
          std::exit(-1);  // Other options not implemented yet!
        },
        order);
  }
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
