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

#include "vulpes/fe/fe_expression.hpp"

using namespace vulpes;

template <std::size_t Dim> // Only 2D actually
struct WavePhysics {
  // Forcing term: f = -u_tt + c^2 * delta(u)
  static auto force(
      const std::size_t order, const double& time, const bool is_periodic) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, is_periodic](const auto& pt) {
          constexpr auto pi = M_PI;
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            if (is_periodic) {
              // u = cos(x + y - sqrt(2)*t) --> c = 1 only!
              // f = 0
             return 0.0;
            }
          }
          std::exit(-1); // Other options not implemented yet!
        },
          
        order + 2);
  }

  // Exact solution u(x, t)
  static auto exactSolution(
      const std::size_t order, const double& time, const bool is_periodic) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, is_periodic](const auto& pt) {
          constexpr auto pi = M_PI;
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            if (is_periodic) {
              return std::cos(x + y - std::sqrt(2.0) * time);
            }
          }
          std::exit(-1); // Other options not implemented yet!
        },
        order);
  }

  static auto exactVelocity(
      const std::size_t order, const double& time, const bool is_periodic, const bool use_exact=false, const double dt=1e-6) {
        // Two options: either input the velocity function or compute it via time discretization

        // Idea: to use time discretization compute here a functionwrapper with the solution and evaluate it below

        fe::FeExpressionFunctionWrapper<Dim> v0_expr;

        if(!use_exact){// Since exactSolution is used, this implementation is actually independent of BC

          // Setup functions for the monolateral second-order scheme. Time evaluation happens here
          const auto u_ex_0 = exactSolution(order, time + 0., is_periodic);
          const auto u_ex_dt = exactSolution(order, time + dt, is_periodic);
          const auto u_ex_2dt = exactSolution(order, time + 2.*dt, is_periodic);

          // Build the approximate initial velocity
          v0_expr = fe::FeExpressionFunctionWrapper<Dim>(
            [u_ex_0, u_ex_dt, u_ex_2dt, dt](const auto& pt){
              return (-3 * u_ex_0(pt) + 4 * u_ex_dt(pt) - u_ex_2dt(pt)) / (2. * dt);
            }, 
          order);

        } else {// Manually input the initial velocity

          v0_expr = fe::FeExpressionFunctionWrapper<Dim>(
            [time, is_periodic](const auto& pt){
              if constexpr (Dim == 2){
                const auto x = pt[0];
                const auto y = pt[1];
                if (is_periodic){
                  return std::sqrt(2.0) * std::sin(x + y - std::sqrt(2.0) * time);
                }
              }
              std::exit(-1); // Other options not implemented yet!
            },
          order);
        }
    
        return v0_expr;
      }  
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
