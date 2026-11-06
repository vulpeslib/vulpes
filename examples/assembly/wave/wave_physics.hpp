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
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Expressions of a wave test case (wave_test_cases.hpp) for the DG forms.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_PHYSICS_HPP_

#include <cstddef>

#include "examples/assembly/wave/wave_test_cases.hpp"
#include "vulpes/fe/fe_expression.hpp"

using namespace vulpes;

template <std::size_t Dim>
struct WavePhysics {
  static_assert(Dim == 2, "The wave test cases are two-dimensional");
  using TestCase = wave_example::TestCase;

  // Boundary data: u on Dirichlet faces, du/dn on Neumann faces
  static auto boundaryData(
      const std::size_t order, const double& time, const TestCase& test_case) {
    return expression(test_case.bc, time, order + 2);
  }

  // Forcing term: f = u_tt - c^2 delta(u)
  static auto force(
      const std::size_t order, const double& time, const TestCase& test_case) {
    return expression(test_case.forcing_term, time, order + 2);
  }

  // Exact solution u(x, t)
  static auto exactSolution(
      const std::size_t order, const double& time, const TestCase& test_case) {
    return expression(test_case.exact_solution, time, order);
  }

  // Exact velocity u_t(x, t)
  static auto exactVelocity(
      const std::size_t order, const double& time, const TestCase& test_case) {
    return expression(test_case.exact_velocity, time, order);
  }

  // The expressions keep a reference to the time: a temporary would dangle.
  static void boundaryData(std::size_t, double&&, const TestCase&) = delete;
  static void force(std::size_t, double&&, const TestCase&) = delete;
  static void exactSolution(std::size_t, double&&, const TestCase&) = delete;
  static void exactVelocity(std::size_t, double&&, const TestCase&) = delete;

 private:
  static auto expression(
      const wave_example::ScalarFunction& function,
      const double& time,
      const std::size_t order) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [&function, &time](const auto& pt) {
          return function(pt[0], pt[1], time);
        },
        order);
  }
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_PHYSICS_HPP_
