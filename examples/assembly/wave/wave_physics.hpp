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

// Author: Andrea Cassarà <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Manufactured exact solutions and forcing terms for wave equation DG examples.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_

#include <cmath>
#include <cstdlib>

#include "examples/assembly/wave/wave_test_cases.hpp"
#include "vulpes/fe/fe_expression.hpp"

using namespace vulpes;

// unsigned test_case = 5; Choose among differet test cases (1,2,3,4)

template <std::size_t Dim>  // Only 2D actually
struct WavePhysics {
  std::string get_face_type_string(unsigned test_number) {
    const auto test_case = test_cases::get_test_case(test_number);
    return test_case.face_type;
  }

  static bool isPeriodicBc(const std::string& face_type) {
    const bool vertical =
        face_type.size() >= 3 && face_type[0] == 'p' && face_type[2] == 'p';
    const bool horizontal =
        face_type.size() >= 4 && face_type[1] == 'p' && face_type[3] == 'p';
    return vertical || horizontal;
  }

  static std::string boundaryConditionType(unsigned test_number) {
    const auto test_case = test_cases::get_test_case(test_number);
    return test_case.face_type;
  }

  static auto get_boundary_condition(
      const std::size_t order,
      const double& time,
      const bool is_periodic,
      unsigned test_number) {
    const auto test_case = test_cases::get_test_case(test_number);
    if (Dim != test_case.dim ||
        is_periodic != isPeriodicBc(test_case.face_type)) {
      std::cerr << "Invalid test case for the specified dimensions or boundary "
                   "conditions."
                << std::endl;
      std::exit(-1);
    }

    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, test_case](const auto& pt) {
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            return test_case.bc(x, y, time);
          }
          std::exit(-1);
        },
        order + 2);
  }

  // Forcing term: f = -u_tt + c^2 * delta(u)
  static auto force(
      const std::size_t order,
      const double& time,
      const bool is_periodic,
      unsigned test_number) {
    const auto test_case = test_cases::get_test_case(test_number);
    if (Dim != test_case.dim ||
        is_periodic != isPeriodicBc(test_case.face_type)) {
      std::cerr << "Invalid test case for the specified dimensions or boundary "
                   "conditions."
                << std::endl;
      std::exit(-1);
    }

    return fe::FeExpressionFunctionWrapper<Dim>(
        [&time, test_case](const auto& pt) {
          if constexpr (Dim == 2) {  // Only 2D implemented for now
            const auto x = pt[0];
            const auto y = pt[1];

            return test_case.forcing_term(x, y, time);
          }
        },
        order + 2);
  }

  // Exact solution u(x, t)
  static auto exactSolution(
      const std::size_t order,
      const double& time,
      const bool is_periodic,
      unsigned test_number) {
    const auto test_case = test_cases::get_test_case(test_number);

    if (Dim != test_case.dim ||
        is_periodic != isPeriodicBc(test_case.face_type)) {
      std::cerr << "Invalid test case for the specified dimensions or boundary "
                   "conditions."
                << std::endl;
      std::exit(-1);
    }

    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, test_case](const auto& pt) {
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            return test_case.exact_solution(x, y, time);
          }
          std::exit(-1);
        },
        order);
  }

  static auto exactVelocity(
      const std::size_t order,
      const double& time,
      const bool is_periodic,
      unsigned test_number) {  // Exact velocity u_t(x, t)
    const auto test_case = test_cases::get_test_case(test_number);

    if (Dim != test_case.dim ||
        is_periodic != isPeriodicBc(test_case.face_type)) {
      std::cerr << "Invalid test case for the specified dimensions or boundary "
                   "conditions."
                << std::endl;
      std::exit(-1);
    }

    return fe::FeExpressionFunctionWrapper<Dim>(
        [time, test_case](const auto& pt) {
          if constexpr (Dim == 2) {
            const auto x = pt[0];
            const auto y = pt[1];
            return test_case.exact_velocity(x, y, time);
          }
          std::exit(-1);
        },
        order);
  }
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_PHYSICS_HPP_
