// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

// Author: Io e Yeshua

#ifndef VULPES_TIME_INTEGRATION_THETA_METHOD_HPP_
#define VULPES_TIME_INTEGRATION_THETA_METHOD_HPP_

#include <cmath>
#include <iostream>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"

constexpr std::size_t Dim = 2;

namespace vulpes{
    namespace ti{
        using real_t = double;
        class ThetaMethod{
            /**
             * @brief Class describing the time integrator in the case of a Linear ODE,
             *        using the Theta-method to solve the Heat Semi-Discretized problem of type
             *        u_t + A*u = f(t).
             */
            
            public:
            



            private:
            /* Here we define all the main elements needed for the Time Integration:
               - t0: initial time instant of the interval (in general, equal to 0)
               - T: final time instant of the interval
               - u0: initial Cauchy condition (already discretized as a Vector)
               - theta: double, ranged in [0,1]
               - dt: time discretization step of the interval [t0,T]
               - f:  right hand side term of the original heat equation
               */
            real_t t0;
            real_t T;
            la::Vector u0;
            real_t theta;
            real_t dt;
            fe::FeExpressionFunctionWrapper<Dim> force;

        };
    }
}

#endif //