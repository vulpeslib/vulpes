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

// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_

#include <cmath>

#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/la/vector.hpp"

using real_t = double;
constexpr std::size_t dim = 2;
constexpr real_t kPi = 3.14159265358979323846;

// Physics of the problem:
//    velocity field, initial condition, exact solution, force
//    operators (in weak forms)
class AdvectionPhysics {
 public:
  AdvectionPhysics(
      real_t velocity_x, real_t velocity_y, std::size_t pulse_power = 4,
      bool variable_velocity = false)
      : m_velocity_x(velocity_x),
        m_velocity_y(velocity_y),
        m_pulse_power(pulse_power),
        m_variable_velocity(variable_velocity),
        m_u_init(makeInitialCondition()),
        m_u_exact(makeExactSolution()) {}

  // Physics accessors: velocity and solution expressions
  real_t velocityX() const { return m_velocity_x; }
  real_t velocityY() const { return m_velocity_y; }

  real_t velocityMagnitude() const {
    if (m_variable_velocity) {
      // For psi(x,y) = -sin(pi*x) cos(pi*y),
      // c(x,y) = (pi sin(pi*x) sin(pi*y), pi cos(pi*x) cos(pi*y)).
      // The maximum speed over [0,1]^2 is pi.
      return kPi;
    }
    return std::sqrt(m_velocity_x * m_velocity_x + m_velocity_y * m_velocity_y);
  }

  bool isVariableVelocity() const { return m_variable_velocity; }

  Eigen::Vector<real_t, dim> velocityAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    Eigen::Vector<real_t, dim> vel;

    if (m_variable_velocity) {
      // Divergence-free velocity derived from stream function
          // psi(x,y) = -sin(k*x)*cos(k*y), k = pi.
          // cx =  d(psi)/dy = k * sin(k*x) * sin(k*y)
          // cy = -d(psi)/dx = k * cos(k*x) * cos(k*y)
      const real_t k = kPi;
          vel << k * std::sin(k * pt[0]) * std::sin(k * pt[1]),
            k * std::cos(k * pt[0]) * std::cos(k * pt[1]);
    } else {
      // Constant velocity.
      vel << m_velocity_x, m_velocity_y;
    }

    return vel;
  }

  const auto& initialCondition() const { return m_u_init; }
  const auto& exactSolution() const { return m_u_exact; }

  // Return exact solution at a specific time (accounting for advection)
  // For periodic advection u_t + c.grad(u) = 0, the exact solution is
  // u(x,t) = u_0((x - c*t) mod 1, (y - c*t) mod 1) on [0,1]^2
  vulpes::fe::FeExpressionFunctionWrapper<dim> exactSolutionAtTime(
      real_t final_time) const {
    // For variable velocity, exact solution is not available analytically;
    // return a fresh copy of the initial condition as a placeholder.
    if (m_variable_velocity) {
      return makeInitialCondition();
    }

    real_t cx = m_velocity_x;
    real_t cy = m_velocity_y;
    real_t shift_x = cx * final_time;
    real_t shift_y = cy * final_time;
    auto advected_pulse_time = [this, shift_x, shift_y](const auto& pt) {
      const real_t x = pt[0];
      const real_t y = pt[1];
      real_t x_origin = x - shift_x;
      real_t y_origin = y - shift_y;
      x_origin = x_origin - std::floor(x_origin);
      y_origin = y_origin - std::floor(y_origin);
      return this->cosinePulse(x_origin, y_origin);
    };
    return vulpes::fe::FeExpressionFunctionWrapper<dim>(advected_pulse_time, 0);
  }

  vulpes::fe::FeExpressionFunctionWrapper<dim, dim> velocityExpression() const {
    return vulpes::fe::FeExpressionFunctionWrapper<dim, dim>(
        [this](const auto& pt) { return this->velocityAtPoint(pt); },
        0);
  }

  void force(real_t /*t*/, vulpes::la::Vector& f) const {
    // Pure advection example has no source term.
    f.zero();
  }

 private:
  vulpes::fe::FeExpressionFunctionWrapper<dim> makeInitialCondition() const {
    auto wrapper = [this](const auto& pt) {
      return this->cosinePulse(pt[0], pt[1]);
    };
    return vulpes::fe::FeExpressionFunctionWrapper<dim>(wrapper, 0);
  }

  vulpes::fe::FeExpressionFunctionWrapper<dim> makeExactSolution() const {
    auto wrapper = [this](const auto& pt) {
      return this->cosinePulse(pt[0], pt[1]);
    };
    return vulpes::fe::FeExpressionFunctionWrapper<dim>(wrapper, 0);
  }

  real_t cosinePulse(real_t x, real_t y) const {
    const real_t cos_factor_x = (1.0 - std::cos(2.0 * kPi * x)) / 2.0;
    const real_t cos_factor_y = (1.0 - std::cos(2.0 * kPi * y)) / 2.0;
    return std::pow(cos_factor_x, m_pulse_power) *
           std::pow(cos_factor_y, m_pulse_power);
  }

  real_t m_velocity_x;
  real_t m_velocity_y;
  std::size_t m_pulse_power;
  bool m_variable_velocity;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_init;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_exact;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_
