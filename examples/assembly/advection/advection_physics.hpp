#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_

#include <cmath>

#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/la/vector.hpp"

namespace advection_example {

using real_t = double;
constexpr std::size_t dim = 2;

// Pure physics: velocity field, initial condition, exact solution, force
class AdvectionPhysics {
 public:
  AdvectionPhysics(
      real_t velocity_x,
      real_t velocity_y,
      int pulse_power = 4)
      : m_velocity_x(velocity_x),
        m_velocity_y(velocity_y),
        m_pulse_power(pulse_power),
        m_u_init(makeInitialCondition(pulse_power)),
        m_u_exact(makeExactSolution(pulse_power)) {}

  // Physics accessors: velocity and solution expressions
  real_t velocityX() const { return m_velocity_x; }
  real_t velocityY() const { return m_velocity_y; }

  real_t velocityMagnitude() const {
    return std::sqrt(m_velocity_x * m_velocity_x + m_velocity_y * m_velocity_y);
  }

  const auto& initialCondition() const { return m_u_init; }
  const auto& exactSolution() const { return m_u_exact; }

  // Return exact solution at a specific time (accounting for advection)
  // For periodic advection u_t + c.grad(u) = 0, the exact solution is
  // u(x,t) = u_0((x - c*t) mod 1, (y - c*t) mod 1) on [0,1]^2
  vulpes::fe::FeExpressionFunctionWrapper<dim> exactSolutionAtTime(
      real_t final_time) const {
    constexpr real_t pi = 3.14159265358979323846;
    real_t cx = m_velocity_x;
    real_t cy = m_velocity_y;
    int pulse_power = m_pulse_power;
    
    // Compute transport: where did this point come from at t=0?
    real_t shift_x = cx * final_time;
    real_t shift_y = cy * final_time;
    
    auto advected_pulse_time = [pulse_power, pi, shift_x, shift_y](const auto& pt) {
      const real_t x = pt[0];
      const real_t y = pt[1];
      // Inverse-advect: where was this point at t=0?
      real_t x_origin = x - shift_x;
      real_t y_origin = y - shift_y;
      // Periodic wrap to [0, 1]
      x_origin = x_origin - std::floor(x_origin);
      y_origin = y_origin - std::floor(y_origin);
      // Evaluate initial pulse at origin
      const real_t cos_factor_x = (1.0 - std::cos(2.0 * pi * x_origin)) / 2.0;
      const real_t cos_factor_y = (1.0 - std::cos(2.0 * pi * y_origin)) / 2.0;
      return std::pow(cos_factor_x, pulse_power) * std::pow(cos_factor_y, pulse_power);
    };
    
    return vulpes::fe::FeExpressionFunctionWrapper<dim>(advected_pulse_time, 0);
  }

  void force(real_t /*t*/, vulpes::la::Vector& f) const {
    // Pure advection example has no source term.
    f.zero();
  }

 private:
  static vulpes::fe::FeExpressionFunctionWrapper<dim> makeInitialCondition(
      int pulse_power) {
    constexpr real_t pi = 3.14159265358979323846;
    auto cosine_pulse = [pulse_power, pi](const auto& pt) {
      const real_t x = pt[0];
      const real_t y = pt[1];
      const real_t cos_factor_x = (1.0 - std::cos(2.0 * pi * x)) / 2.0;
      const real_t cos_factor_y = (1.0 - std::cos(2.0 * pi * y)) / 2.0;
      return  std::pow(cos_factor_x, pulse_power) * std::pow(cos_factor_y, pulse_power);
    };

    return vulpes::fe::FeExpressionFunctionWrapper<dim>(cosine_pulse, 0);
  }

  static vulpes::fe::FeExpressionFunctionWrapper<dim> makeExactSolution(
      int pulse_power) {
    // Returns initial condition (same as u(t=0)).
    // Use exactSolutionAtTime(t) to get the exact solution at specific times.
    constexpr real_t pi = 3.14159265358979323846;
    auto cosine_pulse = [pulse_power, pi](const auto& pt) {
      const real_t x = pt[0];
      const real_t y = pt[1];
      const real_t cos_factor_x = (1.0 - std::cos(2.0 * pi * x)) / 2.0;
      const real_t cos_factor_y = (1.0 - std::cos(2.0 * pi * y)) / 2.0;
      return std::pow(cos_factor_x, pulse_power) * std::pow(cos_factor_y, pulse_power);
    };

    return vulpes::fe::FeExpressionFunctionWrapper<dim>(cosine_pulse, 0);
  }

  real_t m_velocity_x;
  real_t m_velocity_y;
  int m_pulse_power;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_init;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_exact;  // Same as m_u_init; use exactSolutionAtTime(t) for t > 0
};

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_
