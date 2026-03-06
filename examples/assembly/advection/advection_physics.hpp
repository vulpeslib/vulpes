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
      return 10.0 + std::pow(cos_factor_x, pulse_power) * std::pow(cos_factor_y, pulse_power);
    };

    return vulpes::fe::FeExpressionFunctionWrapper<dim>(cosine_pulse, 0);
  }

  static vulpes::fe::FeExpressionFunctionWrapper<dim> makeExactSolution(
      int pulse_power) {
    constexpr real_t pi = 3.14159265358979323846;
    // For periodic advection, exact solution is IC at final time
    auto advected_pulse = [pulse_power, pi](const auto& pt) {
      const real_t x = pt[0];
      const real_t y = pt[1];
      const real_t cos_factor_x = (1.0 - std::cos(2.0 * pi * x)) / 2.0;
      const real_t cos_factor_y = (1.0 - std::cos(2.0 * pi * y)) / 2.0;
      return 10.0+ std::pow(cos_factor_x, pulse_power) * std::pow(cos_factor_y, pulse_power);
    };

    return vulpes::fe::FeExpressionFunctionWrapper<dim>(advected_pulse, 0);
  }

  real_t m_velocity_x;
  real_t m_velocity_y;
  int m_pulse_power;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_init;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_exact;
};

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_PHYSICS_HPP_
