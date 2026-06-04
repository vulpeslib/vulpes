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

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_PHYSICS_HPP_

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>
#include <vector>

#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"

using real_t = double;
constexpr std::size_t dim = 2;
constexpr std::size_t NFields = 3;
constexpr real_t kPi = 3.14159265358979323846;

/**
 * @brief Physics model for periodic 2D linearized shallow-water state.
 */
class ShallowWaterPhysics {
  using ExprFun = vulpes::fe::FeExpressionFunctionWrapper<dim, NFields>;

 public:
  /** @brief All physics input parameters in one struct. */
  struct Config {
    std::string initial_condition = "steady_state";
    std::string equation_set = "linear_swe";
    std::string benchmark = "none";
    real_t gravity = 1.0;
    real_t depth_const = 1.0;
    real_t velocity_x = 0.0;
    real_t velocity_y = 0.0;
    std::size_t pulse_power = 4;
    real_t pulse_center_x = 0.35;
    real_t pulse_center_y = 0.50;
  };

  /**
   * @brief Override config fields with a named benchmark preset.
   *
   * Call this before constructing ShallowWaterPhysics so that all prints
   * and the constructor see the resolved parameters.
   *
   * "none"               -- no-op.
   * "linear_plane_wave" -- plane_wave_x IC, exact solution known, T_final=1/c.
   */
  static void applyBenchmark(Config& cfg) {
    if (cfg.benchmark == "none") {
      return;
    }
    if (cfg.benchmark == "linear_plane_wave") {
      cfg.initial_condition = "plane_wave_x";
      cfg.equation_set = "linear_swe";
      cfg.gravity = 1.0;
      cfg.depth_const = 1.0;
      cfg.velocity_x = 0.0;
      cfg.velocity_y = 0.0;
      return;
    }
    std::cerr << "[warning] Unknown benchmark '" << cfg.benchmark
              << "', ignoring — using supplied parameters.\n";
  }

  /**
   * @brief Construct from a (benchmark-resolved) Config.
   */
  explicit ShallowWaterPhysics(const Config& cfg)
      : m_initial_condition(cfg.initial_condition),
        m_equation_set(cfg.equation_set),
        m_gravity(cfg.gravity),
        m_depth_const(cfg.depth_const),
        m_velocity_x(cfg.velocity_x),
        m_velocity_y(cfg.velocity_y),
        m_pulse_power(cfg.pulse_power),
        m_pulse_center_x(cfg.pulse_center_x),
        m_pulse_center_y(cfg.pulse_center_y),
        m_benchmark(cfg.benchmark),
        m_u_init(makeInitialCondition()),
        m_u_exact(makeExactSolution()) {}

  /** @brief initial condition to be used. */
  std::string initialConditionString() const { return m_initial_condition; }

  /** @brief equation set to be used. */
  std::string equationSet() const { return m_equation_set; }

  /** @brief active benchmark name ("none" if running from raw JSON params). */
  std::string benchmarkName() const { return m_benchmark; }

  /**
   * @brief Required T_final for the active benchmark, or -1 if none.
   * Apply to TimeConfig after construction:
   *   if (physics.benchmarkFinalTime() > 0) tc.final_time =
   * physics.benchmarkFinalTime();
   */
  real_t benchmarkFinalTime() const {
    if (m_benchmark == "linear_plane_wave") {
      return 1.0 / std::sqrt(m_gravity * m_depth_const);
    }
    return -1.0;
  }

  /** @brief X component of the constant background velocity. */
  real_t velocityX() const { return m_velocity_x; }

  /** @brief Y component of the constant background velocity. */
  real_t velocityY() const { return m_velocity_y; }

  /**
   * @brief Conservative bound for velocity magnitude used in CFL selection.
   */
  real_t velocityMagnitude() const {
    return std::sqrt(m_velocity_x * m_velocity_x + m_velocity_y * m_velocity_y);
  }

  /** @brief Gravity constant used by the linear SWE couplings. */
  real_t gravity() const { return m_gravity; }

  /** @brief Constant reference depth used by the linear SWE couplings. */
  real_t depthConst() const { return m_depth_const; }

  /** @brief Wave speed sqrt(g*h0) for linearized shallow water. */
  real_t waveSpeed() const {
    return std::sqrt(std::max<real_t>(0.0, m_gravity * m_depth_const));
  }

  /** @brief Initial condition at a given point. */
  ExprFun::OutputType initialConditionAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    Eigen::Vector<real_t, NFields> out = Eigen::Vector<real_t, NFields>::Zero();

    // Depth
    out[0] = this->depthAtPoint(pt);

    // Velocity
    auto vel = this->velocityAtPoint(pt);
    out[1] = vel[0];  // u
    out[2] = vel[1];  // v
    return out;
  }

  real_t depthAtPoint(const Eigen::Vector<real_t, dim>& pt) const {
    real_t out = 0;

    // Define depth field first, then set velocity fields according to test
    // case.
    if (m_initial_condition == "constant" ||
        m_initial_condition == "steady_state") {
      out = m_depth_const;  // h = h0
    } else if (m_initial_condition == "cosine_pulse") {
      out = m_depth_const + shiftedCosinePulse(pt);  // h = h0 + pulse
    } else if (m_initial_condition == "plane_wave_x") {
      out = std::sin(2.0 * kPi * pt[0]);
    } else {
      // Print an error that test case doesn't exist, and return stop code
      std::cerr << "[error] Unknown initial condition: " << m_initial_condition
                << std::endl;
      return out;
    }

    return out;
  }

  /** @brief Velocity field at one point.  **/
  Eigen::Vector<real_t, dim> velocityAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    Eigen::Vector<real_t, dim> vel;

    if (m_initial_condition == "constant" ||
        m_initial_condition == "cosine_pulse" ||
        m_initial_condition == "plane_wave_x") {
      // Constant (or zero) background velocity.
      vel << m_velocity_x, m_velocity_y;
    } else if (m_initial_condition == "steady_state") {
      // Divergence-free periodic rotational velocity from stream function,
      // plus the user-selected constant background drift.
      // psi(x,y) = (1/pi) sin^2(pi*x) sin^2(pi*y).
      // cx =  d(psi)/dy = sin^2(pi*x) sin(2*pi*y)
      // cy = -d(psi)/dx = -sin(2*pi*x) sin^2(pi*y)
      const real_t sx = std::sin(kPi * pt[0]);
      const real_t sy = std::sin(kPi * pt[1]);
      vel << m_velocity_x + (sx * sx) * std::sin(2.0 * kPi * pt[1]),
          m_velocity_y - std::sin(2.0 * kPi * pt[0]) * (sy * sy);
    } else {
      // Print an error that initial condition doesn't exist, and return stop
      // code
      std::cerr << "[error] Unknown initial condition: " << m_initial_condition
                << std::endl;
      return vel;
    }

    return vel;
  }

  /** @brief Build FE expression of the initial condition. **/
  ExprFun makeInitialCondition() const {
    using FuncT = typename ExprFun::FuncT;
    FuncT wrapper = [this](const Eigen::Vector<real_t, dim>& pt) {
      return this->initialConditionAtPoint(pt);
    };
    return ExprFun(wrapper, 0);
  }

  /** @brief Initial condition FE expression (cached). */
  const auto& initialCondition() const { return m_u_init; }

  /** @brief Exact solution FE expression at t=0 (cached). */
  const auto& exactSolution() const { return m_u_exact; }

  /**
   * @brief Evaluate exact state at a given time for periodic advection.
   */
  ExprFun::OutputType exactStateAtPoint(
      const Eigen::Vector<real_t, dim>& pt, real_t final_time) const {
    if (m_equation_set == "linear_adv") {
      // For forced constant velocity the solution is just advection
      // use constat velocity periodic shifts
      // For periodic transport u_t + c.grad(u) = 0, the exact solution is
      // u(x,t) = u_0((x - c*t) mod 1, (y - c*t) mod 1) on [0,1]^2
      const real_t shift_x = m_velocity_x * final_time;
      const real_t shift_y = m_velocity_y * final_time;
      real_t x_origin = pt[0] - shift_x;
      real_t y_origin = pt[1] - shift_y;
      x_origin = wrapPeriodic(x_origin);
      y_origin = wrapPeriodic(y_origin);
      const Eigen::Vector<real_t, dim> origin = {x_origin, y_origin};
      return initialConditionAtPoint(origin);

    } else if (m_initial_condition == "steady_state") {
      // For steady state, the solution is just the initial condition
      return initialConditionAtPoint(pt);

    } else if (m_benchmark == "linear_plane_wave") {
      // Exact solution for h(x,0)=sin(2pi*x), u=v=0, linear SWE, no drift.
      // h(x,t) = sin(2pi x) cos(omega t)
      // u(x,t) = −sqrt(g/h0) sin(2 pi x) sin(omega t)
      // v(x,t) = 0
      const real_t omega = 2.0 * kPi * waveSpeed();
      ExprFun::OutputType state;
      state[0] = std::sin(2.0 * kPi * pt[0]) * std::cos(omega * final_time);
      state[1] = -std::sqrt(m_gravity / m_depth_const) *
                 std::sin(2.0 * kPi * pt[0]) * std::sin(omega * final_time);
      state[2] = 0.0;
      return state;

    } else if (m_initial_condition == "cosine_pulse") {
      // no exact solution defined for generic cosine_pulse runs
      return ExprFun::OutputType::Zero();
    } else {
      // Print an error that initial condition doesn't exist, and return stop
      // code
      std::cerr << "[error] Unknown initial condition for this equation set: "
                << m_initial_condition << " " << m_equation_set << std::endl;
      return ExprFun::OutputType::Zero();
    }
  }

  /**
   * @brief Return exact solution at a specific time (accounting for advection)
   */
  ExprFun exactSolutionAtTime(real_t final_time) const {
    using FuncT = typename ExprFun::FuncT;
    FuncT solution_in_time =
        [this, final_time](const Eigen::Vector<real_t, dim>& pt) {
          return this->exactStateAtPoint(pt, final_time);
        };
    return ExprFun(solution_in_time, 0);
  }

  /**
   * @brief Build FE expression of the velocity field.
   */
  vulpes::fe::FeExpressionFunctionWrapper<dim, dim> velocityExpression() const {
    using FuncT =
        typename vulpes::fe::FeExpressionFunctionWrapper<dim, dim>::FuncT;
    FuncT velocity = [this](const Eigen::Vector<real_t, dim>& pt) {
      return this->velocityAtPoint(pt);
    };
    return vulpes::fe::FeExpressionFunctionWrapper<dim, dim>(velocity, 0);
  }

  /** @brief Source term (zero for this linearized test model). */
  void force(real_t /*t*/, vulpes::la::Vector& f) const { f.zero(); }

 private:
  static real_t wrapPeriodic(real_t x) { return x - std::floor(x); }

  static real_t wrappedDistance(real_t x, real_t center) {
    return wrapPeriodic(x - center + 0.5);
  }

  real_t shiftedCosinePulse(const Eigen::Vector<real_t, dim>& pt) const {
    const real_t x_shifted = wrappedDistance(pt[0], m_pulse_center_x);
    const real_t y_shifted = wrappedDistance(pt[1], m_pulse_center_y);
    return cosinePulse(x_shifted, y_shifted);
  }

  ExprFun makeExactSolution() const {
    using FuncT = typename ExprFun::FuncT;
    FuncT wrapper = [this](const Eigen::Vector<real_t, dim>& pt) {
      return this->exactStateAtPoint(pt, 0.0);
    };
    return ExprFun(wrapper, 0);
  }

  real_t cosinePulse(real_t x, real_t y) const {
    const real_t cos_factor_x = (1.0 - std::cos(2.0 * kPi * x)) / 2.0;
    const real_t cos_factor_y = (1.0 - std::cos(2.0 * kPi * y)) / 2.0;
    return std::pow(cos_factor_x, m_pulse_power) *
           std::pow(cos_factor_y, m_pulse_power);
  }

  std::string m_initial_condition;
  std::string m_equation_set;
  real_t m_gravity;
  real_t m_depth_const;
  real_t m_velocity_x;
  real_t m_velocity_y;
  std::size_t m_pulse_power;
  real_t m_pulse_center_x;
  real_t m_pulse_center_y;
  std::string m_benchmark;
  ExprFun m_u_init;
  ExprFun m_u_exact;
};

namespace utilities {

/**
 * @brief Minimal concept required by DG assembly-side utilities.
 */
template <typename PhysicsType>
concept PhysicsAssemblyModel = requires(const PhysicsType& physics) {
  physics.velocityAtPoint(Eigen::Vector<double, 2>{});
  physics.velocityExpression();
};

/**
 * @brief Physics concept required by time-evolution projection helpers.
 */
template <typename PhysicsType>
concept PhysicsTimeModel =
    PhysicsAssemblyModel<PhysicsType> && requires(
                                             const PhysicsType& physics,
                                             double t,
                                             const Eigen::Vector<double, 2>& pt,
                                             vulpes::la::Vector& f) {
      physics.initialCondition();
      physics.exactSolutionAtTime(t);
      physics.initialConditionAtPoint(pt);
      physics.exactStateAtPoint(pt, t);
      physics.force(t, f);
    };

/**
 * @brief Extract one component from the 3-component shallow-water state.
 */
template <typename StateType>
inline real_t extractStateComponent(
    const StateType& state, std::size_t component) {
  return state[static_cast<Eigen::Index>(component)];
}

/**
 * @brief Build scalar FE expression for one field component.
 */
template <typename PhysicsType>
inline vulpes::fe::FeExpressionFunctionWrapper<dim> makeComponentExpression(
    const PhysicsType& physics,
    real_t time,
    bool initial,
    std::size_t component) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  using FuncT = typename vulpes::fe::FeExpressionFunctionWrapper<dim>::FuncT;
  FuncT wrapper = [&physics, time, initial,
                   component](const Eigen::Vector<real_t, dim>& pt) {
    const auto state = initial ? physics.initialConditionAtPoint(pt)
                               : physics.exactStateAtPoint(pt, time);
    return extractStateComponent(state, component);
  };
  return vulpes::fe::FeExpressionFunctionWrapper<dim>(wrapper, 0);
}

/**
 * @brief Project 3-field shallow-water state and merge into blocked DG vector.
 *
 * Uses the full blocked mass matrix directly: assembles a scalar RHS for each
 * field and solves M_blocked * u_proj = rhs_blocked once. This avoids any
 * dense extraction of the mass matrix and scales to large meshes.
 */
template <typename PhysicsType, typename DGAssemblyType>
inline vulpes::la::Vector projectStateFromPhysics(
    DGAssemblyType& dg_assembly,
    const PhysicsType& physics,
    real_t time,
    bool initial) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  namespace fe = vulpes::fe;
  namespace assemble = vulpes::assemble;
  auto& context = dg_assembly.getContext();
  auto& dof_handler = context.dof_handler;
  const auto& mesh = dg_assembly.getMesh();
  const auto& cell_to_dof = dof_handler.getCellToDof();
  const std::size_t n_cells = static_cast<std::size_t>(mesh.numCells());

  // For each field, assemble scalar RHS: rhs_f[i] = int_K state_f * phi_i dx.
  // Then merge and solve M_blocked * u_proj = rhs_blocked once.
  using FeSpaceType = std::remove_cvref_t<decltype(context.fe_space)>;
  fe::TestFunction<FeSpaceType> v_scalar(context.fe_space);

  std::vector<vulpes::la::Vector> rhs_fields;
  rhs_fields.reserve(NFields);
  for (std::size_t f = 0; f < NFields; ++f) {
    const auto expr = makeComponentExpression(physics, time, initial, f);
    auto wf_rhs = expr * v_scalar;

    assemble::WeakFormIntegratorSimplexify int_rhs(
        mesh, context.cell_manager, std::tuple(&wf_rhs), std::tuple());

    vulpes::la::Vector rhs_f(dof_handler);
    for (std::size_t cell_id = 0; cell_id < n_cells; ++cell_id) {
      int_rhs.integrate(cell_id);
      rhs_f.insertValues(int_rhs.getIntegral(&wf_rhs), cell_to_dof[cell_id]);
    }
    rhs_f.compress();
    rhs_fields.push_back(std::move(rhs_f));
  }

  const auto rhs_blocked =
      vulpes::la::mergeBlockedVector<NFields>(rhs_fields, dof_handler);

  vulpes::la::Vector projected(dof_handler, NFields);
  vulpes::la::LinearSolver solver(
      vulpes::la::LinearSolver::PrecondOnly, vulpes::la::LinearSolver::LU);
  solver.setOperators(dg_assembly.massMatrix());
  solver.solve(rhs_blocked, projected);
  return projected;
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_PHYSICS_HPP_
