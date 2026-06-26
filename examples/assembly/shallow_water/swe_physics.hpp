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

#include "runtime_utilities.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/utils/pcout.hpp"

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
    // Depth IC: "constant", "cosine_pulse", "plane_wave", "poincare_wave",
    //           "linear_geostrophic_balance", "zonal_geostrophic_balance",
    //           "balanced_jet"
    std::string ic_depth = "constant";
    // Velocity IC: "constant", "non_div_rot_stream", "zero", "poincare_wave",
    //              "linear_geostrophic_balance", "zonal_geostrophic_balance",
    //              "balanced_jet"
    std::string ic_vel = "constant";
    std::string equation_set = "linear_swe";
    std::string benchmark = "none";
    real_t gravity = 1.0;
    real_t depth_const = 1.0;
    real_t coriolis_parameter = 0.0;
    real_t velocity_x = 0.0;
    real_t velocity_y = 0.0;
    real_t jet_u0 = 0.1;
    // Amplitude of the depth perturbation for the unstable_jet IC.
    // Two Gaussians of this height are added to h_bal(y) to trigger
    // instability. Should be O(h0 * 0.01) -- small enough to be a perturbation,
    // large enough to trigger instability quickly (default 0.1 matches h0=10).
    real_t jet_pert_amp = 0.1;
    std::size_t pulse_power = 4;
    real_t pulse_center_x = 0.35;
    real_t pulse_center_y = 0.50;
    // Amplitude of the plane-wave IC.
    // h = h0 + amp*(sin(2pi*x)+sin(2pi*y)) for both linear and nonlinear SWE.
    // Must satisfy amp < h0/2 for nonlinear_swe (otherwise h can reach zero).
    real_t wave_amplitude = 1.0;
    // Numerical stabilization for the nonlinear SWE face fluxes.
    // method: "central" (none), "global_rusanov" (c0=sqrt(g*h0)),
    //         "local_rusanov" (cell-avg sqrt(g*h)), "godunov" (not
    //         implemented).
    // parameter: dimensionless multiplier of the characteristic speed
    // (default 1.0).
    std::string stabilization_method = "global_rusanov";
    real_t stabilization_parameter = 1.0;
    // Integrator backend policy. One of:
    //   "simplexify_only"  -- Gauss quadrature for every weak form (default).
    //   "qfree_simplexify" -- qfree for naturally polynomial forms (no
    //                         projection overhead); simplexify otherwise.
    //   "qfree_only"       -- prefer qfree everywhere, projecting
    //                         non-polynomial coefficients when needed.
    std::string integration_type = "simplexify_only";
  };

  /**
   * @brief Override config fields with a named benchmark preset.
   *
   * Call this before constructing ShallowWaterPhysics so that all prints
   * and the constructor see the resolved parameters.
   *
   * Benchmarks set ic_depth and ic_vel; they do NOT override equation_set.
   * All physics constants (g, h0, velocity, T_final) are taken from JSON
   * unless noted. Any field that changes value is announced.
   *
   * "none"                        -- no-op; use ic_depth/ic_vel from JSON.
   * "linear_plane_wave"           -- ic_depth=plane_wave,       ic_vel=zero.
   * "cosine_pulse"                -- ic_depth=cosine_pulse, ic_vel=constant.
   * "linear_inertia_gravity_wave" -- ic_depth=poincare_wave,
   * ic_vel=poincare_wave. Requires coriolis_parameter != 0. T_final =
   * 2*pi/omega_P. "linear_geostrophic_balance"   --
   * ic_depth/ic_vel=linear_geostrophic_balance. Exact steady state for
   * linear_swe only (nonlinear terms unbalanced). Galilean-shifted when u0 !=
   * 0. T_final from JSON. "zonal_geostrophic_balance" --
   * ic_depth/ic_vel=zonal_geostrophic_balance. Zonal flow u=jet_u0*sin(2pi*y),
   * v=0; h=h0+(f*jet_u0/(g*2pi))*cos(2pi*y). Exact steady state for both
   * linear_swe and nonlinear_swe. T_final from JSON.
   * "linear_adv_h_const_non_div"  -- ic_depth=constant,
   * ic_vel=non_div_rot_stream. Also enforces velocity_x == velocity_y
   * (symmetric Galilean shift).
   */
  static void applyBenchmark(Config& cfg) {
    if (cfg.benchmark == "none") {
      return;
    }
    auto announce = [&](const std::string& field, const std::string& from,
                        const std::string& to) {
      if (from != to) {
        pcout << "[benchmark:" << cfg.benchmark << "] " << field << ": "
                  << from << " -> " << to << "\n";
      }
    };
    /**
    auto announceReal = [&](const std::string& field, real_t from, real_t to) {
      if (from != to) {
        pcout << "[benchmark:" << cfg.benchmark << "] " << field << ": "
                  << from << " -> " << to << "\n";
      }
    };
    **/
    if (cfg.benchmark == "linear_plane_wave") {
      announce("ic_depth", cfg.ic_depth, "plane_wave");
      announce("ic_vel", cfg.ic_vel, "zero");
      cfg.ic_depth = "plane_wave";
      cfg.ic_vel = "zero";
      return;
    }
    if (cfg.benchmark == "linear_inertia_gravity_wave") {
      announce("ic_depth", cfg.ic_depth, "poincare_wave");
      announce("ic_vel", cfg.ic_vel, "poincare_wave");
      cfg.ic_depth = "poincare_wave";
      cfg.ic_vel = "poincare_wave";
      return;
    }
    if (cfg.benchmark == "cosine_pulse") {
      announce("ic_depth", cfg.ic_depth, "cosine_pulse");
      announce("ic_vel", cfg.ic_vel, "constant");
      cfg.ic_depth = "cosine_pulse";
      cfg.ic_vel = "constant";
      return;
    }
    if (cfg.benchmark == "linear_geostrophic_balance") {
      announce("ic_depth", cfg.ic_depth, "linear_geostrophic_balance");
      announce("ic_vel", cfg.ic_vel, "linear_geostrophic_balance");
      cfg.ic_depth = "linear_geostrophic_balance";
      cfg.ic_vel = "linear_geostrophic_balance";
      return;
    }
    if (cfg.benchmark == "zonal_geostrophic_balance") {
      announce("ic_depth", cfg.ic_depth, "zonal_geostrophic_balance");
      announce("ic_vel", cfg.ic_vel, "zonal_geostrophic_balance");
      cfg.ic_depth = "zonal_geostrophic_balance";
      cfg.ic_vel = "zonal_geostrophic_balance";
      return;
    }
    if (cfg.benchmark == "linear_adv_h_const_non_div") {
      announce("ic_depth", cfg.ic_depth, "constant");
      announce("ic_vel", cfg.ic_vel, "non_div_rot_stream");
      cfg.ic_depth = "constant";
      cfg.ic_vel = "non_div_rot_stream";
      return;
    }
    if (cfg.benchmark == "unstable_jet") {
      announce("ic_depth", cfg.ic_depth, "unstable_jet");
      announce("ic_vel", cfg.ic_vel, "balanced_jet");
      cfg.ic_depth = "unstable_jet";
      cfg.ic_vel = "balanced_jet";
      return;
    }
    if (cfg.benchmark == "balanced_jet") {
      announce("ic_depth", cfg.ic_depth, "balanced_jet");
      announce("ic_vel", cfg.ic_vel, "balanced_jet");
      cfg.ic_depth = "balanced_jet";
      cfg.ic_vel = "balanced_jet";
      // Nondimensional parameters matching Peixoto & Schreiber (2019) regime
      // on [0,1]^2 (paper uses Earth-scale dimensional values Lx=Ly=2*pi*a,
      // g=9.80616, f=2*Omega, h0=10 km, jet_u0=50 m/s):
      //   g=1, h0=1  -> c=1 (Froude ~ jet_u0/c)
      //   f=4        -> Ro = jet_u0/(f*L_jet) ~ 0.1/(4*0.25) = 0.1
      //   (geostrophic) jet_u0=0.1 -> h_bal ~ (f/g)*jet_u0*L_jet ~ 0.1*h0
      //   (linear regime)
      // Set T_final large enough to observe steady-state drift (e.g.
      // T_final=5).
      return;
    }
    throw std::invalid_argument(
        "Unknown benchmark '" + cfg.benchmark +
        "'. Valid benchmarks: none, linear_plane_wave, cosine_pulse, "
        "linear_inertia_gravity_wave, linear_geostrophic_balance, "
        "zonal_geostrophic_balance, linear_adv_h_const_non_div, "
        "balanced_jet, unstable_jet.");
  }

  /**
   * @brief Construct from a (benchmark-resolved) Config.
   */
  explicit ShallowWaterPhysics(const Config& cfg)
      : m_ic_depth(cfg.ic_depth),
        m_ic_vel(cfg.ic_vel),
        m_equation_set(cfg.equation_set),
        m_gravity(cfg.gravity),
        m_depth_const(cfg.depth_const),
        m_coriolis(cfg.coriolis_parameter),
        m_velocity_x(cfg.velocity_x),
        m_velocity_y(cfg.velocity_y),
        m_jet_u0(cfg.jet_u0),
        m_jet_pert_amp(cfg.jet_pert_amp),
        m_pulse_power(cfg.pulse_power),
        m_pulse_center_x(cfg.pulse_center_x),
        m_pulse_center_y(cfg.pulse_center_y),
        m_benchmark(cfg.benchmark),
        m_wave_amplitude(cfg.wave_amplitude),
        m_stabilization_method(cfg.stabilization_method),
        m_stabilization_parameter(cfg.stabilization_parameter),
        m_integration_type(cfg.integration_type),
        m_jet_h_profile(buildBalancedJetProfile(
            cfg.jet_u0, cfg.coriolis_parameter, cfg.gravity, cfg.depth_const)),
        m_u_init(makeInitialCondition()),
        m_u_exact(makeExactSolution()) {
    // Validate equation set: only the linear and nonlinear SWE are supported.
    // Fail fast on a typo so we never silently run a different model than
    // requested (cf. the benchmark check in applyBenchmark).
    if (m_equation_set != "linear_swe" && m_equation_set != "nonlinear_swe") {
      throw std::invalid_argument(
          "Unknown equation_set '" + m_equation_set +
          "'. Valid options: linear_swe, nonlinear_swe.");
    }
    // Validate integrator policy: only the three documented options are
    // supported. Fail fast on a typo (cf. equation_set above).
    if (m_integration_type != "simplexify_only" &&
        m_integration_type != "qfree_simplexify" &&
        m_integration_type != "qfree_only") {
      throw std::invalid_argument(
          "Unknown integration_type '" + m_integration_type +
          "'. Valid options: simplexify_only, qfree_simplexify, qfree_only.");
    }
    // Validate plane_wave IC for nonlinear case: total depth h = h0 + amp*wave
    // where max(wave) = 2. Require h0 > 2*amp strictly so h stays positive.
    if (m_ic_depth == "plane_wave" && m_equation_set == "nonlinear_swe") {
      if (m_depth_const <= 2.0 * m_wave_amplitude) {
        throw std::invalid_argument(
            "plane_wave IC with nonlinear_swe: depth_const (" +
            std::to_string(m_depth_const) +
            ") must be strictly greater than 2 * wave_amplitude (" +
            std::to_string(2.0 * m_wave_amplitude) +
            "). Reduce wave_amplitude (e.g. 0.1 for weakly nonlinear) "
            "or increase depth_const.");
      }
    }
  }

  /** @brief Human-readable IC label used for output filenames and prints. */
  std::string initialConditionString() const {
    if (m_benchmark != "none") {
      return m_benchmark;
    }
    return "h_" + m_ic_depth + "_v_" + m_ic_vel;
  }

  /** @brief equation set to be used. */
  std::string equationSet() const { return m_equation_set; }
  const std::string& stabilizationMethod() const {
    return m_stabilization_method;
  }
  real_t stabilizationParameter() const { return m_stabilization_parameter; }

  /** @brief Integrator backend policy: "simplexify_only", "qfree_simplexify",
   *  or "qfree_only". */
  const std::string& integrationType() const { return m_integration_type; }

  /** @brief Compact physics-parameter string for output filenames. */
  std::string parametersString() const {
    auto f = [](real_t v) { return utilities::formatRealForPath(v, 3); };
    const std::string sm = m_stabilization_method == "central"          ? "cent"
                           : m_stabilization_method == "global_rusanov" ? "grus"
                           : m_stabilization_method == "local_rusanov"  ? "lrus"
                           : m_stabilization_method == "local_hll"
                               ? "lhll"
                               : m_stabilization_method;
    return "g" + f(m_gravity) + "_h" + f(m_depth_const) + "_f" + f(m_coriolis) +
           "_u" + f(m_velocity_x) + "_v" + f(m_velocity_y) + "_stab_" + sm +
           "_" + f(m_stabilization_parameter);
  }

  /** @brief active benchmark name ("none" if running from raw JSON params). */
  std::string benchmarkName() const { return m_benchmark; }

  /**
   * @brief Compute benchmark T_final, print if it differs from current_t_final,
   * and return the new value. Returns current_t_final unchanged if no override.
   */
  real_t benchmarkFinalTime(real_t current_t_final) const {
    real_t new_t_final = current_t_final;
    if (m_benchmark == "linear_plane_wave") {
      new_t_final = 1.0 / std::sqrt(m_gravity * m_depth_const);
    } else if (m_benchmark == "linear_inertia_gravity_wave") {
      new_t_final = 2.0 * kPi / poincareFrequency();
    }
    if (new_t_final != current_t_final) {
      pcout << "[benchmark:" << m_benchmark
                << "] T_final: " << current_t_final << " -> " << new_t_final
                << "\n";
    }
    return new_t_final;
  }

  /** @brief X component of the constant background velocity. */
  real_t velocityX() const { return m_velocity_x; }

  /** @brief Y component of the constant background velocity. */
  real_t velocityY() const { return m_velocity_y; }

  /** @brief Constant background advection velocity u_0 = (U0, V0) as a vector.
   *  Used as the coefficient of the advection operator A_adv (not part of the
   *  prognostic perturbation state). */
  Eigen::Vector<real_t, dim> backgroundVelocity() const {
    return Eigen::Vector<real_t, dim>{m_velocity_x, m_velocity_y};
  }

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

  /** @brief Coriolis parameter f (f-plane). */
  real_t coriolisParameter() const { return m_coriolis; }

  /** @brief Poincare (inertia-gravity) frequency for wave number k=2*pi.
   *  omega_P = sqrt(g*h0*(2*pi)^2 + f^2). Equals 2*pi*c when f=0. */
  real_t poincareFrequency() const {
    const real_t ck = 2.0 * kPi * waveSpeed();
    return std::sqrt(ck * ck + m_coriolis * m_coriolis);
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
    if (m_ic_depth == "constant") {
      return m_depth_const;
    } else if (m_ic_depth == "cosine_pulse") {
      return m_depth_const + shiftedCosinePulse(pt);
    } else if (m_ic_depth == "plane_wave") {
      // Total depth: h0 + amp*(sin(2pi*x) + sin(2pi*y)).
      // The h0 mode is a steady state of both linear and nonlinear SWE
      // (zero velocity => div(hu)=0 => d_t h = 0 for the constant part).
      // Must satisfy amp < h0/2 so h stays positive (checked in constructor
      // for nonlinear_swe).
      return m_depth_const + m_wave_amplitude * (std::sin(2.0 * kPi * pt[0]) +
                                                 std::sin(2.0 * kPi * pt[1]));
    } else if (m_ic_depth == "poincare_wave") {
      // Total depth: h0 + perturbation. Perturbation at t=0:
      // h'(x,y,0) = amp * (h0*k/omega_P)*(cos(k*x) + cos(k*y))
      // Scaled by wave_amplitude so the regime matches the plane_wave test.
      const real_t omega_p = poincareFrequency();
      const real_t h_amp =
          m_wave_amplitude * m_depth_const * 2.0 * kPi / omega_p;
      return m_depth_const + h_amp * (std::cos(2.0 * kPi * pt[0]) +
                                      std::cos(2.0 * kPi * pt[1]));
    } else if (m_ic_depth == "linear_geostrophic_balance") {
      // Total depth: h0 + perturbation. Perturbation from linear geostrophic
      // balance g*h_x = f*v, g*h_y = -f*u with stream function
      // psi=(1/2pi)*cos(2pi*x)*cos(2pi*y): h' =
      // -(f/(g*2pi))*cos(2pi*x)*cos(2pi*y) NOTE: exact steady state for
      // linear_swe only; nonlinear terms are unbalanced.
      return m_depth_const - (m_coriolis / (m_gravity * 2.0 * kPi)) *
                                 std::cos(2.0 * kPi * pt[0]) *
                                 std::cos(2.0 * kPi * pt[1]);
    } else if (m_ic_depth == "zonal_geostrophic_balance") {
      // Zonal flow: u = jet_u0*sin(2pi*y), v = 0.
      // Nonlinear balance dh/dy = -f*u/g integrates to:
      // h(y) = h0 + (f*jet_u0)/(g*2pi) * cos(2pi*y)
      // Exact steady state for both linear_swe and nonlinear_swe.
      return m_depth_const + (m_coriolis * m_jet_u0 / (m_gravity * 2.0 * kPi)) *
                                 std::cos(2.0 * kPi * pt[1]);
    } else if (m_ic_depth == "balanced_jet") {
      // Geostrophic balance d_y h = -(f/g)*u_jet; integrate 0->y by quadrature.
      return balancedJetDepthAtY(pt[1]);
    } else if (m_ic_depth == "unstable_jet") {
      // Balanced jet depth + two Gaussian bumps to trigger barotropic
      // instability. Positions (0.25, 0.25) and (0.75, 0.25): symmetric in x,
      // at the jet peak. k=300 gives Gaussian width ~1/sqrt(k)~0.06; Peixoto &
      // Schreiber use k=1000 which is under-resolved at typical mesh levels.
      // Distance is computed with periodic wrapping.
      constexpr real_t k = 300.0;
      auto pdist2 = [](real_t a, real_t ac) {
        real_t d = std::abs(a - ac);
        return std::min(d, 1.0 - d);
      };
      const real_t dx1 = pdist2(pt[0], 0.25), dy1 = pdist2(pt[1], 0.25);
      const real_t dx2 = pdist2(pt[0], 0.75), dy2 = pdist2(pt[1], 0.25);
      const real_t d1 = dx1 * dx1 + dy1 * dy1;
      const real_t d2 = dx2 * dx2 + dy2 * dy2;
      return balancedJetDepthAtY(pt[1]) +
             m_jet_pert_amp * (std::exp(-k * d1) + std::exp(-k * d2));
    }
    std::cerr << "[error] Unknown ic_depth: " << m_ic_depth << std::endl;
    return 0.0;
  }

  /** @brief Velocity field at one point.  **/
  Eigen::Vector<real_t, dim> velocityAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    Eigen::Vector<real_t, dim> vel;
    if (m_ic_vel == "constant") {
      vel << m_velocity_x, m_velocity_y;
    } else if (m_ic_vel == "zero") {
      // Zero perturbation velocity; background advection enters only through
      // the advection operator, not the prognostic state.
      vel << 0.0, 0.0;
    } else if (m_ic_vel == "non_div_rot_stream") {
      // psi(x,y) = (1/pi)*sin^2(pi*x)*sin^2(pi*y)
      // u =  d(psi)/dy = sin^2(pi*x)*sin(2*pi*y)
      // v = -d(psi)/dx = -sin(2*pi*x)*sin^2(pi*y)
      const real_t sx = std::sin(kPi * pt[0]);
      const real_t sy = std::sin(kPi * pt[1]);
      vel << (sx * sx) * std::sin(2.0 * kPi * pt[1]),
          -std::sin(2.0 * kPi * pt[0]) * (sy * sy);
    } else if (m_ic_vel == "poincare_wave") {
      // Sum of x-mode and y-mode Poincare waves at t=0, scaled by
      // wave_amplitude. x-mode: u_x = amp*cos(k*x),            v_x =
      // amp*(f/omega_P)*sin(k*x) y-mode: u_y = amp*(f/omega_P)*sin(k*y), v_y =
      // amp*cos(k*y)
      const real_t omega_p = poincareFrequency();
      const real_t f_ov_w = m_coriolis / omega_p;
      vel << m_wave_amplitude * (std::cos(2.0 * kPi * pt[0]) +
                                 f_ov_w * std::sin(2.0 * kPi * pt[1])),
          m_wave_amplitude * (f_ov_w * std::sin(2.0 * kPi * pt[0]) +
                              std::cos(2.0 * kPi * pt[1]));
    } else if (m_ic_vel == "linear_geostrophic_balance") {
      // From stream function psi = (1/2pi)*cos(2pi*x)*cos(2pi*y):
      // u = d(psi)/dy = -cos(2pi*x)*sin(2pi*y)
      // v = -d(psi)/dx = sin(2pi*x)*cos(2pi*y)
      vel << -std::cos(2.0 * kPi * pt[0]) * std::sin(2.0 * kPi * pt[1]),
          std::sin(2.0 * kPi * pt[0]) * std::cos(2.0 * kPi * pt[1]);
    } else if (m_ic_vel == "zonal_geostrophic_balance") {
      // Zonal flow: u = jet_u0*sin(2pi*y), v = 0.
      // Balanced by h(y) = h0 + (f*jet_u0/(g*2pi))*cos(2pi*y).
      vel << m_jet_u0 * std::sin(2.0 * kPi * pt[1]), 0.0;
    } else if (m_ic_vel == "balanced_jet") {
      // Zonal jet u = jet_u0 * sin^81(2*pi*y), v = 0.
      const real_t sy = std::sin(2.0 * kPi * pt[1]);
      vel << m_jet_u0 * std::pow(sy, 81), 0.0;
    } else {
      std::cerr << "[error] Unknown ic_vel: " << m_ic_vel << std::endl;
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
    // Dispatch on benchmark name. SWE exact solutions require linear_swe;
    if (m_benchmark == "linear_plane_wave" && m_equation_set == "linear_swe") {
      // x-mode: h_x = amp*sin(2pi*(x-U0*t))*cos(omega*t)
      //         u_x = -amp*sqrt(g/h0)*cos(2pi*(x-U0*t))*sin(omega*t)
      // y-mode: h_y = amp*sin(2pi*(y-V0*t))*cos(omega*t)
      //         v_y = -amp*sqrt(g/h0)*cos(2pi*(y-V0*t))*sin(omega*t)
      // Scaled by m_wave_amplitude so exact solution matches IC.
      const real_t omega = 2.0 * kPi * waveSpeed();
      const real_t xs = wrapPeriodic(pt[0] - m_velocity_x * final_time);
      const real_t ys = wrapPeriodic(pt[1] - m_velocity_y * final_time);
      const real_t cos_wt = std::cos(omega * final_time);
      const real_t sin_wt = std::sin(omega * final_time);
      const real_t c_inv = std::sqrt(m_gravity / m_depth_const);
      ExprFun::OutputType state;
      // h0 is a steady state; the wave perturbation evolves as a plane wave.
      state[0] = m_depth_const +
                 m_wave_amplitude *
                     (std::sin(2.0 * kPi * xs) + std::sin(2.0 * kPi * ys)) *
                     cos_wt;
      state[1] = -m_wave_amplitude * c_inv * std::cos(2.0 * kPi * xs) * sin_wt;
      state[2] = -m_wave_amplitude * c_inv * std::cos(2.0 * kPi * ys) * sin_wt;
      return state;
    }

    if (m_benchmark == "linear_inertia_gravity_wave" &&
        m_equation_set == "linear_swe") {
      // Sum of x-mode and y-mode Poincare waves, each Galilean-shifted.
      // x-mode: phi_x = k*(x-U0*t) - omega_P*t
      //   h_x = (h0*k/omega_P)*cos(phi_x)
      //   u_x = cos(phi_x),  v_x = (f/omega_P)*sin(phi_x)
      // y-mode: phi_y = k*(y-V0*t) - omega_P*t
      //   h_y = (h0*k/omega_P)*cos(phi_y)
      //   u_y = (f/omega_P)*sin(phi_y),  v_y = cos(phi_y)
      const real_t k = 2.0 * kPi;
      const real_t omega_p = poincareFrequency();
      const real_t f_ov_w = m_coriolis / omega_p;
      const real_t h_amp = m_wave_amplitude * m_depth_const * k / omega_p;
      const real_t xs = wrapPeriodic(pt[0] - m_velocity_x * final_time);
      const real_t ys = wrapPeriodic(pt[1] - m_velocity_y * final_time);
      const real_t phi_x = k * xs - omega_p * final_time;
      const real_t phi_y = k * ys - omega_p * final_time;
      ExprFun::OutputType state;
      state[0] = h_amp * (std::cos(phi_x) + std::cos(phi_y));
      state[1] =
          m_wave_amplitude * (std::cos(phi_x) + f_ov_w * std::sin(phi_y));
      state[2] =
          m_wave_amplitude * (f_ov_w * std::sin(phi_x) + std::cos(phi_y));
      return state;
    }

    if (m_benchmark == "linear_geostrophic_balance" &&
        m_equation_set == "linear_swe") {
      // Linear geostrophic balance is a steady state only for linear_swe.
      // With background velocity the state is Galilean-shifted.
      const real_t xs = wrapPeriodic(pt[0] - m_velocity_x * final_time);
      const real_t ys = wrapPeriodic(pt[1] - m_velocity_y * final_time);
      return initialConditionAtPoint({xs, ys});
    }

    if (m_benchmark == "zonal_geostrophic_balance") {
      // Exact steady state for both linear_swe and nonlinear_swe.
      return initialConditionAtPoint(pt);
    }

    if (m_benchmark == "linear_adv_h_const_non_div" &&
        m_equation_set == "linear_swe") {
      // h constant + div-free velocity => pure scalar advection on u,v.
      const real_t xs = wrapPeriodic(pt[0] - m_velocity_x * final_time);
      const real_t ys = wrapPeriodic(pt[1] - m_velocity_y * final_time);
      return initialConditionAtPoint({xs, ys});
    }

    if (m_benchmark == "balanced_jet") {
      // Geostrophic balance => exact steady state; exact = IC for all t.
      return initialConditionAtPoint(pt);
    }

    // "none", "cosine_pulse", or any other benchmark: return IC as reference.
    return initialConditionAtPoint(pt);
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

  // Precompute h_bal at n+1 equally spaced y-points in [0,1] by trapezoidal
  // integration of d_y h = -(f/g)*u_jet, u_jet = jet_u0*sin^81(2*pi*y).
  // Total depth: h0 + integral; profile[0] = h0 so h > 0 for nonlinear_swe.
  // Returns a vector of size n+1; index i maps to y = i/n.
  static std::vector<real_t> buildBalancedJetProfile(
      real_t jet_u0, real_t f, real_t g, real_t h0, std::size_t n = 1000) {
    std::vector<real_t> profile(n + 1, h0);
    if (g == 0.0) {
      return profile;
    }
    const real_t dy = 1.0 / static_cast<real_t>(n);
    auto u_jet = [jet_u0](real_t y) {
      const real_t sy = std::sin(2.0 * kPi * y);
      return jet_u0 * std::pow(sy, 81);
    };
    for (std::size_t i = 1; i <= n; ++i) {
      const real_t y0 = (i - 1) * dy;
      const real_t y1 = i * dy;
      profile[i] =
          profile[i - 1] - (f / g) * 0.5 * (u_jet(y0) + u_jet(y1)) * dy;
    }
    return profile;
  }

  // Linearly interpolate h_bal from the precomputed profile at any y in [0,1].
  real_t balancedJetDepthAtY(real_t y) const {
    const std::size_t n = m_jet_h_profile.size() - 1;
    const real_t t = y * static_cast<real_t>(n);
    const auto i = static_cast<std::size_t>(t);
    if (i >= n) {
      return m_jet_h_profile[n];
    }
    const real_t frac = t - static_cast<real_t>(i);
    return m_jet_h_profile[i] * (1.0 - frac) + m_jet_h_profile[i + 1] * frac;
  }

  real_t cosinePulse(real_t x, real_t y) const {
    const real_t cos_factor_x = (1.0 - std::cos(2.0 * kPi * x)) / 2.0;
    const real_t cos_factor_y = (1.0 - std::cos(2.0 * kPi * y)) / 2.0;
    return std::pow(cos_factor_x, m_pulse_power) *
           std::pow(cos_factor_y, m_pulse_power);
  }

  std::string m_ic_depth;
  std::string m_ic_vel;
  std::string m_equation_set;
  real_t m_gravity;
  real_t m_depth_const;
  real_t m_coriolis;
  real_t m_velocity_x;
  real_t m_velocity_y;
  real_t m_jet_u0;
  real_t m_jet_pert_amp;
  std::size_t m_pulse_power;
  real_t m_pulse_center_x;
  real_t m_pulse_center_y;
  std::string m_benchmark;
  real_t m_wave_amplitude;
  std::string m_stabilization_method;
  real_t m_stabilization_parameter;
  std::string m_integration_type;
  // Precomputed 1D profile of h_bal(y) for the balanced_jet IC.
  // Stored before m_u_init so it is ready when makeInitialCondition() runs.
  std::vector<real_t> m_jet_h_profile;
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
  using MeshT = std::remove_cvref_t<decltype(mesh)>;
  const std::size_t n_cells = static_cast<std::size_t>(mesh.nLocEntity(MeshT::self_dim));

  // For each field, assemble scalar RHS: rhs_f[i] = int_K state_f * phi_i dx.
  // Then merge and solve M_blocked * u_proj = rhs_blocked once.
  using FeSpaceType = std::remove_cvref_t<decltype(context.fe_space)>;
  fe::TestFunction<FeSpaceType> v_scalar(context.fe_space);

  PetscSynchronizedPrintf(PETSC_COMM_WORLD, "[rank %d] projectState: start\n",
                          vulpes::mpi::rank());
  PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);

  std::vector<vulpes::la::Vector> rhs_fields;
  rhs_fields.reserve(NFields);
  for (std::size_t f = 0; f < NFields; ++f) {
    PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                            "[rank %d] field %zu: making expr\n",
                            vulpes::mpi::rank(), f);
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    const auto expr = makeComponentExpression(physics, time, initial, f);
    auto wf_rhs = expr * v_scalar;

    PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                            "[rank %d] field %zu: constructing integrator\n",
                            vulpes::mpi::rank(), f);
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    assemble::WeakFormIntegratorSimplexify int_rhs(
        mesh, context.cell_manager, std::tuple(&wf_rhs), std::tuple());

    PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                            "[rank %d] field %zu: constructing vector\n",
                            vulpes::mpi::rank(), f);
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    vulpes::la::Vector rhs_f(dof_handler);
    for (std::size_t cell_id = 0; cell_id < n_cells; ++cell_id) {
      PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                              "[rank %d] field %zu: integrate cell %zu\n",
                              vulpes::mpi::rank(), f, cell_id);
      PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
      int_rhs.integrate(cell_id);
      rhs_f.insertValues(int_rhs.getIntegral(&wf_rhs), cell_to_dof[cell_id]);
    }
    PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                            "[rank %d] field %zu: compress\n",
                            vulpes::mpi::rank(), f);
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    rhs_f.compress();
    rhs_fields.push_back(std::move(rhs_f));
  }

  PetscSynchronizedPrintf(PETSC_COMM_WORLD, "[rank %d] mergeBlockedVector\n",
                          vulpes::mpi::rank());
  PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
  const auto rhs_blocked =
      vulpes::la::mergeBlockedVector<NFields>(rhs_fields, dof_handler);

  // PCLU on MPIAIJ requires a parallel direct solver (MUMPS/SuperLU_DIST).
  // The DG mass matrix is block-diagonal (no cross-rank coupling), so
  // BlockJacobi + default ILU sub-solver gives the exact inverse.
  const auto pc_type = MeshT::parallel()
                           ? vulpes::la::LinearSolver::BlockJacobi
                           : vulpes::la::LinearSolver::LU;
  PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                          "[rank %d] creating projected vector\n",
                          vulpes::mpi::rank());
  PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
  vulpes::la::Vector projected(dof_handler, NFields);
  {
    PetscSynchronizedPrintf(PETSC_COMM_WORLD,
                            "[rank %d] constructing solver\n",
                            vulpes::mpi::rank());
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    vulpes::la::LinearSolver solver(
        vulpes::la::LinearSolver::PrecondOnly, pc_type);
    PetscSynchronizedPrintf(PETSC_COMM_WORLD, "[rank %d] setOperators\n",
                            vulpes::mpi::rank());
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    solver.setOperators(dg_assembly.massMatrix());
    PetscSynchronizedPrintf(PETSC_COMM_WORLD, "[rank %d] solve\n",
                            vulpes::mpi::rank());
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
    solver.solve(rhs_blocked, projected);
    PetscSynchronizedPrintf(PETSC_COMM_WORLD, "[rank %d] solve done\n",
                            vulpes::mpi::rank());
    PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
  }  // solver (KSPDestroy) actually fires here
  PetscSynchronizedPrintf(PETSC_COMM_WORLD, "[rank %d] ~solver done\n",
                          vulpes::mpi::rank());
  PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT);
  return projected;
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_PHYSICS_HPP_
