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
#include "swe_constants.hpp"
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
constexpr real_t kPi = swe_constants::pi;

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
    //           "balanced_jet", "stationary_vortex"
    std::string ic_depth = "constant";
    // Velocity IC: "constant", "non_div_rot_stream", "zero", "poincare_wave",
    //              "linear_geostrophic_balance", "zonal_geostrophic_balance",
    //              "balanced_jet", "stationary_vortex"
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
    // Peak azimuthal speed of the stationary_vortex benchmark [m/s].
    real_t vortex_u0 = 40.0;
    // Radius of maximum wind R = vortex_radius_fraction*Lx. Keep small
    // (default 0.08) so the Gaussian's periodic images are negligible.
    real_t vortex_radius_fraction = 0.08;
    // stationary_vortex profile, both peaking at vortex_u0 at R:
    //   "gaussian" -- u_theta = U*(r/R)*exp((1-(r/R)^2)/2) (default).
    //   "cos_bump" -- h = h0 - D*cos^(2n)(pi*r/(2*r0)) for r < r0, h0
    //                 outside, D and r0 derived, exactly periodic.
    std::string vortex_profile = "gaussian";
    // Exponent n of "cos_bump" (u in C^(2n-2), h in C^(2n-1)).
    std::size_t vortex_bump_power = 4;
    std::size_t pulse_power = 4;
    real_t pulse_center_x = 0.35;
    real_t pulse_center_y = 0.50;
    // Amplitude of the plane-wave IC.
    // h = h0 + amp*(sin(2pi*x)+sin(2pi*y)) for both linear and nonlinear SWE.
    // Must satisfy amp < h0/2 for nonlinear_swe (otherwise h can reach zero).
    real_t wave_amplitude = 1.0;
    // Numerical stabilization for the SWE face fluxes (both equation sets).
    // method: "central" (none), "global_rusanov" (c0=sqrt(g*h0)),
    //         "local_rusanov" (cell-avg sqrt(g*h)), "godunov" (not
    //         implemented).
    // parameter: dimensionless multiplier of the characteristic speed
    // (default 1.0). linear_swe uses the rest-state limit of these methods,
    // alpha = stabilization_parameter*c/2 with c=sqrt(g*h0) (all three
    // dissipative methods coincide there); "central" gives alpha=0.
    std::string stabilization_method = "global_rusanov";
    real_t stabilization_parameter = 1.0;
    // Where the momentum penalty acts (both equation sets). One of:
    //   "cartesian" -- componentwise jump [[F_i]] (default).
    //   "normal"    -- normal component [[F.n]]*n_i, tangential jump left
    //                  undamped; preserves discrete linear geostrophic
    //                  balance for beta > 0.
    // With cross_penalization=false (or for linear_swe, always) the jumps
    // are [[u_i]] and [[u.n]]*n_i. Does not affect the depth-equation
    // penalty, which is always alpha[[h]].
    std::string penalty_form = "cartesian";
    // Energy-conjugate penalization: the depth flux is penalized by
    // (alpha/g)[[B_h]] (B_h = dE/dh) and the momentum flux by
    // (alpha/avg(h))[[F_h]] (F_h = h u = dE/du), or by its normal component
    // with penalty_form "normal". false: same-variable penalties
    // alpha[[h]], alpha[[u_i]]. Applies to "nonlinear_swe" only.
    bool cross_penalization = true;
    // Vorticity reconstruction used by the residual's rotational term (NL-4,
    // (zeta+f)*u^perp). Does NOT affect the diagnostic vorticity used for
    // enstrophy/potential enstrophy, which always uses the strong-form L2
    // projection (see DGAssembly::computeVorticity). One of:
    //   "elementwise"      -- differentiate the modal expansion directly via
    //                         GradProjExpr, per element (default, current
    //                         behaviour).
    //   "weak_curl_upwind" -- average-trace weak curl (eq:weakcurl) with the
    //                         face average replaced by an upwind pick;
    //                         introduces dissipation into the zeta
    //                         reconstruction.
    std::string vorticity_reconstruction = "elementwise";
    // Strength of the upwind correction in "weak_curl_upwind" (ignored
    // otherwise): u^gamma.t = avg(u_h.t) + (gamma/2)*sign(avg(u_h).n)*
    // [[u_h.t]]. gamma=1 is the upwind trace, gamma=0 the average trace;
    // gamma>1 gives extra tangential damping, useful with penalty_form
    // "normal", which leaves the tangential jump undamped.
    real_t vorticity_upwind_strength = 1.0;
    // Integrator backend policy. One of:
    //   "simplexify_only"  -- Gauss quadrature for every weak form (default).
    //   "qfree_simplexify" -- qfree for naturally polynomial forms (no
    //                         projection overhead); simplexify otherwise.
    std::string integration_type = "simplexify_only";
    // Physical domain size. Set to 0 to use the mesh bounding box as-is
    // (non-dimensional mode). Non-zero values trigger mesh rescaling and make
    // all IC formulas dimensional (coordinates in [0,Lx] x [0,Ly]).
    // Supports expressions, e.g. "2*pi*6371000" for an Earth-scale domain.
    real_t Lx = 1.0;
    real_t Ly = 1.0;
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
   * "stationary_vortex"           -- ic_depth/ic_vel=stationary_vortex.
   * Radially symmetric vortex in gradient-wind balance (vortex_u0,
   * vortex_radius_fraction, vortex_profile, vortex_bump_power). Exact steady
   * state for nonlinear_swe. T_final from JSON.
   */
  static void applyBenchmark(Config& cfg) {
    if (cfg.benchmark == "none") {
      return;
    }
    auto announce = [&](const std::string& field, const std::string& from,
                        const std::string& to) {
      if (from != to) {
        pcout << "[benchmark:" << cfg.benchmark << "] " << field << ": " << from
              << " -> " << to << "\n";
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
    if (cfg.benchmark == "stationary_vortex") {
      announce("ic_depth", cfg.ic_depth, "stationary_vortex");
      announce("ic_vel", cfg.ic_vel, "stationary_vortex");
      cfg.ic_depth = "stationary_vortex";
      cfg.ic_vel = "stationary_vortex";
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
      // on [0,1]^2 (the reference uses Earth-scale values Lx=Ly=2*pi*a,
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
        "balanced_jet, unstable_jet, stationary_vortex.");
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
        m_vortex_u0(cfg.vortex_u0),
        m_vortex_radius_fraction(cfg.vortex_radius_fraction),
        m_vortex_profile(cfg.vortex_profile),
        m_vortex_bump_power(cfg.vortex_bump_power),
        m_pulse_power(cfg.pulse_power),
        m_pulse_center_x(cfg.pulse_center_x),
        m_pulse_center_y(cfg.pulse_center_y),
        m_benchmark(cfg.benchmark),
        m_wave_amplitude(cfg.wave_amplitude),
        m_stabilization_method(cfg.stabilization_method),
        m_stabilization_parameter(cfg.stabilization_parameter),
        m_penalty_form(cfg.penalty_form),
        m_cross_penalization(cfg.cross_penalization),
        m_vorticity_reconstruction(cfg.vorticity_reconstruction),
        m_vorticity_upwind_strength(cfg.vorticity_upwind_strength),
        m_integration_type(cfg.integration_type),
        m_Lx(cfg.Lx),
        m_Ly(cfg.Ly),
        m_jet_h_profile(buildBalancedJetProfile(
            cfg.jet_u0,
            cfg.coriolis_parameter,
            cfg.gravity,
            cfg.depth_const,
            cfg.Ly)),
        m_vortex_bump(makeCosBumpVortex(cfg)),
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

    if (m_Lx <= 0.0 || m_Ly <= 0.0) {
      throw std::invalid_argument(
          "ShallowWaterPhysics: Lx and Ly must be strictly positive (got Lx=" +
          std::to_string(m_Lx) + ", Ly=" + std::to_string(m_Ly) + ").");
    }
    // Validate integrator policy: only the two documented options are
    // supported. Fail fast on a typo (cf. equation_set above).
    if (m_integration_type != "simplexify_only" &&
        m_integration_type != "qfree_simplexify") {
      throw std::invalid_argument(
          "Unknown integration_type '" + m_integration_type +
          "'. Valid options: simplexify_only, qfree_simplexify.");
    }
    // Validate vorticity reconstruction: only the two documented options
    // are supported. Fail fast on a typo (cf. integration_type above).
    if (m_vorticity_reconstruction != "elementwise" &&
        m_vorticity_reconstruction != "weak_curl_upwind") {
      throw std::invalid_argument(
          "Unknown vorticity_reconstruction '" + m_vorticity_reconstruction +
          "'. Valid options: elementwise, weak_curl_upwind.");
    }
    if (m_penalty_form != "cartesian" && m_penalty_form != "normal") {
      throw std::invalid_argument(
          "Unknown penalty_form '" + m_penalty_form +
          "'. Valid options: cartesian, normal.");
    }
    if (m_vortex_profile != "gaussian" && m_vortex_profile != "cos_bump") {
      throw std::invalid_argument(
          "Unknown vortex_profile '" + m_vortex_profile +
          "'. Valid options: gaussian, cos_bump.");
    }
    if (m_vortex_profile == "cos_bump") {
      const real_t R = vortexRadius();
      pcout << "[stationary_vortex] cos_bump n=" << m_vortex_bump_power
            << ": D=" << m_vortex_bump.depth
            << " m, r0=" << m_vortex_bump.radius << " m ("
            << m_vortex_bump.radius / m_Lx
            << " Lx), max u_theta=" << R * cosBumpAngularVelocity(R)
            << " m/s at R=" << R << " m (" << m_vortex_radius_fraction << " Lx)"
            << std::endl;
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
    // Small-amplitude reference: under nonlinear_swe, these benchmarks'
    // exact solution is still the linear_swe solution (see exactStateAtPoint).
    if (m_equation_set == "nonlinear_swe" &&
        (m_benchmark == "linear_plane_wave" ||
         m_benchmark == "linear_inertia_gravity_wave" ||
         m_benchmark == "linear_geostrophic_balance" ||
         m_benchmark == "linear_adv_h_const_non_div")) {
      pcout << "[benchmark:" << m_benchmark
            << "] equation_set=nonlinear_swe: error is reported against the "
               "linear_swe exact solution (small-amplitude reference)."
            << std::endl;
    }
    // stationary_vortex is a nonlinear gradient-wind steady state; under
    // linear_swe it has no exact solution, so exactStateAtPoint falls back
    // to the IC and the reported error is not a true convergence measure.
    if (m_equation_set == "linear_swe" && m_benchmark == "stationary_vortex") {
      pcout << "[warning] benchmark stationary_vortex has no exact solution "
               "for equation_set=linear_swe; error is reported against the "
               "initial condition."
            << std::endl;
    }
  }

  /** @brief Human-readable IC label used for output filenames and prints. */
  std::string initialConditionString() const {
    // A non-default vortex profile is appended to the label.
    const bool vortex =
        m_ic_depth == "stationary_vortex" || m_ic_vel == "stationary_vortex";
    const std::string vp = (vortex && m_vortex_profile != "gaussian")
                               ? "_" + m_vortex_profile
                               : "";
    if (m_benchmark != "none") {
      return m_benchmark + vp;
    }
    return "h_" + m_ic_depth + "_v_" + m_ic_vel + vp;
  }

  /** @brief equation set to be used. */
  std::string equationSet() const { return m_equation_set; }
  const std::string& stabilizationMethod() const {
    return m_stabilization_method;
  }
  real_t stabilizationParameter() const { return m_stabilization_parameter; }

  /** @brief Momentum face penalty: "cartesian" or "normal". */
  const std::string& penaltyForm() const { return m_penalty_form; }

  /** @brief Whether the face penalties use the cross (energy-conjugate)
   *  variable jump instead of each equation's own variable. */
  bool crossPenalization() const { return m_cross_penalization; }

  /** @brief Vorticity reconstruction driving NL-4's rotational term:
   *  "elementwise" or "weak_curl_upwind". */
  const std::string& vorticityReconstruction() const {
    return m_vorticity_reconstruction;
  }

  /** @brief Strength (gamma) of "weak_curl_upwind"'s upwind correction;
   *  ignored for "elementwise". */
  real_t vorticityUpwindStrength() const { return m_vorticity_upwind_strength; }

  /** @brief Integrator backend policy: "simplexify_only" or
   *  "qfree_simplexify". */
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
    // Appended only for weak_curl_upwind at a non-default strength, so a
    // gamma sweep gets distinguishable output paths instead of colliding.
    const std::string gm = (m_vorticity_reconstruction == "weak_curl_upwind" &&
                            m_vorticity_upwind_strength != 1.0)
                               ? "_g" + f(m_vorticity_upwind_strength)
                               : "";
    const std::string zm = (m_vorticity_reconstruction == "elementwise" ? "elz"
                            : m_vorticity_reconstruction == "weak_curl_upwind"
                                ? "wcu"
                                : m_vorticity_reconstruction) +
                           gm;
    // penalty_form now affects both equation sets (see
    // assembleLinearWaveOperator); cross_penalization applies to
    // nonlinear_swe only, so its token stays gated.
    const std::string pf = (m_penalty_form == "normal") ? "_pen_norm" : "";
    const std::string cf =
        (m_cross_penalization && m_equation_set == "nonlinear_swe") ? "_cross"
                                                                    : "";

    // g/h/f/u/v match this repo's Earth-scale benchmark convention (see
    // swe_parameters_steady.json / swe_parameters_jet.json) in nearly every
    // run; only show a token when a run actually deviates from it, so a
    // routine discretization/mesh sweep doesn't carry 5 unchanging tokens
    // in every output name.
    constexpr real_t kDefaultGravity = swe_constants::earth_g;
    constexpr real_t kDefaultDepth = 10000.0;
    constexpr real_t kDefaultCoriolis = 2.0 * swe_constants::earth_omega;
    constexpr real_t kDefaultVelocity = 0.0;

    std::vector<std::string> tokens;
    if (m_gravity != kDefaultGravity) {
      tokens.push_back("g" + f(m_gravity));
    }
    if (m_depth_const != kDefaultDepth) {
      tokens.push_back("h" + f(m_depth_const));
    }
    if (m_coriolis != kDefaultCoriolis) {
      tokens.push_back("f" + f(m_coriolis));
    }
    if (m_velocity_x != kDefaultVelocity) {
      tokens.push_back("u" + f(m_velocity_x));
    }
    if (m_velocity_y != kDefaultVelocity) {
      tokens.push_back("v" + f(m_velocity_y));
    }
    tokens.push_back("stab_" + sm + "_" + f(m_stabilization_parameter));
    tokens.push_back("zeta_" + zm);

    std::string result;
    for (const auto& token : tokens) {
      if (!result.empty()) {
        result += "_";
      }
      result += token;
    }
    return result + pf + cf;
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
      new_t_final = m_Lx / std::sqrt(m_gravity * m_depth_const);
    } else if (m_benchmark == "linear_inertia_gravity_wave") {
      new_t_final = 2.0 * kPi / poincareFrequency();
    }
    if (new_t_final != current_t_final) {
      pcout << "[benchmark:" << m_benchmark << "] T_final: " << current_t_final
            << " -> " << new_t_final << "\n";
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

  /** @brief Domain length in x. */
  real_t domainLx() const { return m_Lx; }

  /** @brief Domain length in y. */
  real_t domainLy() const { return m_Ly; }

  /** @brief Domain area Lx*Ly. */
  real_t domainArea() const { return m_Lx * m_Ly; }

  /** @brief Poincare (inertia-gravity) frequency for wavenumber k=2*pi/Lx.
   *  omega_P = sqrt(g*h0*k^2 + f^2). Equals k*c when f=0. */
  real_t poincareFrequency() const {
    const real_t ck = (2.0 * kPi / m_Lx) * waveSpeed();
    return std::sqrt(ck * ck + m_coriolis * m_coriolis);
  }

  /** @brief Poincare-wave depth amplitude amp*h0*k/omega_P, k=2*pi/Lx. */
  real_t poincareDepthAmplitude() const {
    return m_wave_amplitude * m_depth_const * (2.0 * kPi / m_Lx) /
           poincareFrequency();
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
    // Normalized coordinates in [0,1]^2; all IC formulas use these so that
    // dimensional (Lx,Ly != 1) and non-dimensional (Lx=Ly=1) are identical.
    const real_t xn = pt[0] / m_Lx;
    const real_t yn = pt[1] / m_Ly;
    if (m_ic_depth == "constant") {
      return m_depth_const;
    } else if (m_ic_depth == "cosine_pulse") {
      return m_depth_const + shiftedCosinePulse(xn, yn);
    } else if (m_ic_depth == "plane_wave") {
      // Total depth: h0 + amp*(sin(2pi*xn) + sin(2pi*yn)).
      // Must satisfy amp < h0/2 so h stays positive (checked in constructor
      // for nonlinear_swe).
      return m_depth_const + m_wave_amplitude * (std::sin(2.0 * kPi * xn) +
                                                 std::sin(2.0 * kPi * yn));
    } else if (m_ic_depth == "poincare_wave") {
      // h'(x,y,0) = amp * (h0*k/omega_P)*(cos(k*xn*Lx) + cos(k*yn*Ly))
      // with k=2*pi/Lx; k*xn*Lx = 2*pi*xn.
      const real_t h_amp = poincareDepthAmplitude();
      return m_depth_const +
             h_amp * (std::cos(2.0 * kPi * xn) + std::cos(2.0 * kPi * yn));
    } else if (m_ic_depth == "linear_geostrophic_balance") {
      // Stream function psi=(Lx/(2*pi))*cos(2*pi*xn)*cos(2*pi*yn):
      // h' = -(f/(g*kx))*cos(2*pi*xn)*cos(2*pi*yn), kx=2*pi/Lx.
      return m_depth_const - (m_coriolis * m_Lx / (m_gravity * 2.0 * kPi)) *
                                 std::cos(2.0 * kPi * xn) *
                                 std::cos(2.0 * kPi * yn);
    } else if (m_ic_depth == "zonal_geostrophic_balance") {
      // u = jet_u0*sin(2*pi*yn), v=0. dh/dy = -(f/g)*u =
      // -(f/g)*jet_u0*sin(2*pi*yn). Integrating: h = h0 +
      // (f*jet_u0*Ly)/(g*2*pi)*cos(2*pi*yn).
      return m_depth_const +
             (m_coriolis * m_jet_u0 * m_Ly / (m_gravity * 2.0 * kPi)) *
                 std::cos(2.0 * kPi * yn);
    } else if (m_ic_depth == "balanced_jet") {
      // Geostrophic balance d_y h = -(f/g)*u_jet; integrate 0->y by quadrature.
      return balancedJetDepthAtY(yn);
    } else if (m_ic_depth == "stationary_vortex") {
      return stationaryVortexDepthAtPoint(pt);
    } else if (m_ic_depth == "unstable_jet") {
      // Balanced jet depth + two Gaussian bumps to trigger barotropic
      // instability. Follows Peixoto & Schreiber (2019) eq.(44):
      //   eta_p = jet_pert_amp * [exp(-k*d1) + exp(-k*d2)]
      // with periodic distance d_i in normalized coords, p1=(0.85,0.75),
      // p2=(0.15,0.25), k=1000. Set jet_pert_amp=0.01*h0.
      constexpr real_t k = 1000.0;
      auto pdist2 = [](real_t a, real_t ac) {
        real_t d = std::abs(a - ac);
        return std::min(d, 1.0 - d);
      };
      const real_t dx1 = pdist2(xn, 0.85), dy1 = pdist2(yn, 0.75);
      const real_t dx2 = pdist2(xn, 0.15), dy2 = pdist2(yn, 0.25);
      const real_t d1 = dx1 * dx1 + dy1 * dy1;
      const real_t d2 = dx2 * dx2 + dy2 * dy2;
      return balancedJetDepthAtY(yn) +
             m_jet_pert_amp * (std::exp(-k * d1) + std::exp(-k * d2));
    }
    std::cerr << "[error] Unknown ic_depth: " << m_ic_depth << std::endl;
    return 0.0;
  }

  /** @brief Velocity field at one point.  **/
  Eigen::Vector<real_t, dim> velocityAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    // Normalized coordinates; all IC formulas use xn,yn so dimensional and
    // non-dimensional cases share the same expressions.
    const real_t xn = pt[0] / m_Lx;
    const real_t yn = pt[1] / m_Ly;
    Eigen::Vector<real_t, dim> vel;
    if (m_ic_vel == "constant") {
      vel << m_velocity_x, m_velocity_y;
    } else if (m_ic_vel == "zero") {
      vel << 0.0, 0.0;
    } else if (m_ic_vel == "non_div_rot_stream") {
      // psi(xn,yn) = (1/pi)*sin^2(pi*xn)*sin^2(pi*yn)
      // u = d(psi)/dy_phys = (1/Ly)*d(psi)/dyn
      // v = -d(psi)/dx_phys = -(1/Lx)*d(psi)/dxn
      // Exactly divergence-free on any rectangular domain.
      const real_t sx = std::sin(kPi * xn);
      const real_t sy = std::sin(kPi * yn);
      vel << (sx * sx) * std::sin(2.0 * kPi * yn) / m_Ly,
          -std::sin(2.0 * kPi * xn) * (sy * sy) / m_Lx;
    } else if (m_ic_vel == "poincare_wave") {
      const real_t omega_p = poincareFrequency();
      const real_t f_ov_w = m_coriolis / omega_p;
      vel << m_wave_amplitude *
                 (std::cos(2.0 * kPi * xn) - f_ov_w * std::sin(2.0 * kPi * yn)),
          m_wave_amplitude *
              (f_ov_w * std::sin(2.0 * kPi * xn) + std::cos(2.0 * kPi * yn));
    } else if (m_ic_vel == "linear_geostrophic_balance") {
      // u = -cos(2*pi*xn)*sin(2*pi*yn)
      // v =  sin(2*pi*xn)*cos(2*pi*yn)
      // Consistent with h' = -(f*Lx/(g*2*pi))*cos(2*pi*xn)*cos(2*pi*yn)
      // via geostrophic balance on square domains (Lx=Ly).
      vel << -std::cos(2.0 * kPi * xn) * std::sin(2.0 * kPi * yn),
          std::sin(2.0 * kPi * xn) * std::cos(2.0 * kPi * yn);
    } else if (m_ic_vel == "zonal_geostrophic_balance") {
      vel << m_jet_u0 * std::sin(2.0 * kPi * yn), 0.0;
    } else if (m_ic_vel == "balanced_jet") {
      const real_t sy = std::sin(2.0 * kPi * yn);
      vel << m_jet_u0 * std::pow(sy, 81), 0.0;
    } else if (m_ic_vel == "stationary_vortex") {
      vel = stationaryVortexVelocityAtPoint(pt);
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
    // Dispatch on benchmark name. The linear-benchmark exact solutions below
    // are also used as a small-amplitude reference when equation_set is
    // nonlinear_swe (see ShallowWaterPhysics constructor for the log note).
    if (m_benchmark == "linear_plane_wave") {
      // Geostrophic-adjustment solution of each sinusoid (f-plane, f may be
      // nonzero): k = 2*pi/Lx, c^2 = g*h0, omega^2 = c^2*k^2 + f^2 (=
      // poincareFrequency()^2). Reduces to the pure f=0 gravity wave (sum of
      // two standing waves) when f=0. Galilean shift via xn, yn as elsewhere.
      const real_t k = 2.0 * kPi / m_Lx;
      const real_t omega = poincareFrequency();
      const real_t omega2 = omega * omega;
      const real_t c2 = m_gravity * m_depth_const;
      const real_t xn =
          wrapPeriodic((pt[0] - m_velocity_x * final_time) / m_Lx);
      const real_t yn =
          wrapPeriodic((pt[1] - m_velocity_y * final_time) / m_Ly);
      const real_t phi_x = 2.0 * kPi * xn;
      const real_t phi_y = 2.0 * kPi * yn;
      const real_t cos_wt = std::cos(omega * final_time);
      const real_t sin_wt = std::sin(omega * final_time);
      const real_t f2 = m_coriolis * m_coriolis;
      const real_t h_ratio = f2 / omega2 + (c2 * k * k / omega2) * cos_wt;
      const real_t gk_ov_w = m_gravity * k / omega;
      const real_t fgk_ov_w2 = m_coriolis * m_gravity * k / omega2;
      ExprFun::OutputType state;
      state[0] = m_depth_const + m_wave_amplitude * h_ratio *
                                     (std::sin(phi_x) + std::sin(phi_y));
      state[1] =
          -m_wave_amplitude * gk_ov_w * std::cos(phi_x) * sin_wt -
          m_wave_amplitude * fgk_ov_w2 * std::cos(phi_y) * (1.0 - cos_wt);
      state[2] =
          -m_wave_amplitude * gk_ov_w * std::cos(phi_y) * sin_wt +
          m_wave_amplitude * fgk_ov_w2 * std::cos(phi_x) * (1.0 - cos_wt);
      return state;
    }

    if (m_benchmark == "linear_inertia_gravity_wave") {
      // k = 2*pi/Lx (dimensional wavenumber). Galilean shift normalised.
      // phi_x = 2*pi*xn - omega_P*t  (k * x_dim = 2*pi*xn).
      const real_t omega_p = poincareFrequency();
      const real_t f_ov_w = m_coriolis / omega_p;
      const real_t h_amp = poincareDepthAmplitude();
      const real_t xn =
          wrapPeriodic((pt[0] - m_velocity_x * final_time) / m_Lx);
      const real_t yn =
          wrapPeriodic((pt[1] - m_velocity_y * final_time) / m_Ly);
      const real_t phi_x = 2.0 * kPi * xn - omega_p * final_time;
      const real_t phi_y = 2.0 * kPi * yn - omega_p * final_time;
      ExprFun::OutputType state;
      state[0] = m_depth_const + h_amp * (std::cos(phi_x) + std::cos(phi_y));
      state[1] =
          m_wave_amplitude * (std::cos(phi_x) - f_ov_w * std::sin(phi_y));
      state[2] =
          m_wave_amplitude * (f_ov_w * std::sin(phi_x) + std::cos(phi_y));
      return state;
    }

    if (m_benchmark == "linear_geostrophic_balance") {
      // Galilean-shifted back to dimensional coords for
      // initialConditionAtPoint.
      const real_t xs =
          wrapPeriodic((pt[0] - m_velocity_x * final_time) / m_Lx) * m_Lx;
      const real_t ys =
          wrapPeriodic((pt[1] - m_velocity_y * final_time) / m_Ly) * m_Ly;
      return initialConditionAtPoint({xs, ys});
    }

    if (m_benchmark == "zonal_geostrophic_balance") {
      return initialConditionAtPoint(pt);
    }

    if (m_benchmark == "linear_adv_h_const_non_div") {
      const real_t xs =
          wrapPeriodic((pt[0] - m_velocity_x * final_time) / m_Lx) * m_Lx;
      const real_t ys =
          wrapPeriodic((pt[1] - m_velocity_y * final_time) / m_Ly) * m_Ly;
      return initialConditionAtPoint({xs, ys});
    }

    if (m_benchmark == "balanced_jet") {
      // Geostrophic balance => exact steady state; exact = IC for all t.
      return initialConditionAtPoint(pt);
    }

    if (m_benchmark == "stationary_vortex") {
      // Gradient-wind balance => exact steady state; exact = IC for all t.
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

  // Periodic distance from normalized coord xn to center (both in [0,1]).
  static real_t wrappedDistance(real_t xn, real_t center) {
    return wrapPeriodic(xn - center + 0.5);
  }

  // xn, yn are normalized coordinates in [0,1]; pulse_center_x/y are fractions.
  real_t shiftedCosinePulse(real_t xn, real_t yn) const {
    const real_t x_shifted = wrappedDistance(xn, m_pulse_center_x);
    const real_t y_shifted = wrappedDistance(yn, m_pulse_center_y);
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
  // integration of dh/dy_phys = -(f/g)*u_jet. Profile indexed by normalized
  // y in [0,1]; physical step = Ly/n, so increment includes Ly factor.
  // Returns a vector of size n+1; index i maps to yn = i/n.
  static std::vector<real_t> buildBalancedJetProfile(
      real_t jet_u0,
      real_t f,
      real_t g,
      real_t h0,
      real_t Ly,
      std::size_t n = 1000) {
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
          profile[i - 1] - (f / g) * 0.5 * (u_jet(y0) + u_jet(y1)) * dy * Ly;
    }
    return profile;
  }

  // Linearly interpolate h_bal from the precomputed profile at normalized yn in
  // [0,1].
  real_t balancedJetDepthAtY(real_t yn) const {
    const std::size_t n = m_jet_h_profile.size() - 1;
    const real_t t = yn * static_cast<real_t>(n);
    const auto i = static_cast<std::size_t>(t);
    if (i >= n) {
      return m_jet_h_profile[n];
    }
    const real_t frac = t - static_cast<real_t>(i);
    return m_jet_h_profile[i] * (1.0 - frac) + m_jet_h_profile[i + 1] * frac;
  }

  // Vortex core radius in physical units: R = vortex_radius_fraction*Lx.
  real_t vortexRadius() const { return m_vortex_radius_fraction * m_Lx; }

  // Azimuthal speed u_theta(r) = U*(r/R)*exp((1-(r/R)^2)/2), r in physical
  // units. Max U at r=R, Gaussian decay away from the core.
  real_t vortexAzimuthalSpeed(real_t r) const {
    const real_t R = vortexRadius();
    if (R <= 0.0) {
      return 0.0;
    }
    const real_t rr = r / R;
    return m_vortex_u0 * rr * std::exp((1.0 - rr * rr) / 2.0);
  }

  // Depth D and support radius r0 of the cos_bump vortex.
  struct CosBumpVortex {
    real_t depth = 0.0;
    real_t radius = 0.0;
  };

  // eta'(r)/r of the unit-depth cos^(2n) bump at x = k*r, k = pi/(2*r0).
  static real_t cosBumpSlopeOverRadius(real_t x, real_t k, std::size_t n) {
    const real_t sinc = x > 0.0 ? std::sin(x) / x : 1.0;
    const auto two_n = static_cast<real_t>(2 * n);
    return two_n * k * k * std::pow(std::cos(x), two_n - 1.0) * sinc;
  }

  // D and r0 such that u_theta peaks at U at R. With w = U/R and
  // x = pi*R/(2*r0), u_theta'(R) = 0 reads
  // (2n-1)*x*tan(x) - x*cot(x) + 1 = (2w+f)/(w+f), increasing in x, and
  // u_theta(R) = U then gives D.
  static CosBumpVortex makeCosBumpVortex(const Config& cfg) {
    if (cfg.vortex_profile != "cos_bump") {
      return {};
    }
    const std::size_t n = cfg.vortex_bump_power;
    const real_t f = cfg.coriolis_parameter;
    const real_t R = cfg.vortex_radius_fraction * cfg.Lx;
    const real_t w = cfg.vortex_u0 / R;
    if (n == 0 || f < 0.0 || !(R > 0.0) || !(w > 0.0)) {
      throw std::invalid_argument(
          "vortex_profile cos_bump needs vortex_bump_power >= 1, "
          "coriolis_parameter >= 0, vortex_radius_fraction > 0 and "
          "vortex_u0 > 0.");
    }
    const real_t q = (2.0 * w + f) / (w + f);
    const auto m = static_cast<real_t>(2 * n - 1);
    real_t lo = 0.0;
    real_t hi = 0.5 * kPi;
    for (real_t x = 0.5 * (lo + hi); lo < x && x < hi; x = 0.5 * (lo + hi)) {
      if (m * x * std::tan(x) - x / std::tan(x) + 1.0 < q) {
        lo = x;
      } else {
        hi = x;
      }
    }
    const real_t x = 0.5 * (lo + hi);
    const real_t k = x / R;
    CosBumpVortex bump;
    bump.radius = 0.5 * kPi / k;
    bump.depth = w * (w + f) / (cfg.gravity * cosBumpSlopeOverRadius(x, k, n));
    if (bump.radius >= 0.5 * std::min(cfg.Lx, cfg.Ly)) {
      throw std::invalid_argument(
          "vortex_profile cos_bump: support radius r0=" +
          std::to_string(bump.radius) +
          " must be below min(Lx,Ly)/2 for a periodic state; reduce "
          "vortex_radius_fraction.");
    }
    return bump;
  }

  // cos_bump depth deviation eta = -D*cos^(2n)(pi*r/(2*r0)), zero for r >= r0.
  real_t cosBumpDepthDeviation(real_t r) const {
    if (r >= m_vortex_bump.radius) {
      return 0.0;
    }
    const real_t c = std::cos(0.5 * kPi * r / m_vortex_bump.radius);
    return -m_vortex_bump.depth *
           std::pow(c, static_cast<real_t>(2 * m_vortex_bump_power));
  }

  // cos_bump u_theta/r, root of (u_theta/r)^2 + f*u_theta/r = g*eta'/r,
  // rationalized so it does not cancel where eta' -> 0.
  real_t cosBumpAngularVelocity(real_t r) const {
    if (r >= m_vortex_bump.radius) {
      return 0.0;
    }
    const real_t k = 0.5 * kPi / m_vortex_bump.radius;
    const real_t ga = m_gravity * m_vortex_bump.depth *
                      cosBumpSlopeOverRadius(k * r, k, m_vortex_bump_power);
    return 2.0 * ga /
           (m_coriolis + std::sqrt(m_coriolis * m_coriolis + 4.0 * ga));
  }

  // Gradient-wind balance depth: g*dh/dr = f*u_theta + u_theta^2/r,
  // integrated from r=infinity (h=h0) inward in closed form.
  real_t stationaryVortexDepthAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    const real_t R = vortexRadius();
    if (R <= 0.0) {
      return m_depth_const;
    }
    const real_t dx = pt[0] - 0.5 * m_Lx;
    const real_t dy = pt[1] - 0.5 * m_Ly;
    if (m_vortex_profile == "cos_bump") {
      return m_depth_const +
             cosBumpDepthDeviation(std::sqrt(dx * dx + dy * dy));
    }
    const real_t rr2 = (dx * dx + dy * dy) / (R * R);
    const real_t euler_e = std::exp(1.0);
    return m_depth_const -
           (m_coriolis * m_vortex_u0 * R / m_gravity) *
               std::exp((1.0 - rr2) / 2.0) -
           (m_vortex_u0 * m_vortex_u0 * euler_e / (2.0 * m_gravity)) *
               std::exp(-rr2);
  }

  // Cartesian velocity of the cyclonic vortex: u=-u_theta*(y-yc)/r,
  // v=u_theta*(x-xc)/r; zero at r=0.
  Eigen::Vector<real_t, dim> stationaryVortexVelocityAtPoint(
      const Eigen::Vector<real_t, dim>& pt) const {
    const real_t dx = pt[0] - 0.5 * m_Lx;
    const real_t dy = pt[1] - 0.5 * m_Ly;
    const real_t r = std::sqrt(dx * dx + dy * dy);
    Eigen::Vector<real_t, dim> vel;
    if (m_vortex_profile == "cos_bump") {
      const real_t omega = cosBumpAngularVelocity(r);
      vel << -omega * dy, omega * dx;
      return vel;
    }
    if (r < 1e-14) {
      vel << 0.0, 0.0;
      return vel;
    }
    const real_t u_theta = vortexAzimuthalSpeed(r);
    vel << -u_theta * dy / r, u_theta * dx / r;
    return vel;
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
  real_t m_vortex_u0;
  real_t m_vortex_radius_fraction;
  std::string m_vortex_profile;
  std::size_t m_vortex_bump_power;
  std::size_t m_pulse_power;
  real_t m_pulse_center_x;
  real_t m_pulse_center_y;
  std::string m_benchmark;
  real_t m_wave_amplitude;
  std::string m_stabilization_method;
  real_t m_stabilization_parameter;
  std::string m_penalty_form;
  bool m_cross_penalization;
  std::string m_vorticity_reconstruction;
  real_t m_vorticity_upwind_strength;
  std::string m_integration_type;
  real_t m_Lx;
  real_t m_Ly;
  // Precomputed 1D profile of h_bal(y) for the balanced_jet IC.
  // Stored before m_u_init so it is ready when makeInitialCondition() runs.
  std::vector<real_t> m_jet_h_profile;
  CosBumpVortex m_vortex_bump;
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
    std::size_t component,
    std::size_t fe_order) {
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
  return vulpes::fe::FeExpressionFunctionWrapper<dim>(
      wrapper, swe_constants::referenceFunctionOrder(fe_order));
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
  const std::size_t n_cells =
      static_cast<std::size_t>(mesh.nLocEntity(MeshT::self_dim));

  const auto pc_type = utilities::massMatrixPC<MeshT>();

  // Declare projected before the inner scope so it can be returned
  // without NRVO being required; all temporaries (v_scalar, rhs_fields,
  // rhs_blocked, solver) are destroyed inside the scope before the return.
  vulpes::la::Vector projected(dof_handler, NFields);
  {
    using FeSpaceType = std::remove_cvref_t<decltype(context.fe_space)>;
    fe::TestFunction<FeSpaceType> v_scalar(context.fe_space);

    std::vector<vulpes::la::Vector> rhs_fields;
    rhs_fields.reserve(NFields);
    for (std::size_t f = 0; f < NFields; ++f) {
      const auto expr = makeComponentExpression(
          physics, time, initial, f, context.fe_space.order());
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
    vulpes::la::LinearSolver solver(
        vulpes::la::LinearSolver::PrecondOnly, pc_type);
    solver.setOperators(dg_assembly.massMatrix());
    solver.solve(rhs_blocked, projected);
  }
  return projected;
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_PHYSICS_HPP_
