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

// Description: DG shallow water solver on periodic polytopic meshes
//              with periodic boundary conditions
//
//
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include <Eigen/Eigenvalues>

#include <vtkSMPTools.h>

#include "examples/assembly/shallow_water/rk4_integrator.hpp"
#include "examples/assembly/shallow_water/runtime_utilities.hpp"
#include "examples/assembly/shallow_water/swe_assembly.hpp"
#include "examples/assembly/shallow_water/swe_physics.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;

// Exit code when any solved mesh level diverged (non-finite solution, or
// energy/enstrophy blow-up); distinguishes that outcome from a crash/error.
constexpr int kExitDiverged = 3;

// ============================================================================
// Configuration Structures
// ============================================================================

// DG discretization and run configuration
struct DGConfig {
  std::size_t pol_order = 3;
  std::string mesh_kind = "voronoi_periodic";
  std::string mesh_path = "";  // only used when mesh_kind="custom"
  std::size_t mesh_index = 0;
  index_t n_lvls = 6;
  bool do_convergence = true;
  std::string output_path = "output/swe";
};

// Time integration configuration
struct TimeConfig {
  real_t final_time = 2.0;
  real_t CFL = 0.3;
  real_t diagnostics_interval = swe_constants::default_diagnostics_interval;
  real_t snapshot_interval = swe_constants::default_snapshot_interval;
};

// Enstrophy divergence-check floor: the enstrophy Z=int(zeta^2) of a velocity
// U=sqrt(2*E0/(h0*A)) spread over a domain of length sqrt(A) is 2*E0/(h0*A);
// halved here since this code's enstrophy diagnostic is 0.5*int(zeta^2).
// Keeps the check well-posed when the initial enstrophy is zero or roundoff.
real_t enstrophyFloor(real_t E0, real_t h0, real_t A) {
  return E0 / (h0 * A);
}

// ============================================================================
// Main solver
// ============================================================================

template <typename Mesh = geometry::Mesh2D<double, index_t>>
auto solve(
    const Mesh& mesh,
    const ShallowWaterPhysics& physics,
    const DGConfig& dg_config,
    const TimeConfig& time_config,
    const json& settings) {
  using Clock = std::chrono::steady_clock;
  const auto seconds_since = [](Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  const auto setup_start = Clock::now();

  pcout << "\n=== Shallow Water DG Solver ===" << std::endl;
  pcout << "Benchmark: " << physics.benchmarkName() << std::endl;
  pcout << "Initial condition: " << physics.initialConditionString()
        << std::endl;
  pcout << "Equation set: " << physics.equationSet() << std::endl;
  pcout << "SWE params: g=" << physics.gravity()
        << ", h0=" << physics.depthConst() << ", c_wave=" << physics.waveSpeed()
        << ", f_cor=" << physics.coriolisParameter() << std::endl;
  pcout << "Background velocity: (" << physics.velocityX() << ", "
        << physics.velocityY() << ")" << std::endl;
  pcout << "Polynomial order: " << dg_config.pol_order << std::endl;
  pcout << "Mesh kind: " << dg_config.mesh_kind
        << ", index: " << dg_config.mesh_index << std::endl;
  pcout << "T_final: " << time_config.final_time << ", CFL: " << time_config.CFL
        << std::endl;

  pcout << "Number of fields (h,u,v): " << NFields << std::endl;

  // Max signal speed on a face is |u_0.n| + c, so the CFL bound uses the SUM
  // of the background advection speed and the gravity wave speed (not the max).
  const real_t vel_magnitude =
      physics.velocityMagnitude() + physics.waveSpeed();

  // config assembly
  shallow_water_example::DGAssembly<Mesh> dg_assembly(
      mesh, physics, dg_config.pol_order);

  auto& dof_handler = dg_assembly.getContext().dof_handler;

  pcout << "Total scalar DOFs: " << dof_handler.ndofs() << std::endl;

  pcout << "\nAssembling..." << std::endl;
  dg_assembly.assembleSystem();

  auto& M = dg_assembly.massMatrix();
  pcout << "Assembly complete" << std::endl;

  // Initial state is obtained through shared DG projection logic.
  // FE expression for initial condition
  la::Vector u_current =
      utilities::projectStateFromPhysics(dg_assembly, physics, 0.0, true);

  // Compute mesh characteristic sizes and CFL-based time step.
  // For explicit DG advection on irregular meshes, stability is
  // controlled by the smallest cell scale, not the largest one.
  real_t h_max =
      utilities::computeMeshDiameter(dg_assembly.getContext().cell_manager);
  real_t h_min =
      utilities::computeMinMeshDiameter(dg_assembly.getContext().cell_manager);
  if constexpr (Mesh::parallel()) {
    MPI_Allreduce(MPI_IN_PLACE, &h_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &h_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  }
  const auto schedule = utilities::buildOutputSchedule(
      utilities::cflTimestep(
          time_config.CFL, h_min, vel_magnitude, dg_config.pol_order),
      time_config.final_time, time_config.diagnostics_interval,
      time_config.snapshot_interval);
  const real_t dg_cfl_factor = static_cast<real_t>(2 * dg_config.pol_order + 1);
  const real_t final_cfl_used =
      (vel_magnitude > 1e-14)
          ? schedule.dt * vel_magnitude * dg_cfl_factor / h_min
          : schedule.dt * dg_cfl_factor / h_min;

  pcout << "\n=== Time Integration ===" << std::endl;
  pcout << "Mesh diameter (max): " << h_max << std::endl;
  pcout << "Mesh diameter (min): " << h_min << std::endl;
  pcout << "Requested CFL: " << time_config.CFL
        << ", Final CFL used: " << final_cfl_used << std::endl;
  pcout << "Time step: " << schedule.dt
        << ", Final time: " << time_config.final_time << std::endl;
  pcout << "Number of steps: " << schedule.n_steps
        << ", last step: " << schedule.lastStepSize() << std::endl;
  pcout << "Diagnostics every " << schedule.diagnostics_interval << " ("
        << schedule.diagnostics_steps << " steps), snapshots every "
        << static_cast<real_t>(schedule.snapshot_steps) * schedule.dt << " ("
        << schedule.snapshot_steps << " steps)" << std::endl;

  // RHS callable: the DG spatial residual evalRHS(u, t) of the chosen
  // equation set (nonlinear RSWE or its linearization).
  auto rhs_func = [&](const la::Vector& u, real_t t, la::Vector& rhs) {
    dg_assembly.evalRHS(u, t, rhs);
  };

  // TODO: use Vulpes time integrator interface instead of custom RK4 class
  //
  // Preconditioner is passed in at construction (not set on the solver
  // afterward): RK4Integrator's constructor calls setOperators(), which
  // triggers PETSc's synchronous KSPSetUp() before control returns here, so
  // a post-construction override would arrive too late on a build where the
  // constructor's own default (LU) can't factorize the matrix as given.
  // massMatrixPC<Mesh>() picks MUMPS/BlockJacobi/LU the same way as the
  // other mass solves in this file.
  RK4Integrator rk4_integrator(
      0.0,                               // initial time
      time_config.final_time,            // final time
      schedule.dt,                       // step size
      u_current,                         // initial condition
      M,                                 // mass matrix
      rhs_func,                          // M dU/dt = f(U, t)
      nullptr,                           // L_exp (unused by the nonlinear path)
      nullptr,                           // L_imp (unused by the nonlinear path)
      RK4Integrator::ForceFunc{},        // no time-only forcing
      utilities::massMatrixPC<Mesh>());  // preconditioner

  real_t final_time_reached = 0.0;

  // Output names; files are written as the run goes.
  const std::string mesh_label = utilities::buildOutputMeshLabel(
      mesh, dg_config.mesh_kind, dg_config.mesh_index, dg_config.mesh_path);
  const std::string experiment_name = utilities::buildSweRunName(
      physics.equationSet(), physics.initialConditionString(),
      physics.parametersString(), dg_config.pol_order, mesh_label,
      time_config.final_time, settings, schedule.dt);
  // Written first so that a stopped run is still identifiable; only the root
  // rank writes the shared path.
  if (mpi::root()) {
    utilities::saveParameters(settings, experiment_name, dg_config.output_path);
  }
  utilities::DiagnosticsCsv diagnostics_csv(
      experiment_name, dg_config.output_path);
  // MeshExporterSubmesh resolves periodicity per-cell via Cell2D and is safe
  // for parallel + periodic meshes (see test_pvtu_periodic_output.cpp), so
  // snapshots are written on every rank.
  utilities::SnapshotWriter snapshot_writer(
      mesh, dg_assembly, experiment_name, dg_config.output_path,
      time_config.final_time);

  auto print_diagnostics_header = [&]() {
    static const char* field_names[] = {"h", "u", "v"};

    pcout << "\n=== Diagnostics ===" << std::endl;
    pcout << std::setw(8) << "Row" << std::setw(12) << "Time";
    for (std::size_t f = 0; f < NFields; ++f) {
      const std::string& name = field_names[f];
      pcout << std::setw(15) << ("L2[" + name + "]") << std::setw(15)
            << ("Mass[" + name + "]");
    }
    pcout << std::setw(15) << "KE" << std::setw(15) << "PE" << std::setw(15)
          << "TotalE" << std::setw(15) << "Enstrophy" << std::setw(18)
          << "PotEnstrophy" << std::setw(15) << "IntVort" << std::endl;
  };

  // Diagnostics row (CSV and log line) of the state u at time t.
  std::size_t n_rows = 0;
  auto record_diagnostics = [&](real_t t, const la::Vector& u) {
    const auto diag = dg_assembly.computeDiagnostics(u, t, nullptr);
    diagnostics_csv.append(diag);
    pcout << std::setw(8) << n_rows++ << std::scientific << std::setprecision(3)
          << std::setw(12) << diag.time;
    for (std::size_t f = 0; f < NFields; ++f) {
      pcout << std::setw(15) << diag.l2_norm_by_field[f] << std::setw(15)
            << diag.mass_by_field[f];
    }
    pcout << std::setw(15) << diag.kinetic_energy << std::setw(15)
          << diag.potential_energy << std::setw(15) << diag.total_energy
          << std::setw(15) << diag.enstrophy << std::setw(18)
          << diag.potential_enstrophy << std::setw(15)
          << diag.vorticity_integral << std::endl;
    return diag;
  };

  print_diagnostics_header();
  const auto initial_diag = record_diagnostics(0.0, u_current);
  snapshot_writer.write(0.0, u_current);

  // Divergence bail-out
  auto hasNonFinite = [&](const la::Vector& v) {
    const bool local_bad = !v.toLocalEigenMap().allFinite();
    if constexpr (Mesh::parallel()) {
      int local_flag = local_bad ? 1 : 0;
      int global_flag = 0;
      MPI_Allreduce(
          &local_flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      return global_flag != 0;
    }
    return local_bad;
  };

  constexpr real_t kDivergenceGrowthFactor = 1e5;
  const real_t initial_total_energy = std::abs(initial_diag.total_energy);
  const real_t initial_enstrophy = std::abs(initial_diag.enstrophy);
  const real_t enstrophy_reference = std::max(
      initial_enstrophy,
      enstrophyFloor(
          initial_total_energy, physics.depthConst(), physics.domainArea()));

  std::size_t step_count = 0;
  std::size_t last_row_step = 0;
  std::size_t last_snapshot_step = 0;
  bool diverged = false;

  // Wall times for scaling studies: set-up, then the time loop between
  // barriers with its output (diagnostics rows, snapshots) counted apart.
  if constexpr (Mesh::parallel()) {
    MPI_Barrier(MPI_COMM_WORLD);
  }
  const double setup_seconds = seconds_since(setup_start);
  const auto loop_start = Clock::now();
  double output_seconds = 0.0;
  // the first step also builds the residual's per-cell caches
  double first_step_seconds = 0.0;

  // Time stepping; diagnostics steps end exactly on their output time.
  while (step_count < schedule.n_steps) {
    ++step_count;
    const bool diagnostics_due = schedule.isDiagnosticsStep(step_count);
    if (diagnostics_due) {
      rk4_integrator.stepTo(schedule.outputTime(step_count));
    } else {
      rk4_integrator.step();
    }

    if (hasNonFinite(rk4_integrator.getSolution())) {
      pcout << "\nWARNING: non-finite solution detected at step " << step_count
            << " (t=" << rk4_integrator.getTime()
            << ") -- stopping time integration early." << std::endl;
      diverged = true;
      break;
    }
    if (step_count == 1) {
      first_step_seconds = seconds_since(loop_start);
    }
    if (!diagnostics_due) {
      continue;
    }

    const auto output_start = Clock::now();
    const real_t t = rk4_integrator.getTime();
    const auto diag = record_diagnostics(t, rk4_integrator.getSolution());
    last_row_step = step_count;
    if (schedule.isSnapshotStep(step_count)) {
      snapshot_writer.write(t, rk4_integrator.getSolution());
      last_snapshot_step = step_count;
    }
    output_seconds += seconds_since(output_start);

    const bool energy_diverged =
        initial_total_energy > 0.0 &&
        std::abs(diag.total_energy) >
            kDivergenceGrowthFactor * initial_total_energy;
    const bool enstrophy_diverged =
        enstrophy_reference > 0.0 &&
        std::abs(diag.enstrophy) >
            kDivergenceGrowthFactor * enstrophy_reference;
    if (energy_diverged || enstrophy_diverged) {
      pcout << "\nWARNING: " << (energy_diverged ? "total_energy" : "")
            << (energy_diverged && enstrophy_diverged ? " and " : "")
            << (enstrophy_diverged ? "enstrophy" : "") << " exceeded "
            << kDivergenceGrowthFactor << "x its initial value at t=" << t
            << " -- stopping time integration early." << std::endl;
      diverged = true;
      break;
    }
  }
  if constexpr (Mesh::parallel()) {
    MPI_Barrier(MPI_COMM_WORLD);
  }
  const double loop_seconds = seconds_since(loop_start);
  pcout << std::defaultfloat << std::setprecision(6) << "Wall time: set-up "
        << setup_seconds << " s, time loop " << loop_seconds << " s for "
        << step_count << " steps, output " << output_seconds << " s";
  if (step_count > 0) {
    pcout << ", " << (loop_seconds - output_seconds) / step_count
          << " s per step without output";
  }
  if (step_count > 1) {
    pcout << "; first step " << first_step_seconds << " s, later steps "
          << (loop_seconds - output_seconds - first_step_seconds) /
                 static_cast<double>(step_count - 1)
          << " s per step";
  }
  pcout << std::endl;
  if (diverged) {
    pcout << "Run diverged; outputs cover only the steps completed before "
             "the bail-out."
          << std::endl;
    // The stopping state gets a diagnostics row and a snapshot.
    if (last_row_step != step_count) {
      record_diagnostics(
          rk4_integrator.getTime(), rk4_integrator.getSolution());
    }
    if (last_snapshot_step != step_count) {
      snapshot_writer.write(
          rk4_integrator.getTime(), rk4_integrator.getSolution());
    }
  }

  u_current.copy(rk4_integrator.getSolution());
  final_time_reached = rk4_integrator.getTime();

  if (mpi::root()) {
    pcout << "Time integration complete (final time: " << final_time_reached
          << ")\n"
          << std::endl;
  }

  typename shallow_water_example::DGAssembly<Mesh>::ErrorMetrics errors{};

  errors = dg_assembly.computeErrors(
      u_current, [&physics, final_time_reached](
                     const Eigen::Vector<real_t, dim>& pt, std::size_t f) {
        return utilities::extractStateComponent(
            physics.exactStateAtPoint(pt, final_time_reached), f);
      });

  // Normalize by sqrt(Lx*Ly) so errors are RMS values (domain-size-independent
  // and comparable across dimensional and non-dimensional runs).
  const real_t domain_norm = std::sqrt(physics.domainLx() * physics.domainLy());
  errors.errL2 /= domain_norm;
  errors.errL2_integral /= domain_norm;
  for (auto& e : errors.errL2_by_field) {
    e /= domain_norm;
  }
  for (auto& e : errors.errL2_evolution_by_field) {
    e /= domain_norm;
  }

  static const char* kFieldNames[] = {"h", "u", "v"};
  pcout << "L2 RMS total error (global): " << errors.errL2_integral
        << std::endl;
  for (std::size_t f = 0; f < NFields; ++f) {
    pcout << "L2 RMS total error [" << kFieldNames[f]
          << "]: " << errors.errL2_by_field[f] << std::endl;
  }
  pcout << "L2 RMS evolution error (global): " << errors.errL2 << std::endl;
  for (std::size_t f = 0; f < NFields; ++f) {
    pcout << "L2 RMS evolution error [" << kFieldNames[f]
          << "]: " << errors.errL2_evolution_by_field[f] << std::endl;
  }

  // Project the exact solution at the actual final time reached.
  // For benchmarks with an analytical solution this gives the correct
  // reference; for cases without one, exactStateAtPoint returns zero.
  const la::Vector u_exact_final = utilities::projectStateFromPhysics(
      dg_assembly, physics, final_time_reached, false);

  snapshot_writer.writeFinalError(final_time_reached, u_current, u_exact_final);

  // exportMesh() uses the full/shared-vertex MeshExporter, which has no
  // periodic-aware geometry resolution for ParallelMesh (mesh_exporter.hpp's
  // MeshExporter constructor asserts on a periodic ParallelMesh). Keep it
  // serial-only for now.
  if constexpr (!Mesh::parallel()) {
    utilities::exportMesh(mesh, experiment_name, dg_config.output_path);
  }

  // Return error metrics, mesh diameter, and whether this level diverged.
  return std::make_tuple(errors, h_max, diverged);
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  // VTK's SMP backend on this build is TBB, whose global scheduler defaults
  // to std::thread::hardware_concurrency() threads regardless of any OpenMP
  // env var (there is no OpenMP parallelism in this codebase). Left uncapped,
  // every rank spins up ~one TBB worker per physical core on first VTK use
  // (mesh I/O, diagnostics export), so co-located ranks massively
  // oversubscribe the node. Force single-threaded VTK: MPI ranks are the
  // parallelism here, VTK is only touched for brief I/O phases, and any
  // per-rank core split would still oversubscribe when several mpirun jobs
  // share the node (as the benchmark sweeps do).
  vtkSMPTools::Initialize(1);
  // The library's section timers are never reported here.
  Profiler::setEnabled(false);

  // Try to parse JSON settings first
  const bool help = argc > 1 && (std::string(argv[1]) == "-h" ||
                                 std::string(argv[1]) == "--help");
  json settings = help ? json() : utilities::parseCmdOptions(argc, argv);
  if (settings.is_null()) {
    pcout << "Usage: " << argv[0] << " [parameters.json]" << std::endl;
    return help ? 0 : 1;
  }

  // Create configuration objects with defaults
  DGConfig dg_config;
  TimeConfig time_config;
  ShallowWaterPhysics::Config physics_config;

  const auto mesh_settings = settings.value("Mesh information", json::object());
  const auto spacetime_settings =
      settings.value("Space-time discretization", json::object());
  const auto problem_settings =
      settings.value("Problem parameters", json::object());

  // Read from JSON, falling back to config defaults when fields are
  // omitted.
  dg_config.n_lvls =
      mesh_settings.value("convergence_levels", dg_config.n_lvls);
  dg_config.do_convergence =
      mesh_settings.value("do_convergence", dg_config.do_convergence);
  dg_config.output_path =
      mesh_settings.value("output_path", dg_config.output_path);
  dg_config.pol_order = spacetime_settings.value("order", dg_config.pol_order);
  dg_config.mesh_kind = mesh_settings.value("mesh_kind", dg_config.mesh_kind);
  dg_config.mesh_path = mesh_settings.value("mesh_path", dg_config.mesh_path);

  // Parse domain size expressions (e.g. "2*pi*6371000"); "0" = use mesh as-is.
  // When 0, rescaleMesh is a no-op and physics uses its default Lx=Ly=1 (non-
  // dimensional mode). Only override when the user requests a physical domain.
  const std::string Lx_str = mesh_settings.value("domain_Lx", std::string("0"));
  const std::string Ly_str = mesh_settings.value("domain_Ly", std::string("0"));
  const real_t domain_Lx = utilities::parseDomainSizeExpr(Lx_str);
  const real_t domain_Ly = utilities::parseDomainSizeExpr(Ly_str);

  if ((domain_Lx == 0.0) != (domain_Ly == 0.0)) {
    throw std::invalid_argument(
        "domain_Lx and domain_Ly must either both be '0' (non-dimensional "
        "mesh-as-is) or both be non-zero (dimensional domain). Got "
        "domain_Lx='" +
        Lx_str + "' -> " + std::to_string(domain_Lx) + ", domain_Ly='" +
        Ly_str + "' -> " + std::to_string(domain_Ly) + ".");
  }
  if (domain_Lx != 0.0) {
    physics_config.Lx = domain_Lx;
  }
  if (domain_Ly != 0.0) {
    physics_config.Ly = domain_Ly;
  }

  time_config.final_time =
      spacetime_settings.value("T_final", time_config.final_time);
  time_config.CFL = spacetime_settings.value("CFL", time_config.CFL);
  time_config.diagnostics_interval = spacetime_settings.value(
      "diagnostics_interval", time_config.diagnostics_interval);
  time_config.snapshot_interval = spacetime_settings.value(
      "snapshot_interval", time_config.snapshot_interval);
  physics_config.ic_depth = problem_settings.value(
      "initial_condition_depth", physics_config.ic_depth);
  physics_config.ic_vel =
      problem_settings.value("initial_condition_vel", physics_config.ic_vel);
  physics_config.equation_set =
      problem_settings.value("equation_set", physics_config.equation_set);
  physics_config.benchmark =
      problem_settings.value("benchmark", physics_config.benchmark);
  physics_config.velocity_x =
      problem_settings.value("velocity_x", physics_config.velocity_x);
  physics_config.velocity_y =
      problem_settings.value("velocity_y", physics_config.velocity_y);
  physics_config.gravity = utilities::parseJsonScalar(
      problem_settings, "gravity", physics_config.gravity);
  physics_config.depth_const =
      problem_settings.value("depth_const", physics_config.depth_const);
  physics_config.coriolis_parameter = utilities::parseJsonScalar(
      problem_settings, "coriolis_parameter",
      physics_config.coriolis_parameter);
  physics_config.jet_u0 =
      problem_settings.value("jet_u0", physics_config.jet_u0);
  physics_config.jet_pert_amp =
      problem_settings.value("jet_pert_amp", physics_config.jet_pert_amp);
  physics_config.vortex_u0 =
      problem_settings.value("vortex_u0", physics_config.vortex_u0);
  physics_config.vortex_radius_fraction = problem_settings.value(
      "vortex_radius_fraction", physics_config.vortex_radius_fraction);
  physics_config.vortex_profile =
      problem_settings.value("vortex_profile", physics_config.vortex_profile);
  physics_config.vortex_bump_power = problem_settings.value(
      "vortex_bump_power", physics_config.vortex_bump_power);
  physics_config.pulse_power =
      problem_settings.value("pulse_power", physics_config.pulse_power);
  physics_config.pulse_center_x =
      problem_settings.value("pulse_center_x", physics_config.pulse_center_x);
  physics_config.pulse_center_y =
      problem_settings.value("pulse_center_y", physics_config.pulse_center_y);
  physics_config.wave_amplitude =
      problem_settings.value("wave_amplitude", physics_config.wave_amplitude);
  physics_config.wave_mode =
      problem_settings.value("wave_mode", physics_config.wave_mode);
  physics_config.stabilization_method = problem_settings.value(
      "stabilization_method", physics_config.stabilization_method);
  physics_config.stabilization_parameter = problem_settings.value(
      "stabilization_parameter", physics_config.stabilization_parameter);
  physics_config.penalty_form =
      problem_settings.value("penalty_form", physics_config.penalty_form);
  physics_config.cross_penalization = problem_settings.value(
      "cross_penalization", physics_config.cross_penalization);
  physics_config.vorticity_reconstruction = problem_settings.value(
      "vorticity_reconstruction", physics_config.vorticity_reconstruction);
  physics_config.vorticity_upwind_strength = problem_settings.value(
      "vorticity_upwind_strength", physics_config.vorticity_upwind_strength);
  physics_config.integration_type = problem_settings.value(
      "integration_type", physics_config.integration_type);

  // Benchmark overrides some parameters
  ShallowWaterPhysics::applyBenchmark(physics_config);

  // Construct physics and apply benchmark T_final override before any dispatch.
  ShallowWaterPhysics physics(physics_config);
  time_config.final_time = physics.benchmarkFinalTime(time_config.final_time);

  // MPI parallel path: partition each mesh level across all ranks. Supports
  // convergence studies (loop over levels) like the serial path; per-level
  // diagnostics use MPI_Allreduce so errors are global. Each ParallelMesh is
  // built from a serial mesh loaded on rank 0 by the lambda.
  if (mpi::size() > 1) {
    using PMesh = shallow_water_example::ParallelMeshType;

    // For mesh_kind="custom", a .txt mesh_path is a coarse-to-fine mesh list
    // (like the built-in kinds), with convergence_levels capping how far into
    // the list to go; a .vtu mesh_path is always single-mesh.
    const bool custom_is_list = dg_config.mesh_kind == "custom" &&
                                utilities::isMeshList(dg_config.mesh_path);
    const index_t n_lvls =
        custom_is_list
            ? std::min(
                  dg_config.n_lvls,
                  static_cast<index_t>(
                      utilities::readMeshList(dg_config.mesh_path).size()) -
                      1)
            : dg_config.n_lvls;

    // Single-VTU custom meshes and the n_lvls<=0 debug case are single-mesh;
    // otherwise the refinement sequence spans levels 0..n_lvls (mirrors
    // getMeshes semantics).
    const bool single_mesh =
        (dg_config.mesh_kind == "custom" && !custom_is_list) || (n_lvls <= 0) ||
        !dg_config.do_convergence;

    if (single_mesh) {
      const auto lvl =
          ((dg_config.mesh_kind == "custom" && !custom_is_list) || n_lvls <= 0)
              ? index_t(0)
              : n_lvls;
      dg_config.mesh_index = static_cast<std::size_t>(lvl);
      pcout << "MPI mode (" << mpi::size()
            << " ranks), mesh_kind=" << dg_config.mesh_kind << ", level=" << lvl
            << "\n";
      PMesh pmesh([&]() {
        // n_lvls<=0 is the debug-mesh case: route through getMeshes so the
        // same mesh is chosen as the serial path (e.g. almost_squared / 3x3).
        auto mesh = (n_lvls <= 0)
                        ? utilities::getMeshes(
                              dg_config.mesh_kind, n_lvls, dg_config.mesh_path)
                              .back()
                        : utilities::loadSingleMesh(
                              dg_config.mesh_kind, lvl, dg_config.mesh_path);
        utilities::rescaleMesh(mesh, domain_Lx, domain_Ly);
        return mesh;
      });
      const auto [errors, h, diverged] =
          solve<PMesh>(pmesh, physics, dg_config, time_config, settings);
      if (mpi::root()) {
        // Single-level error table, same file and columns as a convergence
        // study.
        const std::vector<std::string> field_names = {"h", "u", "v"};
        const std::string conv_name = utilities::buildSweRunName(
            physics.equationSet(), physics.initialConditionString(),
            physics.parametersString(), dg_config.pol_order,
            dg_config.mesh_kind, time_config.final_time, settings);
        utilities::printConvergenceAnalysis(
            std::vector<double>{h},
            utilities::makeFieldErrorSeries(std::vector{errors}, field_names),
            dg_config.output_path, conv_name);
      }
      return diverged ? kExitDiverged : 0;
    }

    // Convergence study across refinement levels 0..n_lvls.
    const std::size_t n_meshes = static_cast<std::size_t>(n_lvls) + 1;
    const std::vector<std::string> field_names = {"h", "u", "v"};
    std::vector<typename shallow_water_example::DGAssembly<PMesh>::ErrorMetrics>
        level_errors(n_meshes);
    std::vector<double> h_vec(n_meshes);
    pcout << "MPI mode (" << mpi::size() << " ranks), convergence over "
          << n_meshes << " levels, mesh_kind=" << dg_config.mesh_kind << "\n";
    bool any_diverged = false;
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      pcout << "\n>>> Processing mesh level " << lvl << " / " << n_lvls
            << std::endl;
      dg_config.mesh_index = static_cast<std::size_t>(lvl);
      PMesh pmesh([&]() {
        auto mesh = utilities::loadSingleMesh(
            dg_config.mesh_kind, lvl, dg_config.mesh_path);
        utilities::rescaleMesh(mesh, domain_Lx, domain_Ly);
        return mesh;
      });
      const auto [errors, h, diverged] =
          solve<PMesh>(pmesh, physics, dg_config, time_config, settings);
      any_diverged |= diverged;
      level_errors[lvl] = errors;
      h_vec[lvl] = h;
    }
    if (mpi::root()) {
      const std::string conv_name = utilities::buildSweRunName(
          physics.equationSet(), physics.initialConditionString(),
          physics.parametersString(), dg_config.pol_order, dg_config.mesh_kind,
          time_config.final_time, settings);
      utilities::printConvergenceAnalysis(
          h_vec, utilities::makeFieldErrorSeries(level_errors, field_names),
          dg_config.output_path, conv_name);
    }
    return any_diverged ? kExitDiverged : 0;
  }

  // Load meshes
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  try {
    meshes = utilities::getMeshes(
        dg_config.mesh_kind, dg_config.n_lvls, dg_config.mesh_path);
  } catch (const utilities::UnknownMeshKindError&) {
    std::cerr << "ERROR: unknown mesh kind '" << dg_config.mesh_kind << "'\n";
    utilities::printMeshKindOptions();
    return -1;
  } catch (const std::runtime_error& e) {
    std::cerr << "ERROR: failed to load mesh '" << dg_config.mesh_kind
              << "': " << e.what() << "\n";
    return -1;
  }

  if (!dg_config.do_convergence && meshes.size() > 1) {
    // Single-run mode: keep only the finest mesh (last one in refinement
    // sequence).
    meshes = {meshes.back()};
  }

  for (auto& mesh : meshes) {
    utilities::rescaleMesh(mesh, domain_Lx, domain_Ly);
  }

  pcout << "Loaded " << meshes.size() << " mesh(es)\n" << std::endl;

  const std::vector<std::string> field_names = {"h", "u", "v"};
  std::vector<typename shallow_water_example::DGAssembly<
      geometry::Mesh2D<double, index_t>>::ErrorMetrics>
      level_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  bool any_diverged = false;
  if (meshes.size() > 1) {
    for (std::size_t i = 0; i < meshes.size(); i++) {
      pcout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
            << std::endl;
      dg_config.mesh_index = i;  // Update mesh index for output naming
      const auto [errors, h, diverged] =
          solve(meshes[i], physics, dg_config, time_config, settings);
      any_diverged |= diverged;
      level_errors[i] = errors;
      h_vec[i] = h;
    }
    const std::string conv_name = utilities::buildSweRunName(
        physics.equationSet(), physics.initialConditionString(),
        physics.parametersString(), dg_config.pol_order, dg_config.mesh_kind,
        time_config.final_time, settings);
    utilities::printConvergenceAnalysis(
        h_vec, utilities::makeFieldErrorSeries(level_errors, field_names),
        dg_config.output_path, conv_name);
  } else {
    // Single-run mode: just solve and export results for the single mesh.
    dg_config.mesh_index = static_cast<std::size_t>(dg_config.n_lvls);
    any_diverged = std::get<2>(
        solve(meshes[0], physics, dg_config, time_config, settings));
  }

  return any_diverged ? kExitDiverged : 0;
}
