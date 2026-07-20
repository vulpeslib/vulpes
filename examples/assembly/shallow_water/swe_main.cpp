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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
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
#include <stdexcept>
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

// ============================================================================
// Configuration Structures
// ============================================================================

// Optional DG values populated while parsing JSON.
struct DGConfig {
  std::optional<std::size_t> pol_order;
  std::optional<std::string> mesh_kind;
  std::optional<std::string> mesh_path;
  std::optional<index_t> n_lvls;
  std::optional<bool> do_convergence;
  std::optional<std::string> output_path;
};

// Fully validated DG values used by the solver.
struct ResolvedDGConfig {
  std::size_t pol_order;
  std::string mesh_kind;
  std::string mesh_path;
  std::size_t mesh_index;
  index_t n_lvls;
  bool do_convergence;
  std::string output_path;
};

// Optional time integration values populated while parsing JSON.
struct TimeConfig {
  std::optional<real_t> final_time;
  std::optional<real_t> CFL;
  std::optional<std::size_t> num_snapshots;
};

// Fully validated time integration values used by the solver.
struct ResolvedTimeConfig {
  real_t final_time;
  real_t CFL;
  std::size_t num_snapshots;
};

template <typename T>
const T& requireConfigValue(
    const std::optional<T>& value, const std::string& name) {
  if (!value) {
    throw std::runtime_error("Missing parameter: " + name);
  }
  return *value;
}

const json& requireConfigSection(
    const json& settings, const std::string& name) {
  if (!settings.contains(name)) {
    throw std::runtime_error("Missing configuration section: " + name);
  }
  const auto& section = settings.at(name);
  if (!section.is_object()) {
    throw std::runtime_error(
        "Invalid configuration section: " + name + " (expected an object)");
  }
  return section;
}

template <typename T>
void readOptionalConfigValue(
    const json& section,
    const std::string& key,
    const std::string& qualified_name,
    std::optional<T>& value) {
  if (!section.contains(key)) {
    return;
  }
  try {
    value = section.at(key).get<T>();
  } catch (const json::exception& error) {
    throw std::runtime_error(
        "Invalid parameter " + qualified_name + ": " + error.what());
  }
}

ResolvedDGConfig resolveConfig(const DGConfig& cfg) {
  return ResolvedDGConfig{
      .pol_order =
          requireConfigValue(cfg.pol_order, "Space-time discretization.order"),
      .mesh_kind =
          requireConfigValue(cfg.mesh_kind, "Mesh information.mesh_kind"),
      .mesh_path =
          requireConfigValue(cfg.mesh_path, "Mesh information.mesh_path"),
      .mesh_index = 0,
      .n_lvls =
          requireConfigValue(cfg.n_lvls, "Mesh information.convergence_levels"),
      .do_convergence = requireConfigValue(
          cfg.do_convergence, "Mesh information.do_convergence"),
      .output_path =
          requireConfigValue(cfg.output_path, "Mesh information.output_path"),
  };
}

ResolvedTimeConfig resolveConfig(const TimeConfig& cfg) {
  return ResolvedTimeConfig{
      .final_time = requireConfigValue(
          cfg.final_time, "Space-time discretization.T_final"),
      .CFL = requireConfigValue(cfg.CFL, "Space-time discretization.CFL"),
      .num_snapshots = requireConfigValue(
          cfg.num_snapshots, "Space-time discretization.num_snapshots"),
  };
}

// ============================================================================
// Main solver
// ============================================================================

template <typename Mesh = geometry::Mesh2D<double, index_t>>
auto solve(
    const Mesh& mesh,
    const ShallowWaterPhysics& physics,
    const ResolvedDGConfig& dg_config,
    const ResolvedTimeConfig& time_config,
    const json& settings) {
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
  const auto timestep_info = utilities::calculateTimestepByCFL(
      time_config.CFL, h_min, vel_magnitude, time_config.final_time,
      dg_config.pol_order);
  const real_t dg_cfl_factor = static_cast<real_t>(2 * dg_config.pol_order + 1);
  const real_t final_cfl_used =
      (vel_magnitude > 1e-14)
          ? timestep_info.dt * vel_magnitude * dg_cfl_factor / h_min
          : timestep_info.dt * dg_cfl_factor / h_min;

  pcout << "\n=== Time Integration ===" << std::endl;
  pcout << "Mesh diameter (max): " << h_max << std::endl;
  pcout << "Mesh diameter (min): " << h_min << std::endl;
  pcout << "Requested CFL: " << time_config.CFL
        << ", Final CFL used: " << final_cfl_used << std::endl;
  pcout << "Time step: " << timestep_info.dt
        << ", Final time: " << time_config.final_time << std::endl;
  pcout << "Number of steps: " << timestep_info.n_steps << std::endl;

  // RHS callable: wraps the DG spatial operator L(u) = evalRHS(u, t).
  // For the current linear SWE this is (A_wave + A_adv + C) * u.
  // Replace or extend this lambda for nonlinear residuals in future steps.
  auto rhs_func = [&](const la::Vector& u, real_t t, la::Vector& rhs) {
    dg_assembly.evalRHS(u, t, rhs);
  };

  // TODO: use Vulpes time integrator interface instead of custom RK4 class
  RK4Integrator rk4_integrator(
      0.0,                     // initial time
      time_config.final_time,  // final time
      timestep_info.dt,        // step size
      u_current,               // initial condition
      M,                       // mass matrix
      rhs_func);               // M dU/dt = f(U, t)

  real_t final_time_reached = 0.0;

  const std::size_t n_steps = static_cast<std::size_t>(timestep_info.n_steps);
  const auto snapshot_schedule =
      utilities::adjustSnapshotSchedule(time_config.num_snapshots, n_steps);
  utilities::SnapshotCollector snapshot_collector(
      snapshot_schedule, 0.0, u_current);

  std::vector<typename shallow_water_example::DGAssembly<Mesh>::Diagnostic>
      diag_series;

  auto print_snapshot_header = [&]() {
    static const char* field_names[] = {"h", "u", "v"};

    pcout << "\n=== Snapshot Diagnostics ===" << std::endl;
    pcout << std::setw(8) << "Snap" << std::setw(12) << "Time";
    for (std::size_t f = 0; f < NFields; ++f) {
      const std::string& name = field_names[f];
      pcout << std::setw(15) << ("L2[" + name + "]") << std::setw(15)
            << ("Mass[" + name + "]");
    }
    pcout << std::setw(15) << "KE" << std::setw(15) << "PE" << std::setw(15)
          << "TotalE" << std::setw(15) << "Enstrophy" << std::setw(18)
          << "PotEnstrophy" << std::endl;
  };

  auto print_snapshot_line = [&](std::size_t snap_id, real_t t,
                                 const la::Vector& u_snap) {
    const auto diag = dg_assembly.computeDiagnostics(u_snap, t, nullptr);
    diag_series.push_back(diag);
    pcout << std::setw(8) << snap_id << std::scientific << std::setprecision(3)
          << std::setw(12) << diag.time;
    for (std::size_t f = 0; f < NFields; ++f) {
      pcout << std::setw(15) << diag.l2_norm_by_field[f] << std::setw(15)
            << diag.mass_by_field[f];
    }
    pcout << std::setw(15) << diag.kinetic_energy << std::setw(15)
          << diag.potential_energy << std::setw(15) << diag.total_energy
          << std::setw(15) << diag.enstrophy << std::setw(18)
          << diag.potential_enstrophy << std::endl;
  };

  print_snapshot_header();
  print_snapshot_line(0, 0.0, u_current);

  std::size_t step_count = 0;

  // Time stepping
  while (rk4_integrator.getTime() < time_config.final_time) {
    u_current.copy(rk4_integrator.getSolution());
    rk4_integrator.step();
    ++step_count;

    const auto n_before = snapshot_collector.getSnapshots().size();
    snapshot_collector.captureIfDue(
        step_count, rk4_integrator.getTime(), rk4_integrator.getSolution());
    const auto& snapshots_now = snapshot_collector.getSnapshots();
    if (snapshots_now.size() > n_before) {
      const auto& [t_snap, u_snap] = snapshots_now.back();
      print_snapshot_line(snapshots_now.size() - 1, t_snap, u_snap);
    }
  }
  const auto n_before_final = snapshot_collector.getSnapshots().size();
  snapshot_collector.ensureFinal(
      rk4_integrator.getTime(), rk4_integrator.getSolution());
  const auto& snapshots_final = snapshot_collector.getSnapshots();
  if (snapshots_final.size() > n_before_final) {
    const auto& [t_snap, u_snap] = snapshots_final.back();
    print_snapshot_line(snapshots_final.size() - 1, t_snap, u_snap);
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

  static const char* kFieldNames[] = {"h", "u", "v"};
  // pcout << "L2 RMS Error (matrix-based, global): " << errors.errL2 <<
  // std::endl;
  pcout << "L2 RMS Error (integration-based, global): " << errors.errL2_integral
        << std::endl;
  for (std::size_t f = 0; f < NFields; ++f) {
    pcout << "L2 RMS Error [" << kFieldNames[f]
          << "]: " << errors.errL2_by_field[f] << std::endl;
  }

  const auto& snapshots = snapshot_collector.getSnapshots();

  // Project the exact solution at the actual final time reached.
  // For benchmarks with an analytical solution this gives the correct
  // reference; for cases without one, exactStateAtPoint returns zero.
  const la::Vector u_exact_final = utilities::projectStateFromPhysics(
      dg_assembly, physics, final_time_reached, false);

  // Export snapshots and mesh using utility functions.
  const std::string mesh_label = utilities::buildOutputMeshLabel(
      mesh, dg_config.mesh_kind, dg_config.mesh_index, dg_config.mesh_path);
  std::string experiment_name =
      "swe_" + physics.equationSet() + "_" + physics.initialConditionString() +
      "_" + physics.parametersString() + "_dg_p" +
      std::to_string(dg_config.pol_order) + "_" + mesh_label + "_dt" +
      utilities::formatRealForPath(timestep_info.dt, 6) + "_tf" +
      utilities::formatRealForPath(time_config.final_time, 3);

  // Export settings and diagnostics CSV. Values are scalar quantities that are
  // globally correct on every rank, but only the root rank may write the shared
  // output paths - otherwise all N ranks open and write the same file
  // concurrently (interleaved/truncated content + create_directories race).
  if (mpi::root()) {
    utilities::saveParameters(settings, experiment_name, dg_config.output_path);
    utilities::saveDiagnosticsCsv(
        diag_series, experiment_name, dg_config.output_path);
  }

  // Snapshot/diagnostics export uses MeshExporterSubmesh, which resolves
  // periodicity per-cell via Cell2D and is safe for parallel + periodic
  // meshes (see test_pvtu_periodic_output.cpp); run it on every rank.
  pcout << "Exporting " << snapshots.size() << " snapshots to "
        << dg_config.output_path << "/" << experiment_name << "/ ..."
        << std::endl;
  utilities::exportSnapshots(
      snapshots, mesh, dg_assembly, u_current, u_exact_final,
      dg_config.mesh_kind, dg_config.mesh_index, dg_config.pol_order,
      experiment_name, "solution", dg_config.output_path);
  utilities::exportDiagnostics(
      snapshots, mesh, dg_assembly, dg_config.mesh_kind, dg_config.mesh_index,
      dg_config.pol_order, experiment_name, "diagnostics",
      dg_config.output_path);

  // exportMesh() uses the full/shared-vertex MeshExporter, which has no
  // periodic-aware geometry resolution for ParallelMesh (mesh_exporter.hpp's
  // MeshExporter constructor asserts on a periodic ParallelMesh). Keep it
  // serial-only for now.
  if constexpr (!Mesh::parallel()) {
    utilities::exportMesh(
        mesh, dg_config.mesh_kind, dg_config.mesh_index, experiment_name,
        dg_config.output_path);
  }

  // Return error metrics along with mesh diameter
  return std::make_tuple(errors, h_max);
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

  const json settings = utilities::parseCmdOptions(argc, argv);

  DGConfig dg_input;
  TimeConfig time_input;
  ShallowWaterPhysics::Config physics_input;
  std::optional<std::string> domain_Lx_input;
  std::optional<std::string> domain_Ly_input;

  const auto& mesh_settings =
      requireConfigSection(settings, "Mesh information");
  const auto& spacetime_settings =
      requireConfigSection(settings, "Space-time discretization");
  const auto& problem_settings =
      requireConfigSection(settings, "Problem parameters");

  readOptionalConfigValue(
      mesh_settings, "convergence_levels",
      "Mesh information.convergence_levels", dg_input.n_lvls);
  readOptionalConfigValue(
      mesh_settings, "do_convergence", "Mesh information.do_convergence",
      dg_input.do_convergence);
  readOptionalConfigValue(
      mesh_settings, "output_path", "Mesh information.output_path",
      dg_input.output_path);
  readOptionalConfigValue(
      spacetime_settings, "order", "Space-time discretization.order",
      dg_input.pol_order);
  readOptionalConfigValue(
      mesh_settings, "mesh_kind", "Mesh information.mesh_kind",
      dg_input.mesh_kind);
  readOptionalConfigValue(
      mesh_settings, "mesh_path", "Mesh information.mesh_path",
      dg_input.mesh_path);
  readOptionalConfigValue(
      mesh_settings, "domain_Lx", "Mesh information.domain_Lx",
      domain_Lx_input);
  readOptionalConfigValue(
      mesh_settings, "domain_Ly", "Mesh information.domain_Ly",
      domain_Ly_input);

  const auto parseDomain = [](const std::optional<std::string>& input,
                              const std::string& name) {
    const auto& expression = requireConfigValue(input, name);
    try {
      return utilities::parseDomainSizeExpr(expression);
    } catch (const std::exception& error) {
      throw std::runtime_error(
          "Invalid parameter " + name + ": " + error.what());
    }
  };
  const real_t domain_Lx =
      parseDomain(domain_Lx_input, "Mesh information.domain_Lx");
  const real_t domain_Ly =
      parseDomain(domain_Ly_input, "Mesh information.domain_Ly");
  // A requested size of zero preserves the existing nondimensional domain.
  physics_input.Lx = domain_Lx == 0.0 ? 1.0 : domain_Lx;
  physics_input.Ly = domain_Ly == 0.0 ? 1.0 : domain_Ly;

  readOptionalConfigValue(
      spacetime_settings, "T_final", "Space-time discretization.T_final",
      time_input.final_time);
  readOptionalConfigValue(
      spacetime_settings, "CFL", "Space-time discretization.CFL",
      time_input.CFL);
  readOptionalConfigValue(
      spacetime_settings, "num_snapshots",
      "Space-time discretization.num_snapshots", time_input.num_snapshots);

  readOptionalConfigValue(
      problem_settings, "initial_condition_depth",
      "Problem parameters.initial_condition_depth", physics_input.ic_depth);
  readOptionalConfigValue(
      problem_settings, "initial_condition_vel",
      "Problem parameters.initial_condition_vel", physics_input.ic_vel);
  readOptionalConfigValue(
      problem_settings, "equation_set", "Problem parameters.equation_set",
      physics_input.equation_set);
  readOptionalConfigValue(
      problem_settings, "benchmark", "Problem parameters.benchmark",
      physics_input.benchmark);
  readOptionalConfigValue(
      problem_settings, "velocity_x", "Problem parameters.velocity_x",
      physics_input.velocity_x);
  readOptionalConfigValue(
      problem_settings, "velocity_y", "Problem parameters.velocity_y",
      physics_input.velocity_y);
  try {
    physics_input.gravity =
        utilities::parseJsonScalar(problem_settings, "gravity");
    physics_input.coriolis_parameter =
        utilities::parseJsonScalar(problem_settings, "coriolis_parameter");
  } catch (const std::exception& error) {
    throw std::runtime_error(
        "Invalid scalar expression in Problem parameters: " +
        std::string(error.what()));
  }
  readOptionalConfigValue(
      problem_settings, "depth_const", "Problem parameters.depth_const",
      physics_input.depth_const);
  readOptionalConfigValue(
      problem_settings, "jet_u0", "Problem parameters.jet_u0",
      physics_input.jet_u0);
  readOptionalConfigValue(
      problem_settings, "jet_pert_amp", "Problem parameters.jet_pert_amp",
      physics_input.jet_pert_amp);
  readOptionalConfigValue(
      problem_settings, "pulse_power", "Problem parameters.pulse_power",
      physics_input.pulse_power);
  readOptionalConfigValue(
      problem_settings, "pulse_center_x", "Problem parameters.pulse_center_x",
      physics_input.pulse_center_x);
  readOptionalConfigValue(
      problem_settings, "pulse_center_y", "Problem parameters.pulse_center_y",
      physics_input.pulse_center_y);
  readOptionalConfigValue(
      problem_settings, "wave_amplitude", "Problem parameters.wave_amplitude",
      physics_input.wave_amplitude);
  readOptionalConfigValue(
      problem_settings, "stabilization_method",
      "Problem parameters.stabilization_method",
      physics_input.stabilization_method);
  readOptionalConfigValue(
      problem_settings, "stabilization_parameter",
      "Problem parameters.stabilization_parameter",
      physics_input.stabilization_parameter);
  readOptionalConfigValue(
      problem_settings, "integration_type",
      "Problem parameters.integration_type", physics_input.integration_type);

  // Benchmarks may supply initial-condition fields before they are validated.
  ShallowWaterPhysics::applyBenchmark(physics_input);

  auto dg_config = resolveConfig(dg_input);
  const auto physics_config = ShallowWaterPhysics::resolveConfig(physics_input);
  ShallowWaterPhysics physics(physics_config);

  // Derived benchmark final times are applied before T_final is required.
  time_input.final_time = physics.benchmarkFinalTime(time_input.final_time);
  const auto time_config = resolveConfig(time_input);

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
      solve<PMesh>(pmesh, physics, dg_config, time_config, settings);
      return 0;
    }

    // Convergence study across refinement levels 0..n_lvls.
    const std::size_t n_meshes = static_cast<std::size_t>(n_lvls) + 1;
    const std::vector<std::string> field_names = {"h", "u", "v"};
    std::vector<std::vector<double>> L2_by_field(
        NFields, std::vector<double>(n_meshes));
    std::vector<double> L2_global(n_meshes);
    std::vector<double> h_vec(n_meshes);
    pcout << "MPI mode (" << mpi::size() << " ranks), convergence over "
          << n_meshes << " levels, mesh_kind=" << dg_config.mesh_kind << "\n";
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
      const auto [errors, h] =
          solve<PMesh>(pmesh, physics, dg_config, time_config, settings);
      for (std::size_t f = 0; f < NFields; ++f) {
        L2_by_field[f][lvl] = errors.errL2_by_field[f];
      }
      L2_global[lvl] = errors.errL2_integral;
      h_vec[lvl] = h;
    }
    if (mpi::root()) {
      const std::string conv_name =
          "swe_" + physics.equationSet() + "_" +
          physics.initialConditionString() + "_" + physics.parametersString() +
          "_dg_p" + std::to_string(dg_config.pol_order) + "_" +
          dg_config.mesh_kind + "_tf" +
          utilities::formatRealForPath(time_config.final_time, 3);
      utilities::printConvergenceAnalysis(
          h_vec,
          utilities::makeFieldErrorSeries(L2_by_field, L2_global, field_names),
          dg_config.output_path, conv_name);
    }
    return 0;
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
  std::vector<std::vector<double>> L2_by_field(
      NFields, std::vector<double>(meshes.size()));
  std::vector<double> L2_global(meshes.size());
  std::vector<double> h_vec(meshes.size());

  if (meshes.size() > 1) {
    for (std::size_t i = 0; i < meshes.size(); i++) {
      pcout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
            << std::endl;
      dg_config.mesh_index = i;  // Update mesh index for output naming
      const auto [errors, h] =
          solve(meshes[i], physics, dg_config, time_config, settings);
      for (std::size_t f = 0; f < NFields; ++f) {
        L2_by_field[f][i] = errors.errL2_by_field[f];
      }
      L2_global[i] = errors.errL2_integral;
      h_vec[i] = h;
    }
    const std::string conv_name =
        "swe_" + physics.equationSet() + "_" +
        physics.initialConditionString() + "_" + physics.parametersString() +
        "_dg_p" + std::to_string(dg_config.pol_order) + "_" +
        dg_config.mesh_kind + "_tf" +
        utilities::formatRealForPath(time_config.final_time, 3);
    utilities::printConvergenceAnalysis(
        h_vec,
        utilities::makeFieldErrorSeries(L2_by_field, L2_global, field_names),
        dg_config.output_path, conv_name);
  } else {
    // Single-run mode: just solve and export results for the single mesh.
    dg_config.mesh_index = static_cast<std::size_t>(dg_config.n_lvls);
    solve(meshes[0], physics, dg_config, time_config, settings);
  }

  return 0;
}
