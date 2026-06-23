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
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/io.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;

// ============================================================================
// Configuration Structures
// ============================================================================

// DG discretization and run configuration
struct DGConfig {
  std::size_t pol_order = 3;
  std::string mesh_kind = "voronoi_periodic";
  std::size_t mesh_index = 0;
  index_t n_lvls = 6;
  bool do_convergence = true;
  std::string output_path = "output/swe";
};

// Time integration configuration
struct TimeConfig {
  real_t final_time = 2.0;
  real_t CFL = 0.3;
  std::size_t num_snapshots = 4;
};

// ============================================================================
// Mesh loading
// ============================================================================

auto getPeriodicMeshes2D(index_t n_lvls, const std::string& base_path = "") {
  const std::string path =
      base_path.empty() ? vulpes::getVulpesRoot() + "/test/data/" : base_path;
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (n_lvls > 8) {
    n_lvls = 8;  // Cap at available meshes
  }

  if (n_lvls > 0) {
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      meshes.push_back(geometry::mesh2d::read<double, index_t>(
          path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
          "_voronoi.vtu"));
    }
  } else {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        vulpes::getVulpesRoot() +
        "/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

auto getRectanglePeriodicMeshes2D(index_t n_lvls, bool tria_elements) {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;

  // Debug/default run: single lightweight 3x3 mesh.
  if (n_lvls <= 0) {
    meshes.push_back(geometry::mesh2d::rectangle_periodic<double, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {3, 3}, tria_elements));
    return meshes;
  }

  // Convergence-oriented structured sequence: n = 2^(2+i), i = 0..n_lvls.
  for (index_t i = 0; i <= n_lvls; ++i) {
    const index_t n = static_cast<index_t>(1) << (2 + i);
    meshes.push_back(geometry::mesh2d::rectangle_periodic<double, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria_elements));
  }

  return meshes;
}

// ============================================================================
// Main solver
// ============================================================================

auto solve(
    const geometry::Mesh2D<double, index_t>& mesh,
    const ShallowWaterPhysics& physics,
    const DGConfig& dg_config,
    const TimeConfig& time_config,
    const json& settings) {
  std::cout << "\n=== Shallow Water DG Solver ===" << std::endl;
  std::cout << "Benchmark: " << physics.benchmarkName() << std::endl;
  std::cout << "Initial condition: " << physics.initialConditionString()
            << std::endl;
  std::cout << "Equation set: " << physics.equationSet() << std::endl;
  std::cout << "SWE params: g=" << physics.gravity()
            << ", h0=" << physics.depthConst()
            << ", c_wave=" << physics.waveSpeed()
            << ", f_cor=" << physics.coriolisParameter() << std::endl;
  std::cout << "Background velocity: (" << physics.velocityX() << ", "
            << physics.velocityY() << ")" << std::endl;
  std::cout << "Polynomial order: " << dg_config.pol_order << std::endl;
  std::cout << "Mesh kind: " << dg_config.mesh_kind
            << ", index: " << dg_config.mesh_index << std::endl;
  std::cout << "T_final: " << time_config.final_time
            << ", CFL: " << time_config.CFL << std::endl;

  std::cout << "Number of fields (h,u,v): " << NFields << std::endl;

  // Max signal speed on a face is |u_0.n| + c, so the CFL bound uses the SUM
  // of the background advection speed and the gravity wave speed (not the max).
  const real_t vel_magnitude =
      physics.velocityMagnitude() + physics.waveSpeed();

  // config assembly
  shallow_water_example::DGAssembly dg_assembly(
      mesh, physics, dg_config.pol_order);

  auto& dof_handler = dg_assembly.getContext().dof_handler;

  std::cout << "Total scalar DOFs: " << dof_handler.ndofs() << std::endl;

  std::cout << "\nAssembling..." << std::endl;
  dg_assembly.assembleSystem();

  auto& M = dg_assembly.massMatrix();
  std::cout << "Assembly complete" << std::endl;

  // Initial state is obtained through shared DG projection logic.
  // FE expression for initial condition
  la::Vector u_current =
      utilities::projectStateFromPhysics(dg_assembly, physics, 0.0, true);

  // Compute mesh characteristic sizes and CFL-based time step.
  // For explicit DG advection on irregular meshes, stability is
  // controlled by the smallest cell scale, not the largest one.
  const real_t h_max =
      utilities::computeMeshDiameter(dg_assembly.getContext().cell_manager);
  const real_t h_min =
      utilities::computeMinMeshDiameter(dg_assembly.getContext().cell_manager);
  const auto timestep_info = utilities::calculateTimestepByCFL(
      time_config.CFL, h_min, vel_magnitude, time_config.final_time,
      dg_config.pol_order);
  const real_t dg_cfl_factor = static_cast<real_t>(2 * dg_config.pol_order + 1);
  const real_t final_cfl_used =
      (vel_magnitude > 1e-14)
          ? timestep_info.dt * vel_magnitude * dg_cfl_factor / h_min
          : timestep_info.dt * dg_cfl_factor / h_min;

  std::cout << "\n=== Time Integration ===" << std::endl;
  std::cout << "Mesh diameter (max): " << h_max << std::endl;
  std::cout << "Mesh diameter (min): " << h_min << std::endl;
  std::cout << "Requested CFL: " << time_config.CFL
            << ", Final CFL used: " << final_cfl_used << std::endl;
  std::cout << "Time step: " << timestep_info.dt
            << ", Final time: " << time_config.final_time << std::endl;
  std::cout << "Number of steps: " << timestep_info.n_steps << std::endl;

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

  std::vector<shallow_water_example::DGAssembly::Diagnostic> diag_series;

  auto print_snapshot_header = [&]() {
    static const char* field_names[] = {"h", "u", "v"};

    std::cout << "\n=== Snapshot Diagnostics ===" << std::endl;
    std::cout << std::setw(8) << "Snap" << std::setw(12) << "Time";
    for (std::size_t f = 0; f < NFields; ++f) {
      const std::string& name = field_names[f];
      std::cout << std::setw(15) << ("L2[" + name + "]") << std::setw(15)
                << ("Mass[" + name + "]");
    }
    std::cout << std::setw(15) << "KE" << std::setw(15) << "PE" << std::setw(15)
              << "TotalE" << std::setw(15) << "Enstrophy" << std::setw(18)
              << "PotEnstrophy" << std::endl;
  };

  auto print_snapshot_line = [&](std::size_t snap_id, real_t t,
                                 const la::Vector& u_snap) {
    const auto diag = dg_assembly.computeDiagnostics(u_snap, t, nullptr);
    diag_series.push_back(diag);
    std::cout << std::setw(8) << snap_id << std::scientific
              << std::setprecision(3) << std::setw(12) << diag.time;
    for (std::size_t f = 0; f < NFields; ++f) {
      std::cout << std::setw(15) << diag.l2_norm_by_field[f] << std::setw(15)
                << diag.mass_by_field[f];
    }
    std::cout << std::setw(15) << diag.kinetic_energy << std::setw(15)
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
    // u_current.print();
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

  const auto& snapshots = snapshot_collector.getSnapshots();

  std::cout << "Time integration complete (final time: " << final_time_reached
            << ")\n"
            << std::endl;

  // Project the exact solution at the actual final time reached.
  // For benchmarks with an analytical solution this gives the correct
  // reference; for cases without one, exactStateAtPoint returns zero.
  const la::Vector u_exact_final = utilities::projectStateFromPhysics(
      dg_assembly, physics, final_time_reached, false);

  // Export snapshots and mesh using utility functions.
  const std::string mesh_label = utilities::buildOutputMeshLabel(
      mesh, dg_config.mesh_kind, dg_config.mesh_index);
  const std::string experiment_name =
      "swe_" + physics.equationSet() + "_" + physics.initialConditionString() +
      "_" + physics.parametersString() + "_dg_p" +
      std::to_string(dg_config.pol_order) + "_" + mesh_label + "_dt" +
      utilities::formatRealForPath(timestep_info.dt, 6) + "_tf" +
      utilities::formatRealForPath(time_config.final_time, 3);

  std::cout << "Exporting " << snapshots.size() << " snapshots to "
            << dg_config.output_path << "/" << experiment_name << "/ ..."
            << std::endl;
  utilities::saveParameters(settings, experiment_name, dg_config.output_path);
  utilities::exportSnapshots(
      snapshots, mesh, dg_assembly, u_current, u_exact_final,
      dg_config.mesh_kind, dg_config.mesh_index, dg_config.pol_order,
      experiment_name, "solution", dg_config.output_path);
  utilities::exportDiagnostics(
      snapshots, mesh, dg_assembly, dg_config.mesh_kind, dg_config.mesh_index,
      dg_config.pol_order, experiment_name, "diagnostics",
      dg_config.output_path);
  utilities::saveDiagnosticsCsv(
      diag_series, experiment_name, dg_config.output_path);
  utilities::exportMesh(
      mesh, dg_config.mesh_kind, dg_config.mesh_index, experiment_name,
      dg_config.output_path);

  typename shallow_water_example::DGAssembly::ErrorMetrics errors{};

  errors = dg_assembly.computeErrors(
      u_current, [&physics, final_time_reached](
                     const Eigen::Vector<real_t, dim>& pt, std::size_t f) {
        return utilities::extractStateComponent(
            physics.exactStateAtPoint(pt, final_time_reached), f);
      });

  std::cout << "L2 Error (matrix-based): " << errors.errL2 << std::endl;
  std::cout << "L2 Error (integration-based): " << errors.errL2_integral
            << std::endl;

  // Return error metrics along with mesh diameter
  return std::make_tuple(errors, h_max);
}

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  voronoi_periodic  : Voronoi meshes from test/data/mesh/ "
               "(periodic)\n"
            << "  rectangle_periodic_quad : Structured periodic rectangle "
               "meshes (quads), 3x3 default or 16..256 levels\n"
            << "  rectangle_periodic_tri  : Structured periodic rectangle "
               "meshes (triangles), 3x3 default or 16..256 levels\n"
            << std::endl;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  // Try to parse JSON settings first
  json settings = utilities::parseCmdOptions(argc, argv);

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

  time_config.final_time =
      spacetime_settings.value("T_final", time_config.final_time);
  time_config.CFL = spacetime_settings.value("CFL", time_config.CFL);
  time_config.num_snapshots =
      spacetime_settings.value("num_snapshots", time_config.num_snapshots);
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
  physics_config.gravity =
      problem_settings.value("gravity", physics_config.gravity);
  physics_config.depth_const =
      problem_settings.value("depth_const", physics_config.depth_const);
  physics_config.coriolis_parameter = problem_settings.value(
      "coriolis_parameter", physics_config.coriolis_parameter);
  physics_config.jet_u0 =
      problem_settings.value("jet_u0", physics_config.jet_u0);
  physics_config.jet_pert_amp =
      problem_settings.value("jet_pert_amp", physics_config.jet_pert_amp);
  physics_config.pulse_power =
      problem_settings.value("pulse_power", physics_config.pulse_power);
  physics_config.pulse_center_x =
      problem_settings.value("pulse_center_x", physics_config.pulse_center_x);
  physics_config.pulse_center_y =
      problem_settings.value("pulse_center_y", physics_config.pulse_center_y);
  physics_config.wave_amplitude =
      problem_settings.value("wave_amplitude", physics_config.wave_amplitude);
  physics_config.stabilization_method = problem_settings.value(
      "stabilization_method", physics_config.stabilization_method);
  physics_config.stabilization_parameter = problem_settings.value(
      "stabilization_parameter", physics_config.stabilization_parameter);
  physics_config.integration_type = problem_settings.value(
      "integration_type", physics_config.integration_type);

  // Benchmark overrides some parameters
  ShallowWaterPhysics::applyBenchmark(physics_config);

  // Load meshes
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (dg_config.mesh_kind == "voronoi_periodic") {
    meshes = getPeriodicMeshes2D(dg_config.n_lvls);
  } else if (dg_config.mesh_kind == "rectangle_periodic_quad") {
    meshes = getRectanglePeriodicMeshes2D(dg_config.n_lvls, false);
  } else if (dg_config.mesh_kind == "rectangle_periodic_tri") {
    meshes = getRectanglePeriodicMeshes2D(dg_config.n_lvls, true);
  } else {
    std::cerr << "ERROR: unknown mesh kind '" << dg_config.mesh_kind << "'\n";
    std::cerr << "Supported periodic mesh kinds are listed below.\n";
    printMeshKindOptions();
    return -1;
  }

  if (!dg_config.do_convergence && meshes.size() > 1) {
    // Single-run mode: keep only the finest mesh (last one in refinement
    // sequence).
    meshes = {meshes.back()};
  }

  std::cout << "Loaded " << meshes.size() << " mesh(es)\n" << std::endl;

  // Construct physics from the resolved config.
  ShallowWaterPhysics physics(physics_config);

  // Apply benchmark T_final override (T_final formula lives in physics).
  time_config.final_time = physics.benchmarkFinalTime(time_config.final_time);

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_errors_integral(meshes.size());
  std::vector<double> h_vec(meshes.size());

  if (meshes.size() > 1) {
    for (std::size_t i = 0; i < meshes.size(); i++) {
      std::cout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
                << std::endl;
      dg_config.mesh_index = i;  // Update mesh index for output naming
      const auto [errors, h] =
          solve(meshes[i], physics, dg_config, time_config, settings);
      L2_errors[i] = errors.errL2;
      L2_errors_integral[i] = errors.errL2_integral;
      h_vec[i] = h;
    }
    const std::string conv_name =
        "swe_" + physics.equationSet() + "_" +
        physics.initialConditionString() + "_" + physics.parametersString() +
        "_dg_p" + std::to_string(dg_config.pol_order) + "_" +
        dg_config.mesh_kind + "_tf" +
        utilities::formatRealForPath(time_config.final_time, 3);
    utilities::printConvergenceAnalysis(
        h_vec, L2_errors, L2_errors_integral, dg_config.output_path, conv_name);
  } else {
    // Single-run mode: just solve and export results for the single mesh.
    dg_config.mesh_index = static_cast<std::size_t>(dg_config.n_lvls);
    solve(meshes[0], physics, dg_config, time_config, settings);
  }

  return 0;
}
