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

// Description: DG advection solver on periodic polytopic meshes
//              Solves: u_t + c.grad(u) = 0 with periodic boundary conditions
//              Uses upwind flux, RK4 time integration
//
// ============================================================================
// DISCONTINUOUS GALERKIN FORMULATION FOR LINEAR ADVECTION (VECTORIAL CASE)
// ============================================================================
//
// +---------------------------------------------------------------------------+
// | STRONG FORM (PDE)
// +---------------------------------------------------------------------------+
//
// Find u(t,x): [0,T] x Omega -> R^d such that:
//
//   du1/dt + c. grad(u1) = 0   in Omega x (0,T]
//   du2/dt + c. grad(u2) = 0    in Omega x (0,T]
//   ...
//   dud/dt + c . grad(ud) = 0   in Omega x (0,T]

//   u(0,x) = u_0(x)             initial condition
//   u periodic                  on boundary of Omega (periodic BC)
//
// where:
//   - Omega in R^2 is the computational domain (unit square with periodic wrap)
//   - c = (c_x, c_y) in R^2 is a velocity field (fixed for all fields)
//   - T > 0 is the final time
//
// +---------------------------------------------------------------------------+
// | DISCRETE SPACES
// +---------------------------------------------------------------------------+
//
// Partition the domain: Omega = union_K K  where {K} is a
// triangulation/polytopic mesh
//
// For each field/component j=1..d, define a discontinuous finite element space:
// Finite element space: V_h = { v in L^2(Omega) : v|_K in P_p(K) for all K }
//
// where:
//   - P_p(K) is the space of polynomials of degree <= p on element K
//   - p in {0,1,2,...} is the polynomial order (discontinuous across elements)
//   - Basis: modal orthogonal Legendre polynomials on bounding boxes of
//   polygons
//     (For polytopic/polygonal elements, basis functions are defined on
//     axis-aligned
//      bounding boxes and restricted to the physical polygon via modal
//      representation)
//   - Dimension: dim(V_h) = (p+1)(p+2)/2 x num_cells (P_p in 2D)
//
// Discrete solution: u_h(t) = sum_i u_i(t) phi_i(x)  where phi_i are basis
//
//
// +---------------------------------------------------------------------------+
// | DG WEAK FORMULATION
// +---------------------------------------------------------------------------+
//
// Time-continuous: For each K and for all v_h in P_p(K):
//
//   int_K (du_h/dt) v_h dx + int_K (c . grad(u_h)) v_h dx = 0
//
// Apply integration by parts to advection term (div c = 0):
//   int_K (c.grad(u)) v dx = -int_K u (c.grad(v)) dx + int_dK (c.n) u v ds
//
// Substitute into PDE and rearrange:
//   int_K (du/dt) v dx - int_K u (c.grad(v)) dx + int_dK (c.n) u v ds = 0
//
// DG approach: Replace boundary term with upwind flux:
// c.grad(u).v = -u c.grad(v) +
//         (face) (0.5(vel.n + |vel.n|) u v - (face) (0.5(vel.n + |vel.n|)) u
//         neigh(v)
// Brezzi, Marini, Suli (2004) "Discontinuous Galerkin methods for first-order
// hyperbolic problems" Upwind flux: 0.5 * (|vel.n| + vel.n)

// +---------------------------------------------------------------------------+
// | SEMIDISCRETE SYSTEM
// +---------------------------------------------------------------------------+
//
// Standard form:
//   M du/dt = A*u + F(t)
// with F(t)=0 for pure advection.
//
// For u_t + c.grad(u) = 0, the discrete operator A is assembled from:
//   int(du/dt)v = int u(c.grad(v))dx
//   - int_(faces) (0.5(vel.n + |vel.n|)) u v
//   + int_ (faces) (0.5(vel.n + |vel.n|)) u neigh(v)
//
// Therefore A*u corresponds directly to:
//   +int u(c.grad(v))dx - int_faces(c.n)u_upwind.v ds
//
// +---------------------------------------------------------------------------+
// | TIME INTEGRATION
// +---------------------------------------------------------------------------+
//
// Classical RK4 of the library (TimeIntegratorDIRKIMEX with RK4IMEX), which
// solves M du/dt + L u = F(t); the example passes L = -A.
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

#include "examples/assembly/advection/common/runtime_utilities.hpp"
#include "examples/assembly/advection/vector/adv_vec_dg_assembly.hpp"
#include "examples/assembly/advection/vector/adv_vec_physics.hpp"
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
#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/io.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;

// ============================================================================
// Configuration Structures
// ============================================================================

// DG discretization configuration
struct DGConfig {
  std::size_t pol_order;
  std::string mesh_kind;
  std::size_t mesh_index;
};

// Time integration configuration
struct TimeConfig {
  real_t final_time;
  real_t CFL;
  std::size_t num_snapshots;
};

// Problem specification
struct ProblemConfig {
  real_t cx, cy;
  std::size_t pulse_power;
  bool variable_velocity;
  std::size_t num_fields;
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

template <std::size_t NFields>
auto solve(
    const geometry::Mesh2D<double, index_t>& mesh,
    const AdvectionPhysics<NFields>& physics,
    const DGConfig& dg_config,
    const TimeConfig& time_config) {
  std::cout << "\n=== Advection DG Solver ===" << std::endl;
  std::cout << "Polynomial order: " << dg_config.pol_order << std::endl;
  std::cout << "Mesh kind: " << dg_config.mesh_kind
            << ", index: " << dg_config.mesh_index << std::endl;
  std::cout << "T_final: " << time_config.final_time
            << ", CFL: " << time_config.CFL << std::endl;
  std::cout << "Velocity: (" << physics.velocityX() << ", "
            << physics.velocityY() << ")" << std::endl;
  std::cout << "Velocity mode: "
            << (physics.isVariableVelocity() ? "variable" : "constant")
            << std::endl;
  std::cout << "Number of fields: " << NFields << std::endl;

  const real_t vel_magnitude = physics.velocityMagnitude();

  // config assembly
  advection_vector_example::DGAssembly<NFields> dg_assembly(
      mesh, physics, dg_config.pol_order);

  auto& dof_handler = dg_assembly.getContext().dof_handler;

  std::cout << "Total scalar DOFs: " << dof_handler.ndofs() << std::endl;

  std::cout << "\nAssembling..." << std::endl;
  dg_assembly.assembleSystem();

  auto& M = dg_assembly.massMatrix();
  auto& A = dg_assembly.advectionMatrix();
  std::cout << "Assembly complete" << std::endl;

  // Initial state is obtained through shared DG projection logic.
  // FE expression for initial condition
  la::Vector u_current = utilities::projectStateFromPhysics<NFields>(
      dg_assembly, physics, 0.0, true);

  // Compute mesh characteristic sizes and CFL-based time step.
  // For explicit DG advection on irregular meshes, stability is controlled by
  // the smallest cell scale, not the largest one.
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

  // Force callback is delegated to the physics object.
  auto force_func = [&](real_t t, la::Vector& f) { physics.force(t, f); };

  // The library integrator solves M du/dt + L u = F(t), so L = -A. A is
  // negated in place: it is not used afterwards, and a copy of a block
  // matrix gets a slower PETSc product kernel
  la::SparseMatrix& L = A;
  L.scale(-1.0);
  timeintegration::TimeIntegratorDIRKIMEX<timeintegration::RK4IMEX>
      rk4_integrator(
          0.0,                     // initial time
          time_config.final_time,  // final time
          timestep_info.dt,        // step size
          u_current,               // initial condition
          M,                       // mass matrix
          L,                       // linear operator
          force_func);

  real_t final_time_reached = 0.0;

  const std::size_t n_steps = static_cast<std::size_t>(timestep_info.n_steps);
  const auto snapshot_schedule =
      utilities::adjustSnapshotSchedule(time_config.num_snapshots, n_steps);
  utilities::SnapshotCollector snapshot_collector(
      snapshot_schedule, 0.0, u_current);

  auto print_snapshot_header = [&]() {
    std::cout << "\n=== Snapshot Diagnostics ===" << std::endl;
    std::cout << std::setw(8) << "Snap" << std::setw(12) << "Time";
    for (std::size_t f = 0; f < NFields; ++f) {
      std::cout << std::setw(15) << ("L2[f" + std::to_string(f) + "]")
                << std::setw(15) << ("Mass[f" + std::to_string(f) + "]");
    }
    std::cout << std::endl;
  };

  auto print_snapshot_line = [&](std::size_t snap_id, real_t t,
                                 const la::Vector& u_snap) {
    const auto diag = dg_assembly.computeDiagnostics(u_snap, t, nullptr);
    std::cout << std::setw(8) << snap_id << std::scientific
              << std::setprecision(3) << std::setw(12) << diag.time;
    for (std::size_t f = 0; f < NFields; ++f) {
      std::cout << std::setw(15) << diag.l2_norm_by_field[f] << std::setw(15)
                << diag.mass_by_field[f];
    }
    std::cout << std::endl;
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

  // The exact solution is advected by the velocity field, so we need to
  // evaluate it at final_time_reached.
  const la::Vector u_exact_final = [&]() -> la::Vector {
    if (!physics.isVariableVelocity()) {
      return utilities::projectStateFromPhysics<NFields>(
          dg_assembly, physics, final_time_reached, false);
    }

    std::cout << "[warning] Error cannot be calculated in variable velocity. "
              << "Select constant velocity for error calculations."
              << std::endl;
    return la::Vector(u_current);
  }();

  // Export snapshots and mesh using utility functions.
  const std::string mesh_label = utilities::buildOutputMeshLabel(
      mesh, dg_config.mesh_kind, dg_config.mesh_index);
  const std::string experiment_name =
      "adv_vec_p" + std::to_string(dg_config.pol_order) + "_" + mesh_label +
      "_cx" + utilities::formatRealForPath(physics.velocityX(), 3) + "_cy" +
      utilities::formatRealForPath(physics.velocityY(), 3) +
      (physics.isVariableVelocity() ? "_c_var" : "") + "_dt" +
      utilities::formatRealForPath(timestep_info.dt, 6) + "_tf" +
      utilities::formatRealForPath(time_config.final_time, 3);

  std::cout << "Exporting " << snapshots.size()
            << " snapshots as individual VTU files in output/advection/"
            << experiment_name << "/ ..." << std::endl;
  utilities::exportSnapshots(
      snapshots, mesh, dg_assembly, u_current, u_exact_final,
      dg_config.mesh_kind, dg_config.mesh_index, dg_config.pol_order,
      experiment_name);
  utilities::exportMesh(
      mesh, dg_config.mesh_kind, dg_config.mesh_index, experiment_name);
  utilities::exportVelocityFieldWithProjection(
      mesh, dg_assembly, physics, dg_config.mesh_kind, dg_config.mesh_index,
      experiment_name);

  typename advection_vector_example::DGAssembly<NFields>::ErrorMetrics errors{};
  if (!physics.isVariableVelocity()) {
    errors = dg_assembly.computeErrors(
        u_current, u_exact_final,
        [&physics, final_time_reached](
            const Eigen::Vector<real_t, dim>& pt, std::size_t f) {
          return utilities::extractStateComponent<NFields>(
              physics.exactStateAtPoint(pt, final_time_reached), f);
        });

    std::cout << "L2 Error (matrix-based): " << errors.errL2 << std::endl;
    std::cout << "L2 Error (integration-based): " << errors.errL2_integral
              << std::endl;
  } else {
    const real_t nan = std::numeric_limits<real_t>::quiet_NaN();
    errors.errL2 = nan;
    errors.errL2_integral = nan;
  }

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

template <std::size_t NFields>
void runForFields(
    const std::vector<geometry::Mesh2D<double, index_t>>& meshes,
    DGConfig& dg_config,
    const TimeConfig& time_config,
    const ProblemConfig& problem_config,
    std::vector<double>& L2_errors,
    std::vector<double>& L2_errors_integral,
    std::vector<double>& h_vec) {
  AdvectionPhysics<NFields> physics(
      problem_config.cx, problem_config.cy, problem_config.pulse_power,
      problem_config.variable_velocity);

  for (std::size_t i = 0; i < meshes.size(); i++) {
    std::cout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
              << std::endl;
    dg_config.mesh_index = i;  // Update mesh index for output naming
    const auto [errors, h] =
        solve<NFields>(meshes[i], physics, dg_config, time_config);
    L2_errors[i] = errors.errL2;
    L2_errors_integral[i] = errors.errL2_integral;
    h_vec[i] = h;
  }
}

template <std::size_t... Is>
bool dispatchRunForFields(
    std::size_t num_fields,
    std::index_sequence<Is...>,
    const std::vector<geometry::Mesh2D<double, index_t>>& meshes,
    DGConfig& dg_config,
    const TimeConfig& time_config,
    const ProblemConfig& problem_config,
    std::vector<double>& L2_errors,
    std::vector<double>& L2_errors_integral,
    std::vector<double>& h_vec) {
  return (
      ... || (num_fields == (Is + 1)
                  ? (runForFields<Is + 1>(
                         meshes, dg_config, time_config, problem_config,
                         L2_errors, L2_errors_integral, h_vec),
                     true)
                  : false));
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);
  // The meshes and the DoF numbering are serial: on more than one rank the
  // results would be wrong
  if (mpi::size() > 1) {
    if (mpi::root()) {
      std::cout << "ERROR: this example is serial, run it on one MPI rank"
                << std::endl;
    }
    return -1;
  }

  // Try to parse JSON settings first
  json settings = utilities::parseCmdOptions(argc, argv);
  bool use_json = !settings.empty();

  // Number of mesh levels to be tested
  index_t n_lvls;
  bool do_convergence = true;

  // Create configuration objects with defaults
  DGConfig dg_config;
  TimeConfig time_config;
  ProblemConfig problem_config;

  if (use_json) {
    // Read from JSON
    n_lvls = settings["Mesh information"]["convergence_levels"];
    do_convergence = settings["Mesh information"].value("do_convergence", true);

    dg_config.pol_order = settings["Space-time discretization"]["order"];
    dg_config.mesh_kind = settings["Mesh information"]["mesh_kind"];

    time_config.final_time = settings["Space-time discretization"]["T_final"];
    time_config.CFL = settings["Space-time discretization"]["CFL"];
    time_config.num_snapshots =
        settings["Space-time discretization"].value("num_snapshots", 5);

    problem_config.cx = settings["Problem parameters"]["velocity_x"];
    problem_config.cy = settings["Problem parameters"]["velocity_y"];
    problem_config.pulse_power = settings["Problem parameters"]["pulse_power"];
    problem_config.variable_velocity =
        settings["Problem parameters"].value("variable_velocity", false);
    problem_config.num_fields =
        settings["Problem parameters"].value("num_fields", 1);

    std::cout << "\n========== Using JSON Configuration =========="
              << std::endl;
  } else {
    // Use command-line arguments
    if (argc < 3) {
      std::cout << "Usage: " << argv[0] << " <config.json>\n"
                << "   OR: " << argv[0]
                << " <order> <mesh_kind> [n_levels] [CFL]\n\n"
                << "Arguments (command-line mode):\n"
                << "  order:      polynomial order (e.g., 1, 2, 3)\n"
                << "  mesh_kind:  'voronoi_periodic' | "
                   "'rectangle_periodic_quad' | "
                   "'rectangle_periodic_tri'\n"
                << "  n_levels:   refinement levels (default: 0)\n"
                << "  CFL:        CFL number override (default: 0.05)\n\n"
                << "Arguments (JSON mode):\n"
                << "  config.json: path to JSON configuration file\n";
      printMeshKindOptions();
      return -1;
    }

    dg_config.pol_order = std::atoi(argv[1]);
    dg_config.mesh_kind = std::string(argv[2]);
    n_lvls = (argc > 3) ? std::atoi(argv[3]) : 0;
    do_convergence = true;

    // Use default values for parameters not in command line
    time_config.final_time = 1.0;
    time_config.CFL = (argc > 4) ? std::atof(argv[4]) : 0.05;
    time_config.num_snapshots = 5;
    problem_config.cx = 1.0;
    problem_config.cy = 0.0;
    problem_config.pulse_power = 4;
    problem_config.variable_velocity = false;
    problem_config.num_fields = 1;

    std::cout << "\n========== Using Command-Line Arguments =========="
              << std::endl;
  }

  std::cout << "\n========== Advection DG on Periodic Polytopic Meshes "
            << "===========" << std::endl;

  const bool forced_constant_velocity_for_convergence =
      do_convergence && problem_config.variable_velocity;
  if (do_convergence && problem_config.variable_velocity) {
    std::cout << "[warning] Convergence test requires constant velocity. "
              << "variable_velocity was set to false." << std::endl;
    problem_config.variable_velocity = false;
  }

  std::cout << "Order: " << dg_config.pol_order
            << ", Mesh: " << dg_config.mesh_kind << ", Levels: " << n_lvls
            << ", Fields: " << problem_config.num_fields
            << ", do_convergence: " << (do_convergence ? "true" : "false")
            << std::endl;

  // Load meshes
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (dg_config.mesh_kind == "voronoi_periodic") {
    meshes = getPeriodicMeshes2D(n_lvls);
  } else if (dg_config.mesh_kind == "rectangle_periodic_quad") {
    meshes = getRectanglePeriodicMeshes2D(n_lvls, false);
  } else if (dg_config.mesh_kind == "rectangle_periodic_tri") {
    meshes = getRectanglePeriodicMeshes2D(n_lvls, true);
  } else {
    std::cout << "ERROR: unknown mesh kind '" << dg_config.mesh_kind << "'\n";
    std::cout << "Supported periodic mesh kinds are listed below.\n";
    printMeshKindOptions();
    return -1;
  }

  if (!do_convergence && meshes.size() > 1) {
    // Single-run mode: keep only the finest mesh (last one in refinement
    // sequence).
    meshes = {meshes.back()};
  }

  std::cout << "Loaded " << meshes.size() << " mesh(es)\n" << std::endl;

  // Create physics objects
  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_errors_integral(meshes.size());
  std::vector<double> h_vec(meshes.size());

  constexpr std::size_t kMaxSupportedFields = 6;
  if (!dispatchRunForFields(
          problem_config.num_fields,
          std::make_index_sequence<kMaxSupportedFields>{}, meshes, dg_config,
          time_config, problem_config, L2_errors, L2_errors_integral, h_vec)) {
    std::cout << "ERROR: unsupported num_fields='" << problem_config.num_fields
              << "'. Supported values are 1..6." << std::endl;
    return -1;
  }

  if (meshes.size() > 1) {
    postprocessing::printConvergenceTable(
        h_vec, {{"L2_matrix", L2_errors}, {"L2_integral", L2_errors_integral}},
        "output/advection",
        "convergence_2d_p" + std::to_string(dg_config.pol_order) + "_" +
            dg_config.mesh_kind);

    if (forced_constant_velocity_for_convergence) {
      std::cout << "[warning] variable_velocity was requested, but the "
                << "results shown above use constant velocity to allow a "
                << "convergence analysis. To run variable velocity, select "
                << "false in do_convergence." << std::endl;
    }
  }

  return 0;
}
