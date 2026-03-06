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
//              Uses upwind flux (no penalty), RK4 time integration
//
// ============================================================================
// DISCONTINUOUS GALERKIN FORMULATION FOR LINEAR ADVECTION
// ============================================================================
//
// +---------------------------------------------------------------------------+
// | STRONG FORM (PDE)
// +---------------------------------------------------------------------------+
//
// Find u(t,x): [0,T] x Omega -> R such that:
//
//   du/dt + c . grad(u) = 0     in Omega x (0,T]
//   u(0,x) = u_0(x)             initial condition
//   u periodic                   on boundary of Omega (periodic BC)
//
// where:
//   - Omega in R^2 is the computational domain (unit square with periodic wrap)
//   - c = (c_x, c_y) in R^2 is a constant velocity field (TODO: make this a variable function)
//   - T > 0 is the final time
//
// +---------------------------------------------------------------------------+
// | DISCRETE SPACES
// +---------------------------------------------------------------------------+
//
// Partition the domain: Omega = union_K K  where {K} is a
// triangulation/polytopic mesh
//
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
//   - Dimension: dim(V_h) = N = sum_K (p+1) = (p+1) x num_cells
//
// Discrete solution: u_h(t) = sum_i u_i(t) phi_i(x)  where phi_i are basis
//
// +---------------------------------------------------------------------------+
// | DG WEAK FORMULATION
// +---------------------------------------------------------------------------+
//
// Time-continuous: For each K and for all v_h in P_p(K):
//
//   int_K (du_h/dt) v_h dx + int_K (c . grad(u_h)) v_h dx
//     - int_dK (c . n) u_h v_h ds = 0
//
// Apply integration by parts to advection term:
//   int_K (c·grad(u)) v dx = -int_K u (c·grad(v)) dx + int_dK (c·n) u v ds
//
// Substitute into PDE and rearrange:
//   int_K (du/dt) v dx - int_K u (c·grad(v)) dx + int_dK (c·n) u v ds = 0
//
// In DG, element boundaries are interior faces. Replace boundary integral with
// upwind flux and interior face jumps (for DG discontinuities):
//
//   int_K (du/dt) v dx = int_K u (c·grad(v)) dx - int_{interior faces} (c·n)
//   u_upwind [v] ds
//
// where the upwind flux u_upwind is chosen as:
//   u_upwind = u_h^+     if (c . n) >= 0  (outflow from K, take interior)
//   u_upwind = u_h^-     if (c . n) < 0   (inflow to K, take neighbor)
//
// +---------------------------------------------------------------------------+
// | SEMIDISCRETE SYSTEM
// +---------------------------------------------------------------------------+
//
// Standard form: Write weak form as   M du/dt + K u = 0
// where K is the spatial "stiffness" matrix from advection operator:
//
//   Rearrange to: M du/dt = -K u, where K encodes -c·grad(u) via negation of
//   weak form.
//
// FORMULATION (Corrected):
// Weak form of du/dt = -c·grad(u) via integration by parts:
//   int(du/dt)v = int u(c·grad(v))dx - int_faces(c·n)u_upwind·v ds
//
// Matrix form with M = L2 mass matrix and L = discrete advection operator:
//   M du/dt = 0 - L*u  (RK4IMEX convention: M du/dt = F - L*u)
//
// where L encodes c·grad(u) via NEGATION of the direct weak form:
//   L*u = -int u(c·grad(v))dx + int_faces(c·n)u_upwind·v ds
//
// Assembly of L:
//   - Cell integral: NEGATIVE -int u(c·grad(v))dx  (from -cells component)
//   - Face integrals: POSITIVE +int(c·n)u_upwind·v (from +faces component)
//
// +---------------------------------------------------------------------------+
// | TIME INTEGRATION
// +---------------------------------------------------------------------------+
//
// The RK4IMEX integrator solves: M du/dt = F - L*u (with F = 0 for pure
// advection). For du/dt = -c·grad(u), operator L must encode c·grad(u) via
// NEGATION of the direct weak form:
//   - Cell integrals: NEGATIVE -int u(c·grad(v))dx
//   - Face integrals: POSITIVE +int(c·n)u_upwind·v ds
// Then: du/dt = (0 - L*u) / M = -c·grad(u) / M (checkmark)
//
// ============================================================================

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <type_traits>

#include "examples/assembly/advection/advection_physics.hpp"
#include "examples/assembly/advection/rk4_integrator.hpp"
#include "examples/assembly/advection/dg_assembly.hpp"
#include "examples/assembly/advection/export_utils.hpp"
#include "examples/assembly/advection/integrator_comparison.hpp"

#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"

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
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"
#include "vulpes/utils/io.hpp"

using json = nlohmann::json;

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

// ============================================================================
// JSON Configuration Parser
// ============================================================================

json parseCmdOptions(int argc, char* argv[]) {
  std::string filename = "./parameters_advection.json";
  if (argc > 1 && std::string(argv[1]).find(".json") != std::string::npos) {
    filename = std::string(argv[1]);
  }

  std::cout << "Attempting to read settings from: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    std::cout << "WARNING: cannot open file " << filename << std::endl;
    std::cout << "Will use command-line arguments or defaults." << std::endl;
    return json();  // Return empty JSON
  }

  json settings = json::parse(f);
  std::cout << "Successfully loaded settings from " << filename << std::endl;
  return settings;
}

// ============================================================================
// Mesh loading
// ============================================================================

auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (n_lvls > 8) {
    n_lvls = 8;  // Cap at available meshes
  }

  if (n_lvls > 0) {
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      meshes.push_back(geometry::mesh2d::read<double, index_t>(
          base_path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
          "_voronoi.vtu"));
    }
  } else {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        "/workspaces/vulpes/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

// ============================================================================
// Utilities
// ============================================================================

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  voronoi_periodic  : Voronoi meshes from test/data/mesh/ "
               "(periodic)\n"
            << std::endl;
}

// ============================================================================
// Configuration Structures
// ============================================================================

// DG discretization configuration
struct DGConfig {
  std::size_t polynomial_order;
  std::string mesh_kind;
  std::size_t mesh_index;
};

// Time integration configuration
struct TimeIntegrationConfig {
  real_t final_time;
  real_t CFL;
  std::size_t num_snapshots;
};

// ============================================================================
// Main solver
// ============================================================================

using MeshType = decltype(std::declval<std::vector<geometry::Mesh2D<double, index_t>>>()[0]);

auto solveAdvection(
    const geometry::Mesh2D<double, index_t>& mesh,
    const advection_example::AdvectionPhysics& physics,
    const DGConfig& dg_config,
    const TimeIntegrationConfig& time_config) {
  std::cout << "\n=== Advection DG Solver ===" << std::endl;
  std::cout << "Polynomial order: " << dg_config.polynomial_order << std::endl;
  std::cout << "Mesh kind: " << dg_config.mesh_kind << ", index: " << dg_config.mesh_index
            << std::endl;
  std::cout << "T_final: " << time_config.final_time << ", CFL: " << time_config.CFL << std::endl;
  std::cout << "Velocity: (" << physics.velocityX() << ", " << physics.velocityY() << ")" << std::endl;

  const real_t vel_magnitude = physics.velocityMagnitude();
  const auto& u_init = physics.initialCondition();
  const auto& u_exact_expr = physics.exactSolution();

  advection_example::DGAssembly dg_assembly(
      mesh, physics, dg_config.polynomial_order);

  auto& dof_handler = dg_assembly.getContext().dof_handler;

  std::cout << "Total DOFs: " << dof_handler.ndofs() << std::endl;

  std::cout << "\nAssembling..." << std::endl;
  dg_assembly.assembleSystem();

  auto& M = dg_assembly.massMatrix();
  auto& A = dg_assembly.advectionMatrix();
  //M.print();
  //A.print();

  std::cout << "Assembly complete" << std::endl;

  // Initial and exact states are obtained through shared DG projection logic.
  la::Vector u_current = dg_assembly.projectExpression(u_init);
  la::Vector u_exact = dg_assembly.projectExpression(u_exact_expr);

  // Compute mesh characteristic size and time step for CFL-based integration
  const real_t h = dg_assembly.computeMeshDiameter();
  const auto timestep_info =
      advection_example::RK4Integrator::calculateTimestepByCFL(
          time_config.CFL, h, vel_magnitude, time_config.final_time);

  std::cout << "\n=== Time Integration ===" << std::endl;
  std::cout << "Mesh diameter: " << h << std::endl;
  std::cout << "Time step: " << timestep_info.dt
            << ", Final time: " << time_config.final_time << std::endl;
  std::cout << "Number of steps: " << timestep_info.n_steps << std::endl;

  // Force callback is delegated to the physics object.
  auto force_func = [&](real_t t, la::Vector& f) { physics.force(t, f); };

  // Choose integrator type: RK4 (use_imex=0) or RK4IMEX (use_imex=1)
  // Comparison showed they are equivalent
  const bool use_imex = 0;

  std::optional<advection_example::RK4Integrator> rk4_integrator;
  std::vector<std::pair<real_t, la::Vector>> imex_snapshots;
  real_t final_time_reached = 0.0;

  if (use_imex) {
    std::cout << "Using RK4IMEX integrator" << std::endl;
    
    using timeintegration::RK4IMEX;
    using timeintegration::TimeIntegratorDIRKIMEX;
    using RK4IMEXIntegrator = TimeIntegratorDIRKIMEX<RK4IMEX>;
    
    RK4IMEXIntegrator integrator(
        0.0,                      // initial time
        time_config.final_time,   // final time
        timestep_info.dt,         // step size
        u_current,                // initial condition
        M,                        // mass matrix
        A,                        // linear operator
        force_func);
    
    // Manually capture snapshots for IMEX integrator (no built-in snapshot support)
    imex_snapshots.reserve(time_config.num_snapshots);
    
    // Time stepping with manual snapshot capture
    while (integrator.getTime() < time_config.final_time) {
      integrator.step();
      
      // Capture snapshot at regular intervals
      double time_ratio = integrator.getTime() / time_config.final_time;
      std::size_t snapshot_index = static_cast<std::size_t>(std::round(time_ratio * (time_config.num_snapshots - 1)));
      
      if (snapshot_index < time_config.num_snapshots && 
          (imex_snapshots.empty() || snapshot_index > imex_snapshots.size() - 1)) {
        la::Vector u_snap(integrator.getSolution().getLocAndGlobSize());
        u_snap.copy(integrator.getSolution());
        imex_snapshots.emplace_back(integrator.getTime(), std::move(u_snap));
      }
    }
    
    u_current.copy(integrator.getSolution());
    final_time_reached = integrator.getTime();
  } else {
    std::cout << "Using RK4 integrator" << std::endl;
    
    rk4_integrator.emplace(
        0.0,                      // initial time
        time_config.final_time,   // final time
        timestep_info.dt,         // step size
        u_current,                // initial condition
        M,                        // mass matrix
        A,                        // linear operator
        force_func);
    
    rk4_integrator->enableSnapshots(time_config.num_snapshots);
    
    // Time stepping
    while (rk4_integrator->getTime() < time_config.final_time) {
      rk4_integrator->step();
    }
    rk4_integrator->finalize();  // Ensure final snapshot captured
    
    u_current.copy(rk4_integrator->getSolution());
    final_time_reached = rk4_integrator->getTime();
  }

  const auto& snapshots = use_imex ? imex_snapshots : rk4_integrator->getSnapshots();

  std::cout << "Time integration complete (final time: " << final_time_reached
            << ")\n"
            << std::endl;

  // Step 2 feature: compute diagnostics for each snapshot.
  std::vector<advection_example::DGAssembly::Diagnostic> diagnostics;
  diagnostics.reserve(snapshots.size());
  
  for (std::size_t i = 0; i < snapshots.size(); ++i) {
    const auto& [t, u_snap] = snapshots[i];
    const auto* initial_diag = (i == 0) ? nullptr : &diagnostics[0];
    diagnostics.push_back(dg_assembly.computeDiagnostics(u_snap, t, initial_diag));
  }
  
  dg_assembly.printDiagnostics(diagnostics);

  // Export snapshots and mesh using utility functions.
  std::cout << "Exporting " << snapshots.size()
            << " snapshots to single VTU file..." << std::endl;
  advection_example::exportSnapshots(
      snapshots, mesh, dg_assembly, u_current, u_exact, 
      dg_config.mesh_kind, dg_config.mesh_index, dg_config.polynomial_order);
  advection_example::exportMesh(mesh, dg_config.mesh_kind, dg_config.mesh_index);

  // Step 2 feature: compute error metrics.
  const auto errors = 
      dg_assembly.computeErrors(u_current, u_exact, u_exact_expr);

  std::cout << "L2 Error (matrix-based): " << errors.errL2 << std::endl;
  std::cout << "L2 Error (integration-based): " << errors.errL2_integral << std::endl;
  std::cout << "DG Error: " << errors.errDG << std::endl;

  // Return error metrics along with mesh diameter
  return std::make_tuple(errors, h);
}

// ============================================================================
// Integrator Comparison
// ============================================================================

void compareIntegrators(
    const geometry::Mesh2D<double, index_t>& mesh,
    const advection_example::AdvectionPhysics& physics,
    const DGConfig& dg_config,
    const TimeIntegrationConfig& time_config) {
  std::cout << "\n========== INTEGRATOR COMPARISON MODE ==========" << std::endl;
  std::cout << "Running RK4 vs RK4IMEX side-by-side comparison" << std::endl;

  // DG assembly
  advection_example::DGAssembly dg_assembly(mesh, physics, dg_config.polynomial_order);
  
  dg_assembly.assembleSystem();
  auto& M = dg_assembly.massMatrix();
  auto& A = dg_assembly.advectionMatrix();

  // Project initial solution
  la::Vector u_current = dg_assembly.projectExpression(physics.initialCondition());
  
  // Compute time step
  const real_t h = dg_assembly.computeMeshDiameter();
  const real_t vel_magnitude = physics.velocityMagnitude();
  const auto timestep_info =
      advection_example::RK4Integrator::calculateTimestepByCFL(
          time_config.CFL, h, vel_magnitude, time_config.final_time);

  // Force callback
  auto force_func = [&](real_t t, la::Vector& f) { physics.force(t, f); };

  // Run comparison
  auto report = advection_example::compareIntegrators<advection_example::RK4Integrator>(
      u_current, M, A, force_func, 0.0, time_config.final_time, timestep_info.dt, time_config.num_snapshots);
  
  report.print();
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  // Try to parse JSON settings first
  json settings = parseCmdOptions(argc, argv);
  bool use_json = !settings.empty();

  // Determine parameters (JSON or command-line)
  index_t order, n_lvls;
  std::string mesh_kind;
  real_t cx, cy;

  // Create configuration objects with defaults
  DGConfig dg_config;
  TimeIntegrationConfig time_config;

  if (use_json) {
    // Read from JSON
    order = settings["Space-time discretization"]["order"];
    n_lvls = settings["Mesh information"]["convergence_levels"];
    mesh_kind = settings["Mesh information"]["mesh_kind"];
    time_config.final_time = settings["Space-time discretization"]["T_final"];
    time_config.CFL = settings["Space-time discretization"]["CFL"];
    time_config.num_snapshots = settings["Space-time discretization"].value("num_snapshots", 5);
    cx = settings["Problem parameters"]["velocity_x"];
    cy = settings["Problem parameters"]["velocity_y"];

    std::cout << "\n========== Using JSON Configuration =========="
              << std::endl;
  } else {
    // Use command-line arguments
    if (argc < 3) {
      std::cout << "Usage: " << argv[0] << " <config.json>\n"
                << "   OR: " << argv[0] << " <order> <mesh_kind> [n_levels]\n\n"
                << "Arguments (command-line mode):\n"
                << "  order:      polynomial order (e.g., 1, 2, 3)\n"
                << "  mesh_kind:  'voronoi_periodic'\n"
                << "  n_levels:   refinement levels (default: 0)\n\n"
                << "Arguments (JSON mode):\n"
                << "  config.json: path to JSON configuration file\n";
      printMeshKindOptions();
      return -1;
    }

    order = std::atoi(argv[1]);
    mesh_kind = std::string(argv[2]);
    n_lvls = (argc > 3) ? std::atoi(argv[3]) : 0;

    // Use default values for parameters not in command line
    time_config.final_time = 1.0;
    time_config.CFL = 0.05;
    time_config.num_snapshots = 5;
    cx = 1.0;
    cy = 0.0;

    std::cout << "\n========== Using Command-Line Arguments =========="
              << std::endl;
  }

  std::cout << "\n========== Advection DG on Periodic Polytopic Meshes "
            << "===========" << std::endl;
  std::cout << "Order: " << order << ", Mesh: " << mesh_kind
            << ", Levels: " << n_lvls << std::endl;

  // Load meshes
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (mesh_kind == "voronoi_periodic") {
    meshes = getPeriodicMeshes2D(n_lvls);
  } else {
    std::cout << "ERROR: unknown mesh kind '" << mesh_kind << "'\n";
    std::cout
        << "Currently only 'voronoi_periodic' meshes support periodic BCs.\n";
    printMeshKindOptions();
    return -1;
  }

  std::cout << "Loaded " << meshes.size() << " mesh(es)\n" << std::endl;

  // Create physics object
  advection_example::AdvectionPhysics physics(cx, cy);
  
  // Finish configuring DG settings
  dg_config.polynomial_order = order;
  dg_config.mesh_kind = mesh_kind;
  dg_config.mesh_index = 0;

  // Check for integrator comparison mode (set via VULPES_COMPARE_INTEGRATORS env var)
  const char* compare_env = std::getenv("VULPES_COMPARE_INTEGRATORS");
  if (compare_env && std::string(compare_env) == "1") {
    // Run comparison on first mesh only for brevity
    compareIntegrators(meshes[0], physics, dg_config, time_config);
    return 0;
  }

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_errors_integral(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  for (std::size_t i = 0; i < meshes.size(); i++) {
    std::cout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
              << std::endl;
    dg_config.mesh_index = i;  // Update mesh index for output naming
    const auto [errors, h] = solveAdvection(meshes[i], physics, dg_config, time_config);
    L2_errors[i] = errors.errL2;
    L2_errors_integral[i] = errors.errL2_integral;
    DG_errors[i] = errors.errDG;
    h_vec[i] = h;
  }

  if (meshes.size() > 1) {
    // Convergence analysis
    std::cout << "\n========== Convergence Analysis ==========" << std::endl;
    std::cout << std::setw(12) << "h" << std::setw(15) << "L2 Error"
              << std::setw(15) << "L2 Error Int" << std::setw(15) << "DG Error"
              << std::endl;
    std::cout << std::string(72, '-') << std::endl;

    for (std::size_t i = 0; i < meshes.size(); i++) {
      std::cout << std::scientific << std::setprecision(3) << std::setw(12)
                << h_vec[i] << std::setw(15) << L2_errors[i] << std::setw(15)
                << L2_errors_integral[i] << std::setw(15) << DG_errors[i]
                << std::endl;
    }
  }

  return 0;
}
