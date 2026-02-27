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
// Problem: Find u(t,x) such that
//   du/dt + c.grad(u) = 0  in Omega x (0, T]
//   u(0,x) = u0(x)    initial condition
//   u is periodic on boundary
//
// where c = (cx, cy) is a constant velocity field.
//
// DG Weak Formulation :
//
// For each element K and test function v in Vh:
//
//   Integral_K u_t*v dx + Integral_K (c.grad(u))*v dx
//   - Integral_boundary_K (c.n)*u*v ds = 0
//
// The boundary integral is split into interior and exterior parts:
//   - Interior faces e between K and K': use upwind flux
//   - Exterior faces (periodic): handled via mesh periodicity
//
// Interior Face Flux (Upwind):
// For each interior edge e shared by cells K and K', define:
//
//   F(u_plus, u_minus) = (c.n_e) * u_upwind(u_plus, u_minus)
//
// where the upwind solution is:
//   u_upwind = u_plus     if (c.n_e) >= 0  (outflow from K)
//   u_upwind = u_minus    if (c.n_e) < 0   (inflow to K)
//
// with u_plus = u|_K and u_minus = u|_K'.
//
// Jump across interior face [v] = v_plus - v_minus.
//
// Complete DG formulation integrates:
//
// Cell integral:     Integral_K (c.grad(u))*v dx    (advection in cell K)
// Face integral:    -Integral_e F(u_plus,u_minus)*[v] ds
//   (upwind flux coupling with neighbors)
//
// Time Integration: RK4 IMEX method with:
//   du/dt approx M^{-1}(-A*u)  where M = mass matrix,
//   A = advection + face coupling
//
// ============================================================================

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"
#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/utils/io.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

// Time integration shortcuts
using timeintegration::RK4IMEX;
using timeintegration::TimeIntegratorDIRKIMEX;

// ============================================================================
// Mesh loading
// ============================================================================

auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (n_lvls > 8) n_lvls = 8;  // Cap at available meshes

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
// Problem info and utilities
// ============================================================================

struct ProbInfo {
  double errL2;
  double h;
};

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  voronoi_periodic  : Voronoi meshes from test/data/mesh/ (periodic)\n"
            << std::endl;
}

// ============================================================================
// Main solver
// ============================================================================

ProbInfo solveAdvection(
    const auto& mesh,
    std::size_t order,
    const std::string& mesh_kind,
    std::size_t mesh_index = 0) {
  std::cout << "\n=== Advection DG Solver ===" << std::endl;
  std::cout << "Polynomial order: " << order << std::endl;
  std::cout << "Mesh kind: " << mesh_kind << ", index: " << mesh_index
            << std::endl;

  // Problem parameters
  const real_t T_final = 1.0;
  const real_t dt = 1e-3;
  const index_t n_steps = static_cast<index_t>(T_final / dt);

  // Velocity field: constant velocity on biperiodic domain
  const real_t cx = 1.0;   // constant horizontal velocity
  const real_t cy = 0.0;   // constant vertical velocity

  // Gaussian pulse parameters
  const real_t x0 = 0.5, y0 = 0.5, sigma = 0.1;
  
  // Gaussian function: reused for both initial and exact solution
  auto gaussian = [x0, y0, sigma](const auto& pt) {
    const real_t x = pt[0];
    const real_t y = pt[1];
    return std::exp(-((x - x0) * (x - x0) + (y - y0) * (y - y0)) /
                    (2.0 * sigma * sigma));
  };
  
  // Initial condition: Gaussian pulse centered at (0.3, 0.3)
  fe::FeExpressionFunctionWrapper<dim> u_init(gaussian, order);

  // Exact solution: same Gaussian (periodic domain returns to IC after full advection)
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(gaussian, order);

  // FE setup
  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::cout << "Total DOFs: " << dof_handler.ndofs() << std::endl;

  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);

  // Normal vector for face integrals
  auto n = fe::normal(fe_space);

  // Weak forms
  // Mass matrix: (u, v)
  auto wf_mass = u * v;

  // Vector-valued velocity field as FE expression
  fe::FeExpressionFunctionWrapper<dim, dim> velocity(
      [cx, cy](const auto& /*pt*/) {
        Eigen::Vector<real_t, dim> vel;
        vel << cx, cy;
        return vel;
      },
      0);  // polynomial order = 0
  
  // Advection cell form: (velocity.grad(u)) * v
  auto wf_advec_cell = fe::inner(velocity, fe::grad(u)) * v;

   // TODO: change this to  fe::FeExpressionFaceConstant expression!!!!
  // Upwind selector for DG face term: returns 1.0 for outflow, 0.0 for inflow
  auto upwind_selector = fe::FeExpressionCellConstantNeedNeigh<dim>(
      [cx, cy](const auto& fe_vals, const auto& cells) {
        const auto cell_id = fe_vals.getCellId();
        const auto face_id = fe_vals.getFaceId();
        const auto& cell = *cells[cell_id];
        const auto normal = cell.normals().col(face_id);
        const real_t vel_dot_n = cx * normal(0) + cy * normal(1);
        std::cout << "upwind_selector: cell_id=" << cell_id
                  << ", face_id=" << face_id
                  << ", velocity= [" << cx << ", " << cy << "]"
                  << ", normal= [" << normal(0) << ", " << normal(1) << "]"
                  << ", vel_dot_n= " << vel_dot_n << std::endl;
        return vel_dot_n >= 0.0 ? 0.9 : 0.1;
      });
  
  // DG face term: (velocity.n) * u_upwind * v
  auto u_upwind = upwind_selector * u + 
    (fe::FeExpressionConstant<dim>(1.0) - upwind_selector) * fe::neigh(u);
  auto wf_advec_face = fe::inner(velocity, n) * u_upwind * v;
  //auto wf_advec_face = u_upwind * v;

  // Integrators: qfree for mass, simplexify for advection
  //   (vector expressions + neighbors)
  assemble::WeakFormIntegratorQFree int_qfree_mass(
      mesh, cell_manager, std::tuple(&wf_mass));
  assemble::WeakFormIntegratorSimplexify int_smplx_advec(
      mesh, cell_manager, std::tuple(&wf_advec_cell), std::tuple(&wf_advec_face));

  // Matrices: M (mass), A (advection)
  la::SparseMatrix M(dof_handler), A(dof_handler);

  std::cout << "\nAssembling..." << std::endl;

  const auto& cell_toDof = dof_handler.getCellToDof();

  // Assemble matrices
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_qfree_mass.integrate(cell_id);
    const auto ii = cell_toDof[cell_id];
    M.insertValues(int_qfree_mass.getIntegral(&wf_mass), ii, ii);
  }
  M.compress();
  M.print();


  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx_advec.integrate(cell_id);
    const auto ii = cell_toDof[cell_id];

    // Print cell integral
    const auto cell_integral = int_smplx_advec.getIntegral(&wf_advec_cell);
    // For cell_integral (assumed Eigen::MatrixXd or Eigen::Map)
    std::cout << "Cell " << cell_id << " advection cell integral: ";
    for (int i = 0; i < cell_integral.rows(); ++i) {
      for (int j = 0; j < cell_integral.cols(); ++j) {
        std::cout << cell_integral(i, j) << " ";
      }
    }
    std::cout << std::endl;
    A.insertValues(cell_integral, ii, ii);

    // Neighbor contributions
    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = cell_toDof[neigh_cell_id];
      const auto face_integral = int_smplx_advec.getIntegral(&wf_advec_face, ni);
    std::cout << "Cell " << cell_id << " face " << ni << " (neigh " << neigh_cell_id << ") advection face integral: ";
    for (int i = 0; i < face_integral.rows(); ++i) {
      for (int j = 0; j < face_integral.cols(); ++j) {
        std::cout << face_integral(i, j) << " ";
      }
    }
    std::cout << std::endl;
      std::cout << std::endl;
      A.insertValues(face_integral, ii, iin);
    }
  }
  A.compress();
  A.print();



  std::cout << "Assembly complete" << std::endl;

  // Initial condition: L2 projection of Gaussian IC onto FE space
  // Assemble RHS: (u_init, v)
  fe::TrialFunction u_rhs(fe_space);
  fe::TestFunction v_rhs(fe_space);
  auto wf_init = u_init * v_rhs;
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_init), std::tuple());
  
  la::Vector rhs_init(dof_handler);
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    rhs_init.insertValues(int_smplx.getIntegral(&wf_init),
                         dof_handler.getCellToDof()[cell_id]);
  }
  rhs_init.compress();
  
  // Solve M * u_current = rhs_init
  la::Vector u_current(dof_handler);
  la::LinearSolver solver_init(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver_init.setOperators(M);
  solver_init.solve(rhs_init, u_current);

  std::cout << "\n=== Time Integration (RK4 IMEX) ===" << std::endl;
  std::cout << "Time step: " << dt << ", Final time: " << T_final << std::endl;
  std::cout << "Number of steps: " << n_steps << std::endl;

  // Number of snapshots to save (including initial and final)
  const index_t n_snapshots = 5;
  const index_t snapshot_interval = std::max(1, static_cast<index_t>(n_steps / (n_snapshots - 1)));
  
  // Storage for snapshots
  std::vector<la::Vector> snapshots;
  snapshots.reserve(n_snapshots);
  
  // Store initial condition
  la::Vector u_snapshot_0(dof_handler);
  u_snapshot_0.copy(u_current);
  snapshots.push_back(std::move(u_snapshot_0));

  // RK4 time integration using Vulpes IMEX integrator
  // For pure advection: du/dt = -A*u with zero forcing
  using RK4IMEXIntegrator =
      timeintegration::TimeIntegratorDIRKIMEX<timeintegration::RK4IMEX>;

  // Lambda for zero forcing (pure advection has no RHS)
  auto force_func = [&](real_t /*t*/, la::Vector& f) { f.zero(); };

  // Create integrator: solves M * du/dt = -A * u
  // The integrator expects du/dt = M^{-1}(-A*u), which is handled internally
  RK4IMEXIntegrator integrator(0.0,        // initial time
                               T_final,    // final time
                               dt,         // step size
                               u_current,  // initial condition
                               M,          // mass matrix
                               A,          // linear operator
                               force_func);

  // Time stepping with intermediate snapshots
  index_t step_count = 0;
  index_t snapshot_count = 1;
  while (integrator.getTime() < T_final) {
    integrator.step();
    step_count++;

    // Store snapshot at first time step
    if (step_count == 1 && snapshot_count < n_snapshots) {
      la::Vector u_snapshot(dof_handler);
      u_snapshot.copy(integrator.getSolution());
      snapshots.push_back(std::move(u_snapshot));
      snapshot_count++;
    }
    // Store intermediate snapshots
    else if (step_count % snapshot_interval == 0 && snapshot_count < n_snapshots) {
      la::Vector u_snapshot(dof_handler);
      u_snapshot.copy(integrator.getSolution());
      snapshots.push_back(std::move(u_snapshot));
      snapshot_count++;
    }
  }

  // Copy final solution (Vector assignment is deleted, use memcpy-like semantics)
  u_current.copy(integrator.getSolution());

  std::cout << "Time integration complete (final time: " << integrator.getTime()
            << ")\n"
            << std::endl;

  // Export all snapshots to single VTU file with different field names
  std::cout << "Exporting " << snapshots.size() << " snapshots to single VTU file..." << std::endl;
  {
    std::filesystem::create_directories("output_vtk");
    geometry::MeshExporterSubmesh exporter(mesh, 10);
    
    // Attach each snapshot as a different field
    for (std::size_t i = 0; i < snapshots.size(); ++i) {
      real_t t;
      if (i == 0) {
        t = 0.0;  // Initial condition
      } else if (i == 1) {
        t = dt;   // First time step
      } else {
        t = (i - 1) * snapshot_interval * dt;  // Subsequent snapshots
      }
      std::string field_name = "u_t" +
        std::to_string(static_cast<int>(t * 1000)) + "ms";
      exporter.attachVertexData(
        field_name,
        postprocessing::projectSolutionSubmesh(
          exporter, dof_handler, cell_manager, snapshots[i]));
    }
    
    // Also attach final solution
    const real_t t_final = T_final;
    exporter.attachVertexData(
      "u_t" + std::to_string(static_cast<int>(t_final * 1000)) + "ms",
      postprocessing::projectSolutionSubmesh(
        exporter, dof_handler, cell_manager, u_current));
    
    exporter.save(
      "output_vtk/Advection_DG_2D_P" + std::to_string(order) + "_" +
      mesh_kind + "_" + std::to_string(mesh_index) + "_snapshots.vtu");
  }

  // Error computation: L2 norm of solution
  // TODO: Compute exact solution and compare
  la::Vector M_u(dof_handler);
  M.vmult(u_current, M_u);
  double errL2 = std::sqrt(la::dot(u_current, M_u));

  double h = 0;
  for (const auto& cell : cell_manager.getCells()) {
    h = std::max(h, cell->diameter());
  }

  // Export mesh reference
  {
    std::filesystem::create_directories("output_vtk");
    geometry::MeshExporter mesh_exporter(mesh);
    mesh_exporter.save(
      "output_vtk/Advection_DG_2D_Mesh_" + mesh_kind + "_" +
      std::to_string(mesh_index) + ".vtu");
  }

  std::cout << "Mesh diameter: " << h << std::endl;
  std::cout << "L2 Error: " << errL2 << std::endl;

  return ProbInfo{.errL2 = errL2, .h = h};
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc < 3) {
    std::cout << "Usage: " << argv[0] << " <order> <mesh_kind> [n_levels]\n"
              << "Arguments:\n"
              << "  order:      polynomial order (e.g., 1, 2, 3)\n"
              << "  mesh_kind:  'voronoi_periodic'\n"
              << "  n_levels:   refinement levels (default: 0)\n";
    printMeshKindOptions();
    return -1;
  }

  const index_t order = std::atoi(argv[1]);
  const std::string mesh_kind(argv[2]);
  const index_t n_lvls = (argc > 3) ? std::atoi(argv[3]) : 0;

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
    std::cout << "Currently only 'voronoi_periodic' meshes support periodic BCs.\n";
    printMeshKindOptions();
    return -1;
  }

  std::cout << "Loaded " << meshes.size() << " mesh(es)\n" << std::endl;

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  for (std::size_t i = 0; i < meshes.size(); i++) {
    std::cout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
          << std::endl;
    const auto info = solveAdvection(meshes[i], order, mesh_kind, i);
    L2_errors[i] = info.errL2;
    h_vec[i] = info.h;
  }

  if (meshes.size() > 1) {
    // Convergence analysis
    std::cout << "\n========== Convergence Analysis ==========" << std::endl;
    std::cout << std::setw(12) << "h" << std::setw(15) << "L2 Error"
          << std::setw(15) << "Order" << std::endl;
    std::cout << std::string(42, '-') << std::endl;

    for (std::size_t i = 0; i < meshes.size(); i++) {
      std::cout << std::scientific << std::setprecision(3) << std::setw(12)
                << h_vec[i] << std::setw(15) << L2_errors[i];
      if (i > 0) {
        double order_est = std::log(L2_errors[i - 1] / L2_errors[i]) /
          std::log(h_vec[i - 1] / h_vec[i]);
        std::cout << std::setw(15) << order_est;
      }
      std::cout << std::endl;
    }
  }

  return 0;
}
