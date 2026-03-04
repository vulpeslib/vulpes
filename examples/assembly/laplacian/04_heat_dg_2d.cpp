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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/timeintegration/cranknicolson.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;
constexpr bool print_solution = true;

auto getPolyMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  index_t nel = 8;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
    nel *= 2;
  }
  return meshes;
}

auto getCartesianMeshes2D(index_t n_lvls, bool tria) {
  using MeshType = geometry::Mesh2D<double, index_t>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::rectangle<double, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria));
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  return meshes;
}

auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  // Cap n_lvls at 8 to avoid requesting non-existent mesh files
  if (n_lvls > 8) {
    n_lvls = 8;
  }
  // read periodic meshes
  if (n_lvls > 0) {
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      meshes.push_back(geometry::mesh2d::read<double, index_t>(
          base_path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
          "_voronoi.vtu"));
    }
  } else {  // A debugging almost squared mesh
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        "/workspaces/vulpes/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errL2_integral;
  double errH1;
  double h;
};

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  tria             : structured cartesian triangle meshes\n"
            << "  quad             : structured cartesian quad meshes\n"
            << "  poly             : polygonal meshes from test/data/mesh/\n"
            << "  periodic         : periodic Voronoi mesh in test/data/mesh/\n"
            << std::endl;
}

ProbInfo solveAndComputeError(
    const auto& mesh,
    std::size_t order,
    const std::string& mesh_kind,
    std::size_t mesh_index = 0) {
  const double time_step = 1e-6;
  const double final_time = 1e-4;
  double time = 0.0;
  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });

  // Check if mesh is periodic to decide which expressions to use
  const bool is_periodic = geometry::mesh2d::isPeriodic(mesh);

  fe::FeExpressionFunctionWrapper<dim> force_expr(
      [&time, is_periodic](const auto& pt) {
        constexpr auto pi = M_PI;
        const auto x = pt[0];
        const auto y = pt[1];

        if (is_periodic) {
          // Biperiodic case: u(x,y,t) = sin(2*pi*x)*sin(2*pi*y)*exp(-t)
          // f(x,y,t) = -u_t + 8*pi^2*u = 8*pi^2*sin(2*pi*x)*sin(2*pi*y)*exp(-t)
          // - sin(2*pi*x)*sin(2*pi*y)*exp(-t)
          return (8.0 * pi * pi - 1.0) * std::sin(2 * pi * x) *
                 std::sin(2 * pi * y) * std::exp(-time);
        } else {
          // Non-periodic case: u(x,y,t) = (cos(pi*x)*cos(pi*y) + 2)*exp(-t)
          return -(std::cos(pi * x) * std::cos(pi * y) + 2) * std::exp(-time) +
                 2 * pi * pi * std::cos(pi * x) * std::cos(pi * y) *
                     std::exp(-time);
        }
      },
      order + 2);

  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [&time, is_periodic](const auto& pt) {
        constexpr auto pi = M_PI;
        const auto x = pt[0];
        const auto y = pt[1];

        if (is_periodic) {
          // Biperiodic case: u(x,y,t) = sin(2*pi*x)*sin(2*pi*y)*exp(-t)
          return std::sin(2 * pi * x) * std::sin(2 * pi * y) * std::exp(-time);
        } else {
          // Non-periodic case: u(x,y,t) = (cos(pi*x)*cos(pi*y) + 2)*exp(-t)
          return (std::cos(pi * x) * std::cos(pi * y) + 2) * std::exp(-time);
        }
      },
      order);
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force_expr * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_rhs_exact = u_exact_expr * v;

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_F, &wf_rhs_exact),
      std::tuple(&wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), rhs_exact(dof_handler);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id];
    A.insertValues(int_qfree.getIntegral(&wf_stiff), ii, ii);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff), ii, ii);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass), ii, ii);

    A.insertValues(int_qfree.getIntegral(&wf_IA), ii, ii);
    A.insertValues(int_qfree.getIntegral(&wf_IA), ii, ii, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA), ii, ii);
    A.insertValues(int_qfree.getIntegral(&wf_SA), ii, ii);

    rhs.insertValues(int_smplx.getIntegral(&wf_F), ii);
    rhs_exact.insertValues(int_smplx.getIntegral(&wf_rhs_exact), ii);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];
      A.insertValues(int_qfree.getIntegral(&wf_IAn, ni), ii, iin);
      A.insertValues(int_qfree.getIntegral(&wf_IAn, ni), iin, ii, la::RowMajor);
      A.insertValues(int_qfree.getIntegral(&wf_SAn, ni), ii, iin);
      dGA.insertValues(int_qfree.getIntegral(&wf_SAn, ni), ii, iin);
    }
  }
  pcout << "Finish assembly" << std::endl;
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();
  pcout << "Finish compressing" << std::endl;

  la::Vector u0(dof_handler);
  {
    la::LinearSolver solver_mass(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_mass.setOperators(Mprj);
    solver_mass.solve(rhs_exact, u0);
  }

  // Export initial solution if requested
  if (print_solution) {
    std::cout << "Exporting initial solution..." << std::endl;
    std::filesystem::create_directories("output_vtk");

    // Export mesh only (for post-processing)
    geometry::MeshExporter mesh_exporter(mesh);
    mesh_exporter.save(
        "output_vtk/Heat2D_Mesh_" + mesh_kind + "_" +
        std::to_string(mesh_index) + ".vtu");

    std::ostringstream oss_dt;
    oss_dt << std::scientific << std::setprecision(0) << time_step;
    std::string dt_str = oss_dt.str();

    geometry::MeshExporterSubmesh exporter(mesh, 10);
    exporter.attachVertexData(
        "u_h", postprocessing::projectSolutionSubmesh(
                   exporter, dof_handler, cell_manager, u0));
    exporter.save(
        "output_vtk/Heat2D_P" + std::to_string(order) + "_" + mesh_kind + "_" +
        std::to_string(mesh_index) + "_dt" + dt_str + "_step0.vtu");
  }

  const auto force_eval = [&](double t, la::Vector& force) {
    time = t;
    force.zero();
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id];
      force.insertValues(int_smplx.getIntegral(&wf_F), ii);
      force.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);
    }
    force.compress();
  };

  timeintegration::CrankNicolsonSolver time_stepper(
      time_step, 0.0, final_time, A, Mprj, u0, force_eval);

  while (time_stepper.time() < time_stepper.finalTime()) {
    time_stepper.step();
  }
  pcout << "Final time: " << time_stepper.time() << std::endl;

  const auto& uh = time_stepper.getSolution();

  la::Vector u_exact(dof_handler);
  {
    time = time_stepper.time();
    rhs_exact.zero();
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id];
      rhs_exact.insertValues(int_smplx.getIntegral(&wf_rhs_exact), ii);
    }
    rhs_exact.compress();

    la::LinearSolver solver_mass(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_mass.setOperators(Mprj);
    solver_mass.solve(rhs_exact, u_exact);
  }

  const auto errL2 = assemble::dg::computeError(dof_handler, uh, u_exact, Mprj);
  const auto errL2_integral = assemble::dg::computeL2Error<dim>(
      mesh, cell_manager, dof_handler, uh, u_exact_expr);
  const auto errH1 = assemble::dg::computeError(dof_handler, uh, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  if (!print_solution) {
    return ProbInfo{
        .errL2 = errL2,
        .errL2_integral = errL2_integral,
        .errH1 = errH1,
        .h = h};
  }

  // Export Solution - Final time
  {
    std::cout << "Exporting solution at final time..." << std::endl;
    std::filesystem::create_directories("output_vtk");

    // Export mesh only (for post-processing)
    geometry::MeshExporter mesh_exporter(mesh);
    mesh_exporter.save(
        "output_vtk/Heat2D_Mesh_" + mesh_kind + "_" +
        std::to_string(mesh_index) + ".vtu");

    // Compute pointwise error
    la::Vector u_error(uh);
    u_error.add(-1.0, u_exact);

    // Calculate step number
    index_t step_number = std::round(time_stepper.time() / time_step);

    // Format dt for filename
    std::ostringstream oss_dt;
    oss_dt << std::scientific << std::setprecision(0) << time_step;
    std::string dt_str = oss_dt.str();

    geometry::MeshExporterSubmesh exporter(mesh, 10);
    exporter.attachVertexData(
        "u_h", postprocessing::projectSolutionSubmesh(
                   exporter, dof_handler, cell_manager, uh));
    exporter.attachVertexData(
        "u_exact", postprocessing::projectSolutionSubmesh(
                       exporter, dof_handler, cell_manager, u_exact));
    exporter.attachVertexData(
        "u_error", postprocessing::projectSolutionSubmesh(
                       exporter, dof_handler, cell_manager, u_error));
    exporter.save(
        "output_vtk/Heat2D_P" + std::to_string(order) + "_" + mesh_kind + "_" +
        std::to_string(mesh_index) + "_dt" + dt_str + "_step" +
        std::to_string(step_number) + ".vtu");
  }

  return ProbInfo{
      .errL2 = errL2, .errL2_integral = errL2_integral, .errH1 = errH1, .h = h};
}

int main(int argc, char** argv) {
  mpi::MpiHandle::init(&argc, &argv);
  if (argc < 4) {
    std::cout << "ERROR: you must pass order, #lvls, mesh kind" << std::endl;
    printMeshKindOptions();
    return -1;
  }

  // Test pcout
  pcout.level(LogLevel::DEBUG) << "This is a debug message" << std::endl;
  pcout.level(LogLevel::INFO) << "This is an info message" << std::endl;
  pcout.level(LogLevel::ERROR) << "This is an error message" << std::endl;

  pcout << "----------------------------------------" << std::endl;

  const index_t order = std::atoi(argv[1]);
  const index_t nlvls = std::atoi(argv[2]);
  const std::string mesh_kind(argv[3]);

  pcout << "Running Heat equation with parameters:" << std::endl;
  pcout << "----------------------------------------" << std::endl;
  pcout << "order: " << order << std::endl;
  pcout << "nlvls: " << nlvls << std::endl;
  pcout << "mesh_kind: " << mesh_kind << std::endl;

  const auto get_meshes = [&]() {
    if (mesh_kind == "tria") {
      return getCartesianMeshes2D(nlvls, true);
    } else if (mesh_kind == "quad") {
      return getCartesianMeshes2D(nlvls, false);
    } else if (mesh_kind == "poly") {
      return getPolyMeshes2D(nlvls);
    } else if (mesh_kind == "periodic") {
      return getPeriodicMeshes2D(nlvls);
    } else {
      std::cout << "ERROR: unknown mesh kind" << std::endl;
      printMeshKindOptions();
      std::exit(-1);
    }
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_errors_integral(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  pcout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order, mesh_kind, i);

    L2_errors[i] = info.errL2;
    L2_errors_integral[i] = info.errL2_integral;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    pcout << "Mesh diameter: " << h_vec[i] << std::endl;
    pcout << "L2 Error (matrix-based) for mesh number " << i + 1 << ": "
          << L2_errors[i] << std::endl;
    pcout << "L2 Error (integration-based) for mesh number " << i + 1 << ": "
          << L2_errors_integral[i] << std::endl;
    pcout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
          << std::endl;
  }

  const auto L2_conv_orders_matrix =
      postprocessing::computeOrder(L2_errors, h_vec);
  const auto L2_conv_orders_integration =
      postprocessing::computeOrder(L2_errors_integral, h_vec);
  const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
  pcout << "L2 convergence orders (matrix): " << L2_conv_orders_matrix
        << std::endl;
  pcout << "L2 convergence orders (integration): " << L2_conv_orders_integration
        << std::endl;
  pcout << "DG convergence orders: " << DG_conv_orders << std::endl;

  // Save results to csv file
  {
    const std::string output_path = "output_vtk";
    std::ofstream file(output_path + "/Heat2D_convergence_results.csv");
    file << "h,L2_error,DG_error,L2_error_integral,L2_order_matrix,L2_order_"
            "integral,DG_order\n";
    for (std::size_t i = 0; i < h_vec.size(); ++i) {
      file << h_vec[i] << "," << L2_errors[i] << "," << DG_errors[i] << ","
           << L2_errors_integral[i] << ",";
      if (i == 0) {
        file << ",,";
      } else {
        file << L2_conv_orders_matrix[i - 1] << ","
             << L2_conv_orders_integration[i - 1] << ","
             << DG_conv_orders[i - 1];
      }
      file << "\n";
    }
    file.close();
  }
  Profiler::print();

  return 0;
}
