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

// Author: Nicola De March <nicola.demarch@polimi.it>

#include <chrono>
#include <iostream>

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
#include "vulpes/timeintegration/solvermfk.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

auto getPolyMeshes2D(const std::string& base_path) {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  for (index_t nel : {8, 16, 32, 64, 128, 256, 512}) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "/Mesh_P_" + std::to_string(nel) + ".vtk"));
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

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
};

ProbInfo solveAndComputeError(const auto& mesh, std::size_t order) {
  const double time_step = 1e-6;
  const double final_time = 1e-4;
  double time = 0.0;

  const double alpha = 1.0;

  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);

  fe::FeExpressionConstant<dim> alpha_expr(alpha);

  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });

  // Force for dc/dt = Laplace c + alpha |c| - alpha c^2
  fe::FeExpressionFunctionWrapper<dim> force_expr(
      [&time, &alpha](const auto& pt) {
        constexpr auto pi = M_PI;
        const auto x = pt[0];
        const auto y = pt[1];
        return -(std::cos(pi * x) * std::cos(pi * y) + 2) * std::exp(-time) +
               2 * pi * pi * std::cos(pi * x) * std::cos(pi * y) *
                   std::exp(-time) -
               alpha * (std::cos(pi * x) * std::cos(pi * y) + 2) *
                   std::exp(-time) +
               alpha * std::pow(
                           (std::cos(pi * x) * std::cos(pi * y) + 2) *
                               std::exp(-time),
                           2);
      },
      order + 2);

  // Force for dc/dt = Laplace c + alpha |c|
  // fe::FeExpressionFunctionWrapper<dim> force_expr(
  //   [&time, &alpha](const auto& pt) {
  //     constexpr auto pi = M_PI;
  //     const auto x = pt[0];
  //     const auto y = pt[1];
  //     return -(std::cos(pi * x) * std::cos(pi * y) + 2) * std::exp(-time) +
  //             2 * pi * pi * std::cos(pi * x) * std::cos(pi * y) *
  //                 std::exp(-time) -
  //             alpha * (std::cos(pi * x) * std::cos(pi * y) + 2) *
  //             std::exp(-time) ;
  //   },
  //   order + 2);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [&time](const auto& pt) {
        return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) + 2) *
               std::exp(-time);
      },
      order + 2);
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
  pcout.level(LogLevel::INFO) << "Finish assembly" << std::endl;
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();
  pcout.level(LogLevel::INFO) << "Finish compressing" << std::endl;

  la::Vector u0(dof_handler);
  {
    la::LinearSolver solver_mass(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_mass.setOperators(Mprj);
    solver_mass.solve(rhs_exact, u0);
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

  timeintegration::CrankNicolsonMFK time_stepper(
      time_step, 0.0, final_time, A, Mprj, u0, force_eval);

  while (time_stepper.time() < time_stepper.finalTime()) {
    la::Vector nl_reaction(dof_handler);
    la::SparseMatrix nl_quadratic(dof_handler);

    la::Vector u_h = time_stepper.getUstar();
    u_h.abs();

    fe::FeExpressionFeProjection<dim, decltype(fe_space), decltype(dof_handler)>
        u_expr(u_h, fe_space, dof_handler);

    auto wf_nl_reaction = alpha_expr * u_expr * v;
    auto wf_nl_quadratic = alpha_expr * u_expr * u * v;

    assemble::WeakFormIntegratorSimplexify integrator_nl_reaction(
        mesh, cell_manager, std::tuple(&wf_nl_reaction));
    assemble::WeakFormIntegratorQFree integrator_nl_quadratic(
        mesh, cell_manager, std::tuple(&wf_nl_quadratic));

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_nl_reaction.integrate(cell_id);
      integrator_nl_quadratic.integrate(cell_id);

      const auto ii = dof_handler.getCellToDof()[cell_id];
      nl_reaction.insertValues(
          integrator_nl_reaction.getIntegral(&wf_nl_reaction), ii);
      nl_quadratic.insertValues(
          integrator_nl_quadratic.getIntegral(&wf_nl_quadratic), ii);
    }
    nl_reaction.compress();
    nl_quadratic.compress();

    time_stepper.step(nl_reaction, nl_quadratic);
  }

  pcout.level(LogLevel::INFO)
      << "Final time: " << time_stepper.time() << std::endl;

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
  const auto errH1 = assemble::dg::computeError(dof_handler, uh, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  // Export Solution
  {
    pcout.level(LogLevel::INFO) << "Exporting solution..." << std::endl;
    geometry::MeshExporter exporter(mesh);
    exporter.attachVertexData(
        "u_h", postprocessing::projectSolution(dof_handler, cell_manager, uh));
    exporter.attachVertexData(
        "u_exact",
        postprocessing::projectSolution(dof_handler, cell_manager, u_exact));
    exporter.save("output_vtk/Heat2D.vtu");
  }

  return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h};
}

int main(int argc, char** argv) {
  mpi::MpiHandle::init(&argc, &argv);
  if (argc < 4) {
    pcout.level(LogLevel::ERROR)
        << "ERROR: you must pass order, #lvls, mesh kind" << std::endl;
    return -1;
  }

  const index_t order = std::atoi(argv[1]);
  const index_t nlvls = std::atoi(argv[2]);
  const std::string mesh_kind(argv[3]);

  pcout.level(LogLevel::INFO) << "order: " << order << std::endl;
  pcout.level(LogLevel::INFO) << "nlvls: " << nlvls << std::endl;
  pcout.level(LogLevel::INFO) << "mesh_kind: " << mesh_kind << std::endl;

  const auto get_meshes = [&]() {
    if (mesh_kind == "tria") {
      return getCartesianMeshes2D(nlvls, true);
    } else if (mesh_kind == "quad") {
      return getCartesianMeshes2D(nlvls, false);
    } else if (mesh_kind == "poly") {
      return getPolyMeshes2D("/workspaces/vulpes/test/data/mesh/");
    } else {
      pcout.level(LogLevel::ERROR) << "ERROR: unknown mesh kind" << std::endl;
      std::exit(-1);
    }
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  pcout.level(LogLevel::INFO) << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    pcout.level(LogLevel::INFO) << "Mesh diameter: " << h_vec[i] << std::endl;
    pcout.level(LogLevel::INFO) << "L2 Error for mesh number " << i + 1 << ": "
                                << L2_errors[i] << std::endl;
    pcout.level(LogLevel::INFO) << "DG Error for mesh number " << i + 1 << ": "
                                << DG_errors[i] << std::endl;
  }

  const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
  const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
  pcout.level(LogLevel::INFO)
      << "L2 convergence orders: " << L2_conv_orders << std::endl;
  pcout.level(LogLevel::INFO)
      << "DG convergence orders: " << DG_conv_orders << std::endl;

  // Save results to csv file
  {
    const std::string output_path = "output_vtk";
    std::ofstream logfile(output_path + "/Heat2D_convergence_results.csv");
    if (!logfile.is_open()) {
      vulpes::utils::pcout.level(vulpes::utils::LogLevel::ERROR)
          << "Cannot open file: " << output_path
          << "/Heat2D_convergence_results.csv" << std::endl;
    } else {
      // Wrap the file with pcout_t
      vulpes::utils::pcout_t err_file(logfile);

      // Write header
      err_file << "h,L2_error,DG_error\n";

      // Write data
      for (std::size_t i = 0; i < h_vec.size(); ++i) {
        err_file << h_vec[i] << "," << L2_errors[i] << "," << DG_errors[i]
                 << "\n";
      }

      // Flush and close
      err_file.flush();
      logfile.close();
    }
  }
  // Profiler::print();

  return 0;
}
