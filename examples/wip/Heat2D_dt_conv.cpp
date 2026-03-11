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
#include "vulpes/timeintegration/cranknicolson.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

using json = nlohmann::json;
constexpr bool convergence = true; 

json parseCmdOptions(int argc, char* argv[]) {
  std::string filename = "./settings.json";
  if (argc > 1) {
    filename = std::string(argv[1]);
  }

  pcout << "Using as settings file: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    pcout << "ERROR: cannot open file " << filename << std::endl;
    std::exit(-1);
  }
  json settings = json::parse(f);
  return settings;
}

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;


auto getCartesianMesh2D(index_t n_lvl, bool tria) {
  return geometry::mesh2d::rectangle<double, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n_lvl, n_lvl}, tria);
}

auto getPolyMesh2D(const std::string& base_path, index_t nel) {
  return geometry::mesh2d::read<double, index_t>(
      base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk");
}

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
  std::size_t p;
  double dt;
};

ProbInfo solveAndComputeError(
    const auto& settings, const auto& mesh, std::size_t order, double time_step) {
  const double final_time =
      settings["Space-time discretization"]["Simulation time"];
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
  fe::FeExpressionFunctionWrapper<dim> force_expr(
      [&time](const auto& pt) {
        constexpr auto pi = M_PI;
        const auto x = pt[0];
        const auto y = pt[1];
        const auto z = pt[2];
        return -(std::cos(pi * x) * std::cos(pi * y) * std::cos(pi * z)) *
                   std::exp(-time) +
               3 * pi * pi * std::cos(pi * x) * std::cos(pi * y) *
                   std::cos(pi * z) * std::exp(-time);
      },
      order + 2);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [&time](const auto& pt) {
        return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) *
                std::cos(M_PI * pt[2])) *
               std::exp(-time);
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
  const auto errH1 = assemble::dg::computeError(dof_handler, uh, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }
  if (convergence)
    return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h, .p = order, .dt = time_step};
  // Export Solution
  {
    pcout << "Exporting solution..." << std::endl;
    geometry::MeshExporter exporter(mesh);
    exporter.attachVertexData(
        "u_h", postprocessing::projectSolution(dof_handler, cell_manager, uh));
    exporter.attachVertexData(
        "u_exact",
        postprocessing::projectSolution(dof_handler, cell_manager, u_exact));
    exporter.save("output_vtk/Heat2D.vtu");
  }

  return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h, .p = order, .dt = time_step};
}

int main(int argc, char** argv) {
  // launch for example with ./04_heat_trial 3 8 quad
  mpi::MpiHandle::init(&argc, &argv);
  const auto settings = parseCmdOptions(argc, argv);

  const index_t order = settings["Space-time discretization"]["order"];

  pcout << "order: " << order << std::endl;
  pcout << "Nel: " << settings["Mesh information"]["N_elements"] << std::endl;
  // Get path from settings
  std::string mesh_kind = settings["Mesh information"]["type"];
  std::string mesh_directory = settings["Mesh information"]["mesh_path"];
  pcout << "mesh_kind: " << mesh_kind << std::endl;

  const auto get_mesh = [&](){
    if (mesh_kind == "tet"){
      const index_t nel = settings["Mesh information"]["N_elements"];
      return getCartesianMesh2D(nel, true);
    } else if (mesh_kind == "poly"){
      const index_t nel = settings["Mesh information"]["N_elements"];
      const auto mesh = getPolyMesh2D(mesh_directory, nel);
      return mesh;
    } else {
      pcout << "ERROR: unknown mesh kind" << std::endl;
      std::exit(-1);
    }
  };

  std::vector<double> time_steps = {1e-2, 1e-3, 1e-4, 1e-5};

  pcout << "Preparing meshes..." << std::endl;
  const auto mesh = get_mesh();
  pcout << "Meshes prepared." << std::endl;

  std::vector<double> L2_errors(time_steps.size());
  std::vector<double> DG_errors(time_steps.size());
  std::vector<double> h_vec(time_steps.size());

  for (std::size_t i = 0; i < time_steps.size(); ++i) {
    pcout << "---------------------------------------------------------------\n"
          << " Solving for Dt = " << std::to_string(time_steps[i]) 
          << "\n P = " << order 
          << "\n Nel = " << mesh.numCells() << std::endl;
    const auto info = solveAndComputeError(settings, mesh, order, time_steps[i]);
    
    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    pcout << "Mesh diameter: " << h_vec[i] << std::endl;
    pcout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    pcout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  // Save results to csv file
  
  {
    const std::string output_path = settings["Mesh information"]["output_path"];
    pcout << "Saving convergence results to " + output_path + "/Heat3D_dt_convergence_poly.csv" << std::endl;
    std::ofstream file(output_path + "/Heat3D_dt_convergence_poly.csv");
    if (!file) {
      pcout.level(LogLevel::ERROR) << "Cannot open converegence file." << std::endl;
    }
    file << "h,dt,L2_error,DG_error\n";
    for (std::size_t i = 0; i < h_vec.size(); ++i) {
      file << h_vec[i] << "," << time_steps[i] << "," << L2_errors[i] << "," << DG_errors[i] << "\n";
    }
    file.close();
  }

  return 0;
}