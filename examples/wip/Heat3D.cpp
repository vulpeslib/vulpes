// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

using json = nlohmann::json;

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
constexpr std::size_t dim = 3;

auto getPolyMeshes3D(const std::string& base_path) {
  std::vector<geometry::Mesh3D<double, index_t>> meshes;
  for (index_t nel : {64, 128, 256}) {
    meshes.push_back(geometry::mesh3d::readVTU<double, index_t>(
        base_path + "Mesh_cube_poly_" + std::to_string(nel) + ".vtu"));
  }
  return meshes;
}

auto getCartesianMeshes3D(index_t n_lvls, bool tet) {
  using MeshType = geometry::Mesh3D<double, index_t>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh3d::rect_cuboid<double, index_t>(
        {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, tet));
    n = std::round(double(n) * std::pow(2.0, 1.0 / 3.0));
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errL2int;
  double errH1;
  double h;
};

ProbInfo solveAndComputeError(
    const auto& settings, const auto& mesh, std::size_t order) {

  const double time_step = settings["Space-time discretization"]["Dt"];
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
  // fe::FeExpressionFunctionWrapper<dim> force_expr(
  //     [&time](const auto& pt) {
  //       auto u =  std::sin(2 * M_PI * pt[0]) *
  //                 std::sin(2 * M_PI * pt[1]) *
  //                 std::sin(2 * M_PI * pt[2]) *
  //                 std::exp(-time);
  //       return -u + 12.0 * M_PI * M_PI * u;
  //     },
  //     order + 2);
  // fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
  //     [&time](const auto& pt) {
  //       return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]) *
  //              std::sin(2 * M_PI * pt[2]) * std::exp(-time);
  //     },
  //     order);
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
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    A.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);

    A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(
        int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);
    rhs_exact.insertValues(
        int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);
    

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      A.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
          la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);
      dGA.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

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

   // Compute errors
   pcout << "Computing errors..." << std::endl;

  const auto errL2 = assemble::dg::computeError(dof_handler, uh, u_exact, Mprj);
  const auto errL2int = assemble::dg::computeL2Error(
      mesh, cell_manager, dof_handler, uh, u_exact_expr);
  const auto errH1 = assemble::dg::computeError(dof_handler, uh, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  // Export Solution
  {
    la::Vector eh(dof_handler);
    eh.copy(uh);
    eh.add(-1.0, u_exact);
    eh.pow(2.0);

    geometry::MeshExporterSubmesh exporter(mesh, 10);

    exporter.attachVertexData(
        "u_ex", postprocessing::projectSolutionSubmesh(
                    exporter, dof_handler, cell_manager, u_exact));
    exporter.attachVertexData(
        "u", postprocessing::projectSolutionSubmesh(
                 exporter, dof_handler, cell_manager, uh));
    exporter.attachVertexData(
        "u0", postprocessing::projectSolutionSubmesh(
                     exporter, dof_handler, cell_manager, u0));
    exporter.attachVertexData(
        "err_L2", postprocessing::projectSolutionSubmesh(
                      exporter, dof_handler, cell_manager, eh));
    exporter.save("output_vtk/Heat3D_submesh.vtu");

  }

  return ProbInfo{.errL2 = errL2, .errL2int = errL2int, .errH1 = errH1, .h = h};
}

int main(int argc, char** argv) {
  mpi::MpiHandle::init(&argc, &argv);
  const auto settings = parseCmdOptions(argc, argv);

  const index_t order = settings["Space-time discretization"]["order"];

  pcout << "order: " << order << std::endl;

  // Get path from settings
  std::string mesh_kind = settings["Mesh information"]["type"];
  std::string mesh_directory = settings["Mesh information"]["mesh_path"];
  pcout << "mesh_kind: " << mesh_kind << std::endl;

  const auto get_meshes = [&]() {
    if (mesh_kind == "tet") {
      const index_t nvls = settings["Mesh information"]["convergence_levels"];
      return getCartesianMeshes3D(nvls, true);
    } else if (mesh_kind == "hexa") {
      return getCartesianMeshes3D(10, false);
    } else if (mesh_kind == "poly") {
      return getPolyMeshes3D(mesh_directory);
    } else {
      pcout << "ERROR: unknown mesh kind" << std::endl;
      std::exit(-1);
    }
  };

  pcout << "Preparing meshes..." << std::endl;
  const auto meshes = get_meshes();
  pcout << "Meshes prepared." << std::endl;

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_int_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  pcout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    pcout << "-------------------------------------------------------------\n" 
          << "MESH NUMBER: " << std::to_string(i) << std::endl;

    const auto info = solveAndComputeError(settings, meshes[i], order);
    
    L2_errors[i] = info.errL2;
    L2_int_errors[i] = info.errL2int;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    pcout << "Mesh diameter: " << h_vec[i] << std::endl;
    pcout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    pcout << "L2 Integrated Error for mesh number " << i + 1 << ": " << L2_int_errors[i]
              << std::endl;
    pcout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
  const auto L2_int_conv_orders = postprocessing::computeOrder(L2_int_errors, h_vec);
  const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
  pcout << "L2 convergence orders: " << L2_conv_orders << std::endl;
  pcout << "L2 Integrated convergence orders: " << L2_int_conv_orders << std::endl;
  pcout << "DG convergence orders: " << DG_conv_orders << std::endl;

  // Save results to csv file
  
  {
    const std::string output_path = settings["Mesh information"]["output_path"];
    pcout << "Saving convergence results to " + output_path + "/Heat3D_hconvergence_poly_P" +
       std::to_string(order) + ".csv" << std::endl;
    std::ofstream file(output_path + "/Heat3D_hconvergence_poly_P"+ std::to_string(order) + ".csv");
    if (!file) {
      pcout.level(LogLevel::ERROR) << "Cannot open converegence file." << std::endl;
    }
    file << "h,L2_error,L2_int_error,DG_error\n";
    for (std::size_t i = 0; i < h_vec.size(); ++i) {
      file << h_vec[i] << "," << L2_errors[i] << "," << L2_int_errors[i] << "," << DG_errors[i] << "\n";
    }
    file.close();
  }

  return 0;
}
