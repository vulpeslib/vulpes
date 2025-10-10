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

#include <nlohmann/json.hpp>

#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/expression_parser.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

using json = nlohmann::json;

json parseCmdOptions(int argc, char* argv[]) {
  std::string filename = "./settings.json";
  if (argc > 1) {
    filename = std::string(argv[1]);
  }

  std::cout << "Using as settings file: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    std::cout << "ERROR: cannot open file " << filename << std::endl;
    std::exit(-1);
  }
  json settings = json::parse(f);
  return settings;
}

int main(int argc, char* argv[]) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  mpi::MpiHandle::init(&argc, &argv);
  // parse file parameters
  const auto settings = parseCmdOptions(argc, argv);
  const index_t order = settings["order"];
  const std::string mesh_path = settings["mesh_path"];
  vutils::ExpressionParser<Dim> fx(settings["force_x"], "x", "y");
  vutils::ExpressionParser<Dim> fy(settings["force_y"], "x", "y");
  vutils::ExpressionParser<Dim> ux(settings["sol_x"], "x", "y");
  vutils::ExpressionParser<Dim> uy(settings["sol_y"], "x", "y");
  // read mesh
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(mesh_path);
  // define finite element space and functions
  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  // define constants
  const double lambda_par = 2.0;
  const double mu_par = 1.0;
  fe::FeExpressionConstant<Dim> lambda(lambda_par);
  fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_par);
  fe::FeExpressionConstant<Dim> lambda_plus_twice_mu(lambda_par + 2.0 * mu_par);
  fe::FeExpressionConstant<Dim> half(0.5);
  // define force and exact solution
  fe::FeExpressionFunctionWrapper<Dim, Dim> force(
      [&fx, &fy](const auto& pt) {
        return Eigen::Vector2d{fx.evaluate(&pt[0]), fy.evaluate(&pt[0])};
      },
      order);
  fe::FeExpressionFunctionWrapper<Dim, Dim> u_ex(
      [&ux, &uy](const auto& pt) {
        return Eigen::Vector2d{ux.evaluate(&pt[0]), uy.evaluate(&pt[0])};
      },
      order);
  // define weak forms
  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));
  auto n = fe::normal(fe_space);
  auto gamma = assemble::dg::createPenaltyExpressionKb<Dim>(order, 10.0);
  const auto S = [&](auto&& w, auto&& t) {
    return gamma * (fe::inner(w, t) + fe::inner(w, n) * fe::inner(t, n));
  };
  const auto IT = [&](auto&& w, auto&& t) {
    return twice_mu * fe::inner(fe::symgrad(w), fe::outer(t, n)) +
           lambda * (fe::trsymgrad(w) * fe::inner(t, n));
  };
  auto wf_S = S(u, v);
  auto wf_Sn = -S(u, fe::neigh(v));

  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  auto wf_IT = bc * IT(u, v);
  auto wf_ITn = half * IT(u, fe::neigh(v));
  auto wf_F = fe::inner(force, v);
  auto wf_F_bnd = S(u_ex, v) - IT(v, u_ex);
  auto wf_F_dir =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_u_ex = fe::inner(u_ex, v);
  // `ondiag` is not strictly needed, it just makes simplixification integrals
  // faster by signaling to compute only the diagonal blocks of the matrix
  // It has no effect if you employ qfree integration
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));
  // define classes for assembly
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);
  la::SparseMatrix mat_A(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix mat_M(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix mat_AdG(dof_handler, la::SparseMatrix::Block, Dim);
  la::Vector force_vec(dof_handler, Dim);
  la::Vector u_ex_vec(dof_handler, Dim);
  // define weak form integrators
  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_F, &wf_u_ex), std::tuple(&wf_F_dir));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));
  std::cout << "Assembling..." << std::endl;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    PROFILE(int_simplexify.integrate(cell_id));
    PROFILE(int_qfree.integrate(cell_id));
    const auto ii = dof_handler.getCellToDof()[cell_id];
    mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_stiff), ii, ii);
    mat_AdG.insertValuesBlocked(int_qfree.getIntegral(&wf_stiff), ii, ii);
    mat_M.insertValuesBlocked(int_qfree.getIntegral(&wf_mass), ii, ii);
    force_vec.insertValuesBlocked(int_simplexify.getIntegral(&wf_F), ii);
    force_vec.insertValuesBlocked(int_simplexify.getIntegral(&wf_F_dir), ii);
    u_ex_vec.insertValuesBlocked(int_simplexify.getIntegral(&wf_u_ex), ii);
    mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_IT), ii, ii);
    mat_A.insertValuesBlocked(
        int_qfree.getIntegral(&wf_IT), ii, ii, la::RowMajor);
    mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_S), ii, ii);
    mat_AdG.insertValuesBlocked(int_qfree.getIntegral(&wf_S), ii, ii);
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];
      mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_ITn, ni), ii, iin);
      mat_A.insertValuesBlocked(
          int_qfree.getIntegral(&wf_ITn, ni), iin, ii, la::RowMajor);
      mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_Sn, ni), ii, iin);
      mat_AdG.insertValuesBlocked(int_qfree.getIntegral(&wf_Sn, ni), ii, iin);
    }
  }
  // compress is expensive operation, should mimimize the number of matrices
  // assembled in this way. on the other hand also summing matrices together
  // is expensive, so this is our compromise
  mat_A.compress();
  mat_M.compress();
  mat_AdG.compress();
  force_vec.compress();
  u_ex_vec.compress();
  std::cout << "Solving..." << std::endl;
  la::Vector solution(dof_handler, Dim);
  la::Vector u_ex_modal(dof_handler, Dim);
  la::Vector force_modal(dof_handler, Dim);
  {
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(mat_A);
    solver.solve(force_vec, solution);
  }
  std::cout << "Computing errors..." << std::endl;
  {
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(mat_M);
    solver.solve(u_ex_vec, u_ex_modal);
  }
  const auto errL2 =
      assemble::dg::computeError(dof_handler, solution, u_ex_modal, mat_M);
  const auto errH1 =
      assemble::dg::computeError(dof_handler, solution, u_ex_modal, mat_AdG);
  std::cout << "Error [L2]: " << errL2 << std::endl;
  std::cout << "Error [dG]: " << errH1 << std::endl;
  std::cout << "Exporting..." << std::endl;
  {
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(mat_M);
    solver.solve(force_vec, force_modal);
  }
  {
    geometry::MeshExporter exporter(mesh);
    exporter.attachVertexData(
        "force", postprocessing::projectSolution(
                     dof_handler, cell_manager, force_modal));
    exporter.attachVertexData(
        "u_ex",
        postprocessing::projectSolution(dof_handler, cell_manager, u_ex_modal));
    exporter.attachVertexData(
        "u",
        postprocessing::projectSolution(dof_handler, cell_manager, solution));
    exporter.save("SquareElasticityTest2D.vtu");
  }
  {
    geometry::MeshExporterSubmesh exporter(mesh, 10);
    exporter.attachVertexData(
        "force", postprocessing::projectSolutionSubmesh(
                     exporter, dof_handler, cell_manager, force_modal));
    exporter.attachVertexData(
        "u_ex", postprocessing::projectSolutionSubmesh(
                    exporter, dof_handler, cell_manager, u_ex_modal));
    exporter.attachVertexData(
        "u", postprocessing::projectSolutionSubmesh(
                 exporter, dof_handler, cell_manager, solution));
    exporter.save("SquareElasticityTest2D_submesh.vtu");
  }

  Profiler::print();

  return 0;
}
