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
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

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
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/expression_parser.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/profiler.hpp"

using json = nlohmann::json;
using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 2;
using Mesh2D = geometry::Mesh2D<real_t, index_t>;

json parseCmdOptions(int argc, char* argv[]) {
  if (argc <= 1) {
    throw std::runtime_error(
        "Missing required JSON path. Usage: " + std::string(argv[0]) +
        " <config.json>");
  }
  const std::string filename = argv[1];
  std::cout << "Using settings file: " << filename << std::endl;
  std::ifstream f(filename);
  if (!f) {
    throw std::runtime_error("Cannot open settings file: " + filename);
  }
  try {
    return json::parse(f);
  } catch (const json::exception& error) {
    throw std::runtime_error(
        "Invalid JSON in settings file " + filename + ": " + error.what());
  }
}

template <typename T>
T getRequiredSetting(const json& settings, const std::string& key) {
  if (!settings.contains(key)) {
    throw std::runtime_error("Missing parameter: " + key);
  }
  try {
    return settings.at(key).get<T>();
  } catch (const json::exception& error) {
    throw std::runtime_error("Invalid parameter " + key + ": " + error.what());
  }
}

auto getPolyMeshes(index_t n_lvls) {
  const std::string base = vulpes::getVulpesRoot() + "/test/data/mesh/";
  std::vector<Mesh2D> meshes;
  index_t nel = 8;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<real_t, index_t>(
        base + "Mesh_P_" + std::to_string(nel) + ".vtk"));
    nel *= 2;
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errDG;
  double h;
};

ProbInfo solveAndComputeError(
    const Mesh2D& mesh,
    index_t order,
    const std::string& output_path,
    std::size_t mesh_index,
    bool export_vtk,
    const fe::FeExpressionFunctionWrapper<Dim, Dim>& force,
    const fe::FeExpressionFunctionWrapper<Dim, Dim>& u_ex) {
  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);

  const double lambda_par = 2.0;
  const double mu_par = 1.0;
  fe::FeExpressionConstant<Dim> lambda(lambda_par);
  fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_par);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpressionKb<Dim>(order, 10.0);
  auto n = fe::normal(fe_space);

  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });

  const auto S = [&](auto&& w, auto&& t) {
    return gamma * (fe::inner(w, t) + fe::inner(w, n) * fe::inner(t, n));
  };
  const auto IT = [&](auto&& w, auto&& t) {
    return twice_mu * fe::inner(fe::symgrad(w), fe::outer(t, n)) +
           lambda * (fe::trsymgrad(w) * fe::inner(t, n));
  };

  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));
  auto wf_IT = bc * IT(u, v);
  auto wf_S = S(u, v);
  auto wf_Sn = -S(u, fe::neigh(v));
  auto wf_ITn = half * IT(u, fe::neigh(v));
  auto wf_F = fe::inner(force, v);
  auto wf_F_bnd = S(u_ex, v) - IT(v, u_ex);
  auto wf_F_dir =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_u_ex = fe::inner(u_ex, v);
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);
  la::SparseMatrix mat_A(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix mat_M(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix mat_AdG(dof_handler, la::SparseMatrix::Block, Dim);
  la::Vector force_vec(dof_handler, Dim);
  la::Vector u_ex_vec(dof_handler, Dim);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_F, &wf_u_ex), std::tuple(&wf_F_dir));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));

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
      mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_ITn, ni), iin, ii);
      mat_A.insertValuesBlocked(
          int_qfree.getIntegral(&wf_ITn, ni), ii, iin, la::RowMajor);
      mat_A.insertValuesBlocked(int_qfree.getIntegral(&wf_Sn, ni), iin, ii);
      mat_AdG.insertValuesBlocked(int_qfree.getIntegral(&wf_Sn, ni), iin, ii);
    }
  }

  mat_A.compress();
  mat_M.compress();
  mat_AdG.compress();
  force_vec.compress();
  u_ex_vec.compress();

  la::Vector solution(dof_handler, Dim);
  la::Vector u_ex_modal(dof_handler, Dim);
  {
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(mat_A);
    solver.solve(force_vec, solution);
  }
  {
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(mat_M);
    solver.solve(u_ex_vec, u_ex_modal);
  }

  const auto errL2 =
      assemble::dg::computeError(dof_handler, solution, u_ex_modal, mat_M);
  const auto errDG =
      assemble::dg::computeError(dof_handler, solution, u_ex_modal, mat_AdG);

  if (export_vtk) {
    std::filesystem::create_directories(output_path);
    const std::string stem = "elasticity_tutorial_p" + std::to_string(order) +
                             "_poly_" + std::to_string(mesh_index);
    la::Vector force_modal(dof_handler, Dim);
    {
      la::LinearSolver solver(
          la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
      solver.setOperators(mat_M);
      solver.solve(force_vec, force_modal);
    }
    geometry::MeshExporter exporter(mesh);
    exporter.attachVertexData(
        "u_h",
        postprocessing::projectSolution(dof_handler, cell_manager, solution));
    exporter.attachVertexData(
        "u_ex",
        postprocessing::projectSolution(dof_handler, cell_manager, u_ex_modal));
    exporter.save(output_path + "/" + stem + ".vtu");
  }

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  return ProbInfo{.errL2 = errL2, .errDG = errDG, .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc > 1 &&
      (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
    std::cout << "Usage: " << argv[0] << " <config.json>" << std::endl;
    return 0;
  }

  const auto settings = parseCmdOptions(argc, argv);
  const index_t order = settings["order"];
  const index_t n_lvls = getRequiredSetting<index_t>(settings, "n_lvls");
  const std::string output_path =
      getRequiredSetting<std::string>(settings, "output_path");
  const bool export_vtk = getRequiredSetting<bool>(settings, "export_vtk");

  vutils::ExpressionParser<Dim> fx(settings["force_x"], "x", "y");
  vutils::ExpressionParser<Dim> fy(settings["force_y"], "x", "y");
  vutils::ExpressionParser<Dim> ux(settings["sol_x"], "x", "y");
  vutils::ExpressionParser<Dim> uy(settings["sol_y"], "x", "y");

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

  const auto meshes = getPolyMeshes(n_lvls);

  std::vector<double> L2_errors, DG_errors, h_vec;
  std::cout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); ++i) {
    const auto info = solveAndComputeError(
        meshes[i], order, output_path, i, export_vtk, force, u_ex);
    L2_errors.push_back(info.errL2);
    DG_errors.push_back(info.errDG);
    h_vec.push_back(info.h);
    std::cout << "Mesh " << i + 1 << ": h=" << info.h << "  L2=" << info.errL2
              << "  DG=" << info.errDG << std::endl;
  }

  postprocessing::printConvergenceTable(
      h_vec, {{"L2", L2_errors}, {"DG", DG_errors}}, output_path,
      "convergence_2d_p" + std::to_string(order) + "_poly");

  Profiler::print();
  return 0;
}
