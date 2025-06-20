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

// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#include <chrono>
#include <cmath>
#include <iostream>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/timeintegration/thetamethodsolver.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

constexpr std::size_t Dim = 2;
using real_t = double;
using index_t = int32_t;
using namespace vulpes;

auto getPolyMeshes2D(const std::string& base_path) {
  std::vector<geometry::Mesh2D<real_t, index_t>> meshes;
  for (index_t nel : {128, 256, 512, 1024, 2048}) {
    meshes.push_back(
        geometry::mesh2d::read<real_t, index_t>(
            base_path + "Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
};

ProbInfo solveAndComputeError(const auto& mesh, std::size_t order) {
  // Time parameters
  real_t t0 = 0.0;
  real_t t = t0;
  real_t T = 1e-4;
  real_t dt = 1e-6;
  real_t theta = 0.5;

  // FE setup
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10);
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });

  // Forcing and exact solution expressions
  auto force_expr_factory = [order](double t) {
    return fe::FeExpressionFunctionWrapper<Dim>(
        [t](const auto& pt) {
          return 2 * M_PI * M_PI * std::cos(M_PI * pt[0]) *
                 std::cos(M_PI * pt[1]) * std::exp(-t);
        },
        order);
  };

  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [T](const auto& pt) {
        return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) + 2) *
               std::exp(-T);
      },
      order);

  fe::FeExpressionFunctionWrapper<Dim> u0_expr(
      [t0](const auto& pt) {
        return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) + 2) *
               std::exp(-t0);
      },
      order);

  // Weak forms
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto force_expr = force_expr_factory(t0);
  auto wf_F = force_expr * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_0_bnd = u0_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_0_dirichlet =
      fe::skip<Dim>(wf_F_0_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  // FE assembly objects
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // Matrix assembly (as in 03_assemble_lapl_dg_2d.cpp)
  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, cell_manager, std::tuple(&wf_F),
      std::tuple(&wf_IAn, &wf_SAn, &wf_F_0_dirichlet));
  assemble::WeakFormIntegratorQFree integrator_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    integrator_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    const auto& I = integrator_qfree.getIntegrals();
    A.insertValues(&I(0, 0, 0), ii, ii, ndof);
    dGA.insertValues(&I(0, 0, 0), ii, ii, ndof);
    Mprj.insertValues(&I(0, 0, 1), ii, ii, ndof);

    const auto& IFq = integrator_qfree.getFaceIntegrals();
    A.insertValues(&IFq(0, 0, 0), ii, ii, ndof);
    A.insertValues(&IFq(0, 0, 0), ii, ii, ndof, true);
    dGA.insertValues(&IFq(0, 0, 1), ii, ii, ndof);
    A.insertValues(&IFq(0, 0, 1), ii, ii, ndof);

    // If you need neighbor face terms, add them here as in your original code
    const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(&IFn(0, 0, 0, ni), ii, iin, ndof);
      A.insertValues(&IFn(0, 0, 0, ni), iin, ii, ndof, true);
      A.insertValues(&IFn(0, 0, 1, ni), ii, iin, ndof);
      dGA.insertValues(&IFn(0, 0, 1, ni), ii, iin, ndof);
    }
  }

  A.compress();
  dGA.compress();
  Mprj.compress();

  // Project initial condition
  la::Vector u0(dof_handler);
  {
    auto wf_proj = u0_expr * v;
    assemble::WeakFormIntegratorSimplexify integrator_proj(
        mesh, cell_manager, std::tuple(&wf_proj), std::tuple());
    la::Vector rhs_proj(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_proj.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_proj.getRhsIntegrals();
      rhs_proj.insertValues(&rhsloc(0, 0), ii, ndof);
    }
    rhs_proj.compress();
    la::LinearSolver solver_mass(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_mass.setOperators(Mprj);
    solver_mass.solve(rhs_proj, u0);
  }

  // Assemble initial forcing term F at t0
  la::Vector F(dof_handler);
  {
    assemble::WeakFormIntegratorSimplexify integrator_F(
        mesh, cell_manager, std::tuple(&wf_F), std::tuple());
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_F.integrate(cell_id);
      integrator_simplexify.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_F.getRhsIntegrals();
      const auto& rhsloc_bnd = integrator_simplexify.getRhsFaceIntegrals();
      F.insertValues(&rhsloc(0, 0), ii, ndof);
      F.insertValues(&rhsloc_bnd(0, 0), ii, ndof);
    }
    F.compress();
  }

  // --- Initialize the ThetaMethodSolver ---
  timeintegration::ThetaMethodSolver<double> stepper(
      dt, theta, t0, T, Mprj, A, Mprj, u0, F);

  stepper.setSolver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);

  // --- Time-stepping loop ---
  t = t0;
  int nsteps = static_cast<int>((T - t0) / dt);
  for (int step = 0; step < nsteps; ++step) {
    stepper.step();
    t += dt;

    la::Vector F_new(dof_handler);
    auto force_expr_new = force_expr_factory(t);
    fe::FeExpressionFunctionWrapper<Dim> u_exact_expr_new(
        [t](const auto& pt) {
          return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) + 2) *
                 std::exp(-t);
        },
        order);
    auto wf_F_new = force_expr_new * v;
    auto wf_F_bnd_new =
        u_exact_expr_new * (gamma * v - fe::inner(n, fe::grad(v)));
    auto wf_F_dirichlet_new =
        fe::skip<Dim>(wf_F_bnd_new, [](const auto& fe_values, const auto&) {
          return !fe_values.hasFaceNeigh();
        });
    assemble::WeakFormIntegratorSimplexify integrator_F_new(
        mesh, cell_manager, std::tuple(&wf_F_new),
        std::tuple(&wf_F_dirichlet_new));
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_F_new.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_F_new.getRhsIntegrals();
      const auto& rhsloc_bnd = integrator_F_new.getRhsFaceIntegrals();
      F_new.insertValues(&rhsloc(0, 0), ii, ndof);
      F_new.insertValues(&rhsloc_bnd(0, 0), ii, ndof);
    }
    F_new.compress();
    stepper.setForcing(F_new);
  }

  // --- Get the solution at final time ---
  const la::Vector& x = stepper.getSolution();

  // Project exact solution at T
  la::Vector u_exact(dof_handler);
  {
    auto wf_proj = u_exact_expr * v;
    assemble::WeakFormIntegratorSimplexify integrator_proj(
        mesh, cell_manager, std::tuple(&wf_proj), std::tuple());
    la::Vector rhs_proj(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_proj.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_proj.getRhsIntegrals();
      rhs_proj.insertValues(&rhsloc(0, 0), ii, ndof);
    }
    rhs_proj.compress();
    la::LinearSolver solver_mass(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_mass.setOperators(Mprj);
    solver_mass.solve(rhs_proj, u_exact);
  }

  const auto errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
  const auto errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  geometry::MeshExporterSubmesh exporter(mesh, 20);
  typename decltype(exporter)::MeshDataAttachement data;
  data.vertex_data["solution"] = postprocessing::projectSolutionSubmesh(
      exporter, dof_handler, cell_manager, x);
  exporter.setData(data);
  exporter.save("Mesh_P_" + std::to_string(mesh.numCells()) + "_solution.vtu");

  return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  const std::string path = "/workspaces/vulpes/test/data/";
  const auto meshes = getPolyMeshes2D(path);

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  index_t order = 1;
  if (argc > 1) {
    order = std::atoi(argv[1]);
    if (order < 1 || order > 16) {
      order = 1;
    }
  }
  std::cout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
  const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
  std::cout << "L2 convergence orders: " << L2_conv_orders << std::endl;
  std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;

  return 0;
}
