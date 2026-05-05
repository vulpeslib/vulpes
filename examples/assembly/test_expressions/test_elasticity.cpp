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
#include <iomanip>
#include <iostream>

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
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/postprocessing/err_order.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;

constexpr std::size_t Dim = 2;
constexpr bool convergence = false;

struct ProbInfo {
  double errL2;
  double errL2int;
  double errH1;
  double h;
};

ProbInfo solveProblem(const auto& mesh, int order) {
    std::cout << std::scientific << std::setprecision(17);

    using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
    FeSpace fe_space(order);
    fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
    fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
    const double lambda_par = 2.0;
    const double mu_par = 1.0;
    fe::FeExpressionConstant<Dim> lambda(lambda_par);
    fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_par);
    fe::FeExpressionConstant<Dim> lambda_plus_twice_mu(lambda_par + 2.0 * mu_par);
    fe::FeExpressionConstant<Dim> half(0.5);
    auto gamma = assemble::dg::createPenaltyExpressionKb<Dim>(order, 10.0);
    fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
      return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
    });

    fe::FeExpressionFunctionWrapper<Dim, Dim> force(
        [](const auto& pt) {
          constexpr double pi = M_PI;
          constexpr double pi2 = M_PI * M_PI;
          const auto x = pt[0];
          const auto y = pt[1];
          return Eigen::Vector2d{
              2 * pi2 * (2 * std::cos(2 * pi * x) - 1) * std::sin(2 * pi * y),
              2 * pi2 * std::sin(2 * pi * x) * (1 - 2 * std::cos(2 * pi * y))};
        },
        order);

    fe::FeExpressionFunctionWrapper<Dim, Dim> u_ex(
        [](const auto& pt) {
          constexpr double pi = M_PI;
          const auto x = pt[0];
          const auto y = pt[1];
          return Eigen::Vector2d{
              -std::sin(pi * x) * std::sin(pi * x) * std::sin(2 * pi * y),
              std::sin(pi * y) * std::sin(pi * y) * std::sin(2 * pi * x)};
        },
        order);

    auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                    lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));

    auto n = fe::normal(fe_space);
    auto wf_IT = bc * (twice_mu * fe::inner(fe::symgrad(u), fe::outer(v, n)) +
                      lambda * (fe::trsymgrad(u) * fe::inner(v, n)));
    auto wf_S = gamma * (lambda_plus_twice_mu * fe::inner(u, v));
    auto wf_ITn =
        half * (twice_mu * fe::inner(fe::symgrad(u), fe::outer(fe::neigh(v), n)) +
                lambda * (fe::trsymgrad(u) * fe::inner(fe::neigh(v), n)));

    auto wf_F = fe::inner(force, v);
    auto wf_u_ex = fe::inner(u_ex, v);

    // `ondiag` is not strictly needed, it just makes simplixification integrals
    // faster by signaling to compute only the diagonal blocks of the matrix
    // It has no effect if you employ qfree integration
    auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));
    auto wf_Sn = -(gamma * (lambda_plus_twice_mu * fe::inner(u, fe::neigh(v))));

    const Eigen::Index ndof_comp = fe_space.getBasis().size();

    dofs::DofHandler dof_handler(mesh);
    dof_handler.distributeDofs(fe_space);
    assemble::CellManager cell_manager(mesh, fe_space);
    la::SparseMatrix system_matrix(dof_handler, la::SparseMatrix::Block, Dim);
    la::SparseMatrix system_matrix_M(dof_handler, la::SparseMatrix::Block, Dim);
    la::SparseMatrix system_matrix_DG(dof_handler, la::SparseMatrix::Block, Dim);
    
    la::SparseMatrix Mat_IT(dof_handler, la::SparseMatrix::Block, Dim);
    la::SparseMatrix Mat_S(dof_handler, la::SparseMatrix::Block, Dim);
    la::SparseMatrix Mat_ITn(dof_handler, la::SparseMatrix::Block, Dim);  
    la::SparseMatrix Mat_Sn(dof_handler, la::SparseMatrix::Block, Dim);

    la::Vector force_vec(dof_handler, Dim);
    la::Vector u_ex_vec(dof_handler, Dim);

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_u_ex),
        std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));


    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {

      PROFILE(int_simplexify.integrate(cell_id));


      const auto cell_id_str = std::to_string(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();

      {
        const auto Aloc = int_simplexify.getIntegral(&wf_stiff);
        system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
        system_matrix_DG.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      }

      {

        const auto Mloc = int_simplexify.getIntegral(&wf_mass);
        system_matrix_M.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      }

      const auto Floc = int_simplexify.getIntegral(&wf_F);
      force_vec.insertValuesBlocked(Floc.data(), ii, ndof_comp);
      const auto Uex_loc = int_simplexify.getIntegral(&wf_u_ex);
      u_ex_vec.insertValuesBlocked(Uex_loc.data(), ii, ndof_comp);

      /////////////////////////////////////////////////////////////////////////

      {
        const auto Aloc = int_simplexify.getIntegral(&wf_IT);
        // Print Aloc for the first cell
        if (!convergence && cell_id == 0) {
          std::cout << std::setprecision(4);
          std::cout << "IT for cell " << cell_id << ":\n" << Aloc << std::endl;
        }
        system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
        system_matrix.insertValuesBlocked(
            Aloc.data(), ii, ii, ndof_comp, la::RowMajor);
        Mat_IT.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
        Mat_IT.insertValuesBlocked(
            Aloc.data(), ii, ii, ndof_comp, la::RowMajor);
      }

      {
        const auto Mloc = int_simplexify.getIntegral(&wf_S);
        if (!convergence && cell_id == 0) {
          std::cout << std::setprecision(4);
          std::cout << "S for cell " << cell_id << ":\n" << Mloc << std::endl;
        }
        system_matrix.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
        system_matrix_DG.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);

        Mat_S.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      }

      /////////////////////////////////////////////////////////////////////////

      for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
        const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
        const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
        {

          const auto ITn = int_simplexify.getIntegral(&wf_ITn, ni);
          if (!convergence && cell_id == 0 && ni == 0) {
            std::cout << std::setprecision(4);
            std::cout << "ITn for cell " << cell_id << " and neigh " << ni
                      << ":\n" << ITn << std::endl;
          }
          system_matrix.insertValuesBlocked(ITn.data(), iin, ii, ndof_comp);
          system_matrix.insertValuesBlocked(
              ITn.data(), ii, iin, ndof_comp, la::RowMajor);

          Mat_ITn.insertValuesBlocked(ITn.data(), iin, ii, ndof_comp);
          Mat_ITn.insertValuesBlocked(
              ITn.data(), ii, iin, ndof_comp, la::RowMajor);
        }
        {
          const auto Sn = int_simplexify.getIntegral(&wf_Sn, ni);
          if (!convergence && cell_id == 0 && ni == 0) {
            std::cout << std::setprecision(4);
            std::cout << "Sn for cell " << cell_id << " and neigh " << ni
                      << ":\n" << Sn << std::endl;
          }
          system_matrix.insertValuesBlocked(Sn.data(), iin, ii, ndof_comp);
          system_matrix_DG.insertValuesBlocked(Sn.data(), iin, ii, ndof_comp);

          Mat_Sn.insertValuesBlocked(Sn.data(), iin, ii, ndof_comp);
        }
      }
    }

    system_matrix.compress();
    system_matrix_M.compress();
    system_matrix_DG.compress();

    Mat_IT.compress();
    Mat_S.compress();
    Mat_ITn.compress();
    Mat_Sn.compress();

    if (!convergence) {
      std::cout << "Matrix IT:\n";
      Mat_IT.print();
      std::cout << "Matrix S:\n";
      Mat_S.print();
      std::cout << "Matrix ITn:\n";
      Mat_ITn.print();
      std::cout << "Matrix Sn:\n";
      Mat_Sn.print();
    }


    force_vec.compress();
    u_ex_vec.compress();

    la::Vector solution(dof_handler, Dim);
    la::Vector u_ex_modal(dof_handler, Dim);
    la::Vector force_modal(dof_handler, Dim);
    {
      la::LinearSolver solver(
          la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
      solver.setOperators(system_matrix);
      solver.solve(force_vec, solution);
    }
    {
      la::LinearSolver solver(
          la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
      solver.setOperators(system_matrix_M);
      solver.solve(u_ex_vec, u_ex_modal);
    }
    {
      la::LinearSolver solver(
          la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
      solver.setOperators(system_matrix_M);
      solver.solve(force_vec, force_modal);
    }
    // Compute h
    double h = 0;
    for (const auto& cell_ptr : cell_manager.getCells()) {
      h = std::max(h, cell_ptr->diameter());
    }
    const auto errL2 = assemble::dg::computeError(
        dof_handler, solution, u_ex_modal, system_matrix_M);
    const auto errH1 = assemble::dg::computeError(
        dof_handler, solution, u_ex_modal, system_matrix_DG);
    std::cout << "errL2: " << errL2 << std::endl;
    std::cout << "errH1: " << errH1 << std::endl;
    return ProbInfo{.errL2 = errL2, .errL2int = 0.0, .errH1 = errH1, .h = h};
}

int main(int argc, char* argv[]) {
  
  mpi::MpiHandle::init(&argc, &argv);
  const index_t order = std::atoi(argv[1]);
  if (convergence) {

    std::cout << "Running convergence test..." << std::endl;
    std::vector<double> h_vec;
    std::vector<double> errL2_vec;
    std::vector<double> errH1_vec;  

    for (double n_lvls = 1; n_lvls <= 4; ++n_lvls) {
      const auto mesh = geometry::mesh2d::rectangle<double, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n_lvls, n_lvls}, true);
      const auto info = solveProblem(mesh, order);
      std::cout << "Order: " << order << ", errL2: " << info.errL2
                << ", errH1: " << info.errH1 << ", h: " << info.h
                << std::endl;

      h_vec.push_back(info.h);
      errL2_vec.push_back(info.errL2);
      errH1_vec.push_back(info.errH1);
    }

    // Print table and compute orders
    const auto L2_conv_orders = postprocessing::computeOrder(errL2_vec, h_vec);
    const auto H1_conv_orders = postprocessing::computeOrder(errH1_vec, h_vec);

    // Set 3 digits for h and errors
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\nConvergence results:\n";

    constexpr int w_h = 10;
    constexpr int w_err = 16;
    constexpr int w_ord = 12;

    std::cout << std::left
              << std::setw(w_h) << "h"
              << std::setw(w_err) << "L2 Error"
              << std::setw(w_err) << "H1 Error"
              << std::setw(w_ord) << "L2 Order"
              << std::setw(w_ord) << "H1 Order"
              << "\n";

    std::cout << std::right;
    for (size_t i = 0; i < h_vec.size(); ++i) {
      std::cout << std::setw(w_h) << h_vec[i]
                << std::setw(w_err) << errL2_vec[i]
                << std::setw(w_err) << errH1_vec[i]
                << std::setw(w_ord) << L2_conv_orders[i]
                << std::setw(w_ord) << H1_conv_orders[i]
                << "\n";
    }
  } else {

    std::cout << "Running single integration test..." << std::endl;
    std::cout << "order: " << order << std::endl;

    const auto info = solveProblem(
        geometry::mesh2d::rectangle<double, index_t>(
            {0.0, 0.0}, {1.0, 1.0}, {5, 5}, true),
        order);
  
  }
  return 0;
}
