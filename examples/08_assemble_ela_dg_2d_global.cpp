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
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

int main(int argc, char* argv[]) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  mpi::MpiHandle::init(&argc, &argv);
  //

  const index_t order = std::atoi(argv[1]);
  const std::string nel = std::string(argv[2]);

  std::cout << "order: " << order << std::endl;
  std::cout << "nel: " << nel << std::endl;

  //
  const std::string path = "/workspaces/vulpes/test/data/";
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      path + "mesh/Mesh_P_" + nel + ".vtk");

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

  const Eigen::Index ndof = fe_space.getBasis().size() * Dim;
  const Eigen::Index ndof_comp = fe_space.getBasis().size();

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);
  la::SparseMatrix system_matrix(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix system_matrix_M(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix system_matrix_DG(dof_handler, la::SparseMatrix::Block, Dim);
  la::Vector force_vec(dof_handler, Dim);
  la::Vector u_ex_vec(dof_handler, Dim);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_u_ex),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    if (cell_id % 100 == 0) {
      std::cout << "cell_id" << cell_id << std::endl;
    }
    PROFILE(int_simplexify.integrate(cell_id));
    PROFILE(int_qfree.integrate(cell_id));

    const auto cell_id_str = std::to_string(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_stiff);
      const auto Alocq = int_qfree.getIntegral(&wf_stiff);
      const double err1 = (Alocq - Aloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-10);

      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      system_matrix_DG.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_mass);
      const auto Mlocq = int_qfree.getIntegral(&wf_mass);
      const double err1 = (Mlocq - Mloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-10);
      system_matrix_M.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
    }

    const auto Floc = int_simplexify.getIntegral(&wf_F);
    force_vec.insertValuesBlocked(Floc.data(), ii, ndof_comp);
    const auto Uex_loc = int_simplexify.getIntegral(&wf_u_ex);
    u_ex_vec.insertValuesBlocked(Uex_loc.data(), ii, ndof_comp);

    /////////////////////////////////////////////////////////////////////////

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_IT);
      const auto Alocq = int_qfree.getIntegral(&wf_IT);
      const double err1 = (Alocq - Aloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-10);

      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp, true);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_S);
      const auto Mlocq = int_qfree.getIntegral(&wf_S);
      const double err1 = (Mloc - Mlocq).cwiseAbs().maxCoeff();
      assert(err1 < 1e-10);

      system_matrix.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      system_matrix_DG.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
    }

    /////////////////////////////////////////////////////////////////////////

    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      {
        const auto ITn = int_simplexify.getIntegral(&wf_ITn, ni);
        const auto ITnq = int_qfree.getIntegral(&wf_ITn, ni);
        const double err1 = (ITn - ITnq).cwiseAbs().maxCoeff();
        assert(err1 < 1e-10);

        system_matrix.insertValuesBlocked(ITn.data(), ii, iin, ndof_comp);
        system_matrix.insertValuesBlocked(ITn.data(), iin, ii, ndof_comp, true);
      }
      {
        const auto Sn = int_simplexify.getIntegral(&wf_Sn, ni);
        const auto Snq = int_qfree.getIntegral(&wf_Sn, ni);
        const double err1 = (Sn - Snq).cwiseAbs().maxCoeff();
        assert(err1 < 1e-10);

        system_matrix.insertValuesBlocked(Sn.data(), ii, iin, ndof_comp);
        system_matrix_DG.insertValuesBlocked(Sn.data(), ii, iin, ndof_comp);
      }
    }
  }

  system_matrix.compress();
  system_matrix_M.compress();
  system_matrix_DG.compress();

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

  const auto errL2 = assemble::dg::computeError(
      dof_handler, solution, u_ex_modal, system_matrix_M);
  const auto errH1 = assemble::dg::computeError(
      dof_handler, solution, u_ex_modal, system_matrix_DG);
  std::cout << "errL2: " << errL2 << std::endl;
  std::cout << "errH1: " << errH1 << std::endl;

  // {
  //   geometry::MeshExporter exporter(mesh);
  //   exporter.attachVertexData(
  //       "force", postprocessing::projectSolution(
  //                    dof_handler, cell_manager, force_modal));
  //   exporter.attachVertexData(
  //       "u_ex",
  //       postprocessing::projectSolution(dof_handler, cell_manager,
  //       u_ex_modal));
  //   exporter.attachVertexData(
  //       "u",
  //       postprocessing::projectSolution(dof_handler, cell_manager,
  //       solution));
  //   exporter.save("Force.vtu");
  // }

  // {
  //   geometry::MeshExporterSubmesh exporter(mesh, 20);
  //   exporter.attachVertexData(
  //       "force", postprocessing::projectSolutionSubmesh(
  //                    exporter, dof_handler, cell_manager, force_modal));
  //   exporter.attachVertexData(
  //       "u_ex", postprocessing::projectSolutionSubmesh(
  //                   exporter, dof_handler, cell_manager, u_ex_modal));
  //   exporter.attachVertexData(
  //       "u", postprocessing::projectSolutionSubmesh(
  //                exporter, dof_handler, cell_manager, solution));
  //   exporter.save("ForceSubmesh.vtu");
  // }

  return 0;
}
