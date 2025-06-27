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
  constexpr std::size_t Dim = 3;
  //
  mpi::MpiHandle::init(&argc, &argv);
  //

  const index_t order = std::atoi(argv[1]);

  std::cout << "order: " << order << std::endl;

  //
  const std::string path = "/workspaces/vulpes/test/data/";
  const auto mesh =
      geometry::mesh3d::readVTU<real_t, index_t>(path + "mesh_tet_48.vtu");

  std::cout << std::scientific << std::setprecision(4);

  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  const double lambda_par = 1.0;
  const double mu_par = 1.0;
  fe::FeExpressionConstant<Dim> lambda(lambda_par);
  fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_par);
  fe::FeExpressionConstant<Dim> lambda_plus_twice_mu(lambda_par + 2.0 * mu_par);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(
      order, 10.0 * (lambda_par + 2 * mu_par) / 2.0);
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });

  fe::FeExpressionFunctionWrapper<Dim, Dim> force(
      [&](const auto& p) {
        constexpr double pi = M_PI;
        return Eigen::Vector3d{
            3 * pi * pi * cos(pi * p[0]) * sin(pi * p[1]) * sin(pi * p[2]) *
                (lambda_par + 2 * mu_par),
            3 * pi * pi * cos(pi * p[1]) * sin(pi * p[0]) * sin(pi * p[2]) *
                (lambda_par + 2 * mu_par),
            3 * pi * pi * cos(pi * p[2]) * sin(pi * p[0]) * sin(pi * p[1]) *
                (lambda_par + 2 * mu_par)};
      },
      7);

  fe::FeExpressionFunctionWrapper<Dim, Dim> u_ex(
      [](const auto& p) {
        constexpr double pi = M_PI;
        return Eigen::Vector3d{
            cos(pi * p[0]) * sin(pi * p[1]) * sin(pi * p[2]),
            sin(pi * p[0]) * cos(pi * p[1]) * sin(pi * p[2]),
            sin(pi * p[0]) * sin(pi * p[1]) * cos(pi * p[2])};
      },
      order);

  auto n = fe::normal(fe_space);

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
  // auto wf_F_bnd_pt1 = IT(v, u_ex);
  auto wf_F_bnd_pt2 = gamma * fe::inner(u_ex, v);
  // auto wf_F_dir_pt1 =
  //     fe::skip<Dim>(wf_F_bnd_pt1, [](const auto& fe_values, const auto&) {
  //       return !fe_values.hasFaceNeigh();
  //     });
  auto wf_F_dir_pt2 =
      fe::skip<Dim>(wf_F_bnd_pt2, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_u_ex = fe::inner(u_ex, v);

  // `ondiag` is not strictly needed, it just makes simplixification integrals
  // faster by signaling to compute only the diagonal blocks of the matrix
  // It has no effect if you employ qfree integration
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));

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
    std::cout << "cell_id" << cell_id << std::endl;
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

  system_matrix.saveAsMatlab("export_stiff_matrix_C.m", "stiff_matrix_C");
  system_matrix_M.saveAsMatlab("export_mass_matrix_C.m", "mass_matrix_C");
  system_matrix_DG.saveAsMatlab("export_dg_matrix_C.m", "dg_matrix_C");

  force_vec.compress();
  u_ex_vec.compress();

  force_vec.saveAsMatlab("export_rhs_C.m", "rhs_C");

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
  //   exporter.save("Ela"+nel+".vtu");
  // }

  return 0;
}
