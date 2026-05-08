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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <string>

#include <unsupported/Eigen/SparseExtra>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {

TEST(AssembleTest, Test2D_DG_ElasticityGlobal) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;

  const index_t order = 2;

  std::cout << "order: " << order << std::endl;

  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  //
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");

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

  // Singles matrices
  la::SparseMatrix A(dof_handler, la::SparseMatrix::Block, Dim),
      M(dof_handler, la::SparseMatrix::Block, Dim),
      IT(dof_handler, la::SparseMatrix::Block, Dim),
      S(dof_handler, la::SparseMatrix::Block, Dim),
      ITn(dof_handler, la::SparseMatrix::Block, Dim),
      Sn(dof_handler, la::SparseMatrix::Block, Dim);

  std::cout << "Starting assembly..." << std::endl;

  la::Vector force_vec(dof_handler, Dim);
  la::Vector u_ex_vec(dof_handler, Dim);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    if (cell_id % 100 == 0) {
      std::cout << "cell_id" << cell_id << std::endl;
    }
    PROFILE(int_simplexify.integrate(cell_id));

    const auto cell_id_str = std::to_string(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_stiff);

      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      system_matrix_DG.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);

      A.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_mass);
      system_matrix_M.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);

      M.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
    }

    const auto Floc = int_simplexify.getIntegral(&wf_F);
    force_vec.insertValuesBlocked(Floc.data(), ii, ndof_comp);

    /////////////////////////////////////////////////////////////////////////

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_IT);

      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      system_matrix.insertValuesBlocked(
          Aloc.data(), ii, ii, ndof_comp, la::RowMajor);

      IT.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_S);

      system_matrix.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      system_matrix_DG.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      S.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
    }

    /////////////////////////////////////////////////////////////////////////

    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      {
        const auto ITn_loc = int_simplexify.getIntegral(&wf_ITn, ni);

        system_matrix.insertValuesBlocked(ITn_loc.data(), iin, ii, ndof_comp);
        system_matrix.insertValuesBlocked(
            ITn_loc.data(), ii, iin, ndof_comp, la::RowMajor);

        ITn.insertValuesBlocked(ITn_loc.data(), iin, ii, ndof_comp);
        ITn.insertValuesBlocked(
            ITn_loc.data(), ii, iin, ndof_comp, la::RowMajor);
      }
      {
        const auto Sn_loc = int_simplexify.getIntegral(&wf_Sn, ni);

        system_matrix.insertValuesBlocked(Sn_loc.data(), iin, ii, ndof_comp);
        system_matrix_DG.insertValuesBlocked(Sn_loc.data(), iin, ii, ndof_comp);
        Sn.insertValuesBlocked(Sn_loc.data(), iin, ii, ndof_comp);
      }
    }
  }

  system_matrix.compress();
  system_matrix_M.compress();
  system_matrix_DG.compress();

  force_vec.compress();
  u_ex_vec.compress();

  // Compress all the matrices
  A.compress();
  M.compress();
  IT.compress();
  S.compress();
  ITn.compress();
  Sn.compress();
  std::cout << "Finished assembly, now comparing with reference matrices..."
            << std::endl;
  // Compare matrices
  la::SparseMatrix A_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix M_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix IT_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix S_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix ITn_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix Sn_ref(dof_handler, la::SparseMatrix::Block, Dim);

  la::Vector force_vec_ref(dof_handler, Dim);
  // Path
  const std::string path_ref = parent_path.string() + "/../../data/elasticity/";
  std::cout << "path" << path_ref << std::endl;
  //

  io::loadMatrixFromFile(A_ref, path_ref + "matrices2D/A_glob.dat");
  io::loadMatrixFromFile(M_ref, path_ref + "matrices2D/M_glob.dat");
  io::loadMatrixFromFile(IT_ref, path_ref + "matrices2D/IT_glob.dat");
  io::loadMatrixFromFile(S_ref, path_ref + "matrices2D/S_glob.dat");
  io::loadMatrixFromFile(ITn_ref, path_ref + "matrices2D/ITn_glob.dat");
  io::loadMatrixFromFile(Sn_ref, path_ref + "matrices2D/Sn_glob.dat");

  io::loadVectorFromFile(force_vec_ref, path_ref + "matrices2D/F_glob.dat");

  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(A, A_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(M, M_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(IT, IT_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(S, S_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(ITn, ITn_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(Sn, Sn_ref));

  EXPECT_TRUE(la::Vector::compareVectors(force_vec, force_vec_ref));
}

TEST(AssembleTest, Test3D_DG_ElasticityGlobal) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 3;

  const index_t order = 1;

  std::cout << "order: " << order << std::endl;

  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";

  std::cout << "path" << path << std::endl;
  const auto mesh =
      geometry::mesh3d::readVTU<real_t, index_t>(path + "mesh/mesh_tet_48.vtu");

  std::cout << std::scientific << std::setprecision(4);

  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  const double lambda_par = 1.0;
  const double mu_par = 1.0;
  fe::FeExpressionConstant<Dim> lambda(lambda_par);
  fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_par);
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
      7);

  auto n = fe::normal(fe_space);

  const auto S_form = [&](auto&& w, auto&& t) {
    return gamma * (fe::inner(w, t) + fe::inner(w, n) * fe::inner(t, n));
  };
  const auto IT_form = [&](auto&& w, auto&& t) {
    return twice_mu * fe::inner(fe::symgrad(w), fe::outer(t, n)) +
           lambda * (fe::trsymgrad(w) * fe::inner(t, n));
  };

  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));

  auto wf_IT = bc * IT_form(u, v);
  auto wf_S = S_form(u, v);
  auto wf_Sn = -S_form(u, fe::neigh(v));
  auto wf_ITn = half * IT_form(u, fe::neigh(v));

  auto wf_F = fe::inner(force, v);
  auto wf_F_bnd = S_form(u_ex, v) - IT_form(v, u_ex);
  auto wf_F_dir =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_u_ex = fe::inner(u_ex, v);

  // `ondiag` is not strictly needed, it just makes simplixification integrals
  // faster by signaling to compute only the diagonal blocks of the matrix
  // It has no effect if you employ qfree integration
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));

  const Eigen::Index ndof_comp = fe_space.getBasis().size();

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);
  la::SparseMatrix system_matrix(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix system_matrix_M(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix system_matrix_DG(dof_handler, la::SparseMatrix::Block, Dim);

  // Singles matrices
  la::SparseMatrix A(dof_handler, la::SparseMatrix::Block, Dim),
      M(dof_handler, la::SparseMatrix::Block, Dim),
      IT(dof_handler, la::SparseMatrix::Block, Dim),
      S(dof_handler, la::SparseMatrix::Block, Dim),
      ITn(dof_handler, la::SparseMatrix::Block, Dim),
      Sn(dof_handler, la::SparseMatrix::Block, Dim);

  la::Vector force_vec(dof_handler, Dim);
  la::Vector u_ex_vec(dof_handler, Dim);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_u_ex),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn, &wf_F_dir));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    if (cell_id % 100 == 0) {
      std::cout << "cell_id" << cell_id << std::endl;
    }
    PROFILE(int_simplexify.integrate(cell_id));

    const auto cell_id_str = std::to_string(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_stiff);

      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      system_matrix_DG.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);

      A.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_mass);
      system_matrix_M.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);

      M.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
    }

    const auto Floc = int_simplexify.getIntegral(&wf_F);
    force_vec.insertValuesBlocked(Floc.data(), ii, ndof_comp);
    const auto Uex_loc = int_simplexify.getIntegral(&wf_u_ex);
    u_ex_vec.insertValuesBlocked(Uex_loc.data(), ii, ndof_comp);

    /////////////////////////////////////////////////////////////////////////

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_IT);

      system_matrix.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
      system_matrix.insertValuesBlocked(
          Aloc.data(), ii, ii, ndof_comp, la::RowMajor);

      IT.insertValuesBlocked(Aloc.data(), ii, ii, ndof_comp);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_S);

      system_matrix.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      system_matrix_DG.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
      S.insertValuesBlocked(Mloc.data(), ii, ii, ndof_comp);
    }

    /////////////////////////////////////////////////////////////////////////

    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      {
        const auto ITn_loc = int_simplexify.getIntegral(&wf_ITn, ni);

        system_matrix.insertValuesBlocked(ITn_loc.data(), iin, ii, ndof_comp);
        system_matrix.insertValuesBlocked(
            ITn_loc.data(), ii, iin, ndof_comp, la::RowMajor);

        ITn.insertValuesBlocked(ITn_loc.data(), iin, ii, ndof_comp);
        ITn.insertValuesBlocked(
            ITn_loc.data(), ii, iin, ndof_comp, la::RowMajor);
      }
      {
        const auto Sn_loc = int_simplexify.getIntegral(&wf_Sn, ni);

        system_matrix.insertValuesBlocked(Sn_loc.data(), iin, ii, ndof_comp);
        system_matrix_DG.insertValuesBlocked(Sn_loc.data(), iin, ii, ndof_comp);
        Sn.insertValuesBlocked(Sn_loc.data(), iin, ii, ndof_comp);
      }
    }
  }

  system_matrix.compress();
  system_matrix_M.compress();
  system_matrix_DG.compress();

  force_vec.compress();
  u_ex_vec.compress();

  // Compress all the matrices
  A.compress();
  M.compress();
  IT.compress();
  S.compress();
  ITn.compress();
  Sn.compress();

  std::cout << "Finished assembly, now comparing with reference matrices..."
            << std::endl;
  // Compare matrices
  la::SparseMatrix A_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix M_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix IT_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix S_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix ITn_ref(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix Sn_ref(dof_handler, la::SparseMatrix::Block, Dim);

  la::Vector force_vec_ref(dof_handler, Dim);

  // Path
  const std::string path_ref = parent_path.string() + "/../../data/elasticity/";
  std::cout << "path" << path_ref << std::endl;
  //
  io::loadMatrixFromFile(A_ref, path_ref + "matrices3D/A_glob.dat");
  io::loadMatrixFromFile(M_ref, path_ref + "matrices3D/M_glob.dat");
  io::loadMatrixFromFile(IT_ref, path_ref + "matrices3D/IT_glob.dat");
  io::loadMatrixFromFile(S_ref, path_ref + "matrices3D/S_glob.dat");
  io::loadMatrixFromFile(ITn_ref, path_ref + "matrices3D/ITn_glob.dat");
  io::loadMatrixFromFile(Sn_ref, path_ref + "matrices3D/Sn_glob.dat");

  io::loadVectorFromFile(force_vec_ref, path_ref + "matrices3D/F_glob.dat");

  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(A, A_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(M, M_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(IT, IT_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(S, S_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(ITn, ITn_ref));
  EXPECT_TRUE(la::SparseMatrix::compareSparseMatrices(Sn, Sn_ref));

  EXPECT_TRUE(la::Vector::compareVectors(force_vec, force_vec_ref));
}

TEST(AssembleTest, Test3D_DG_ElasticityLocal) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 3;

  const index_t order = 3;

  std::cout << "order: " << order << std::endl;

  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";

  std::cout << "path" << path << std::endl;
  const auto mesh =
      geometry::mesh3d::readVTU<real_t, index_t>(path + "mesh/mesh_tet_48.vtu");

  std::cout << std::scientific << std::setprecision(4);

  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  const double lambda_par = 1.0;
  const double mu_par = 1.0;
  fe::FeExpressionConstant<Dim> lambda(lambda_par);
  fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_par);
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
      7);

  auto n = fe::normal(fe_space);

  const auto S_form = [&](auto&& w, auto&& t) {
    return gamma * (fe::inner(w, t) + fe::inner(w, n) * fe::inner(t, n));
  };
  const auto IT_form = [&](auto&& w, auto&& t) {
    return twice_mu * fe::inner(fe::symgrad(w), fe::outer(t, n)) +
           lambda * (fe::trsymgrad(w) * fe::inner(t, n));
  };

  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));

  auto wf_IT = bc * IT_form(u, v);
  auto wf_S = S_form(u, v);
  auto wf_Sn = -S_form(u, fe::neigh(v));
  auto wf_ITn = half * IT_form(u, fe::neigh(v));

  auto wf_F = fe::inner(force, v);
  auto wf_F_bnd = S_form(u_ex, v) - IT_form(v, u_ex);
  auto wf_F_dir =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_u_ex = fe::inner(u_ex, v);

  // `ondiag` is not strictly needed, it just makes simplixification integrals
  // faster by signaling to compute only the diagonal blocks of the matrix
  // It has no effect if you employ qfree integration
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));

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
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn, &wf_F_dir));

  const std::string path_loc_ref = path + "elasticity/matrices_loc3d/";
  std::cout << "Starting local assembly and comparison..." << std::endl;
  std::vector<index_t> cells_id(
      {0, 3, 17});  // Test specific cells for local assembly
  for (const auto& cell_id : cells_id) {
    PROFILE(int_simplexify.integrate(cell_id));

    const auto cell_id_str = std::to_string(cell_id);
    {
      const auto Aloc = int_simplexify.getIntegral(&wf_stiff);
      // read Eigen Matrix
      Eigen::MatrixXd Aloc_ref = io::readCSVToEigenMatrix(
          path_loc_ref + "Aloc_cell_" + cell_id_str + ".txt");

      EXPECT_TRUE(EigenVulpes::compareEigenMatrices(Aloc, Aloc_ref));
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_mass);
      Eigen::MatrixXd Mloc_ref = io::readCSVToEigenMatrix(
          path_loc_ref + "Mloc_cell_" + cell_id_str + ".txt");
      EXPECT_TRUE(EigenVulpes::compareEigenMatrices(Mloc, Mloc_ref));
    }

    {
      const auto Floc = int_simplexify.getIntegral(&wf_F);
      Eigen::VectorXd Floc_ref = io::readCSVToEigenVector(
          path_loc_ref + "Floc_cell_" + cell_id_str + ".txt");
      EXPECT_TRUE(EigenVulpes::compareEigenVectors(Floc, Floc_ref));
    }
    /////////////////////////////////////////////////////////////////////////

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_IT);
      Eigen::MatrixXd ITloc_ref = io::readCSVToEigenMatrix(
          path_loc_ref + "ITloc_cell_" + cell_id_str + ".txt");
      EXPECT_TRUE(EigenVulpes::compareEigenMatrices(Aloc, ITloc_ref));
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_S);
      Eigen::MatrixXd Sloc_ref = io::readCSVToEigenMatrix(
          path_loc_ref + "Sloc_cell_" + cell_id_str + ".txt");
      EXPECT_TRUE(EigenVulpes::compareEigenMatrices(Mloc, Sloc_ref));
    }

    /////////////////////////////////////////////////////////////////////////

    index_t ni = 2;
    {
      const auto ITn_loc = int_simplexify.getIntegral(&wf_ITn, ni);
      Eigen::MatrixXd ITnloc_ref = io::readCSVToEigenMatrix(
          path_loc_ref + "ITnloc_cell_" + cell_id_str + "_ni_" +
          std::to_string(ni) + ".txt");
      EXPECT_TRUE(EigenVulpes::compareEigenMatrices(ITn_loc, ITnloc_ref));
    }
    {
      const auto Sn_loc = int_simplexify.getIntegral(&wf_Sn, ni);
      Eigen::MatrixXd Snloc_ref = io::readCSVToEigenMatrix(
          path_loc_ref + "Snloc_cell_" + cell_id_str + "_ni_" +
          std::to_string(ni) + ".txt");
      EXPECT_TRUE(EigenVulpes::compareEigenMatrices(Sn_loc, Snloc_ref));
    }
  }
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
