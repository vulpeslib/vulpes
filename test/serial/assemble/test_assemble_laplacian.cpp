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
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {

namespace internal {
// in Matlab monomials are ordered in tensor order
// instead we order them by exponent sum
// here we compute the permutation matrix of this correspondence
Eigen::PermutationMatrix<-1, -1> computePermutationMatrix(int32_t order) {
  const auto ndof_loc = (order + 1) * (order + 2) / 2;
  std::size_t idx = 0;
  Eigen::VectorXi p(ndof_loc);
  for (int i = 0; i < order + 1; ++i) {
    for (int j = 0; j < order + 1; ++j) {
      if (i + j > order) {
        continue;
      }
      p(idx++) = monomial::getLinearIndex<2, int32_t>({i, j});
    }
  }
  Eigen::PermutationMatrix<-1, -1> P;
  P.indices() = p;
  return P;
}

Eigen::MatrixXd applyMatPermutation(
    const double* data, const Eigen::PermutationMatrix<-1, -1>& P) {
  const auto ndof_loc = P.size();
  Eigen::Map<const Eigen::MatrixXd> Aloc(data, ndof_loc, ndof_loc);
  return P.transpose() * Aloc * P;
}

Eigen::VectorXd applyVecPermutation(
    const double* data, const Eigen::PermutationMatrix<-1, -1>& P) {
  const auto ndof_loc = P.size();
  Eigen::Map<const Eigen::VectorXd> Aloc(data, ndof_loc);
  return P.transpose() * Aloc;
}

void compare(
    const Eigen::MatrixXd& A,
    const Eigen::MatrixXd& B,
    const Eigen::PermutationMatrix<-1, -1>& P,
    double toll) {
  const auto errMat = P.transpose() * A * P - B;
  const auto err = errMat.cwiseAbs().maxCoeff();
  EXPECT_NEAR(err, 0.0, toll);
}
}  // namespace internal

TEST(AssembleTest, Test2D_DG_Local) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  const int32_t order = 2;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  //
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> gamma(10.0);
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) { return 10.0 * (pt[0] * pt[1]); });
  auto n = fe::normal(fe_space);
  auto stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = gamma * u * fe::neigh(v);
  auto wf_F_bnd = force * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  dofs::DofHandler dof_handler(mesh);
  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&stiff, &mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));

  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&stiff, &mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  const auto mat_path = path + "/laplacian/";
  const auto Aloc = io::readCSVToEigenMatrix(mat_path + "A_loc.txt");
  const auto Mloc = io::readCSVToEigenMatrix(mat_path + "Mprj_loc.txt");
  const auto rhsloc = io::readCSVToEigenMatrix(mat_path + "F_loc.txt");
  const auto IAloc = io::readCSVToEigenMatrix(mat_path + "IA_loc_self.txt");
  const auto SAloc = io::readCSVToEigenMatrix(mat_path + "SA_loc_self.txt");
  const auto rhslocF = io::readCSVToEigenMatrix(mat_path + "F_loc_bnd.txt");

  const auto ndof_loc = (order + 1) * (order + 2) / 2;
  // recover the Matlab permutation
  const auto P = internal::computePermutationMatrix(order);

  std::cout << std::setprecision(17) << std::scientific;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_simplexify.integrate(cell_id);
    int_qfree.integrate(cell_id);
    // ////////////////////////////////////////////////////////////
    // Volume integrals
    // ////////////////////////////////////////////////////////////
    const auto& I = int_simplexify.getIntegrals();
    const auto& Iqfree = int_qfree.getIntegrals();

    Eigen::Map<const Eigen::MatrixXd> A(&I(0, 0, 0), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> Aqfree(
        &Iqfree(0, 0, 0), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> Aref(
        &Aloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    EXPECT_NEAR((A - Aqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    internal::compare(A, Aref, P, 1e-13);

    Eigen::Map<const Eigen::MatrixXd> M(&I(0, 0, 1), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> Mqfree(
        &Iqfree(0, 0, 1), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> Mref(
        &Mloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    EXPECT_NEAR((M - Mqfree).cwiseAbs().maxCoeff(), 0.0, 1e-15);
    internal::compare(M, Mref, P, 1e-15);

    const auto& rhs = int_simplexify.getRhsIntegrals();
    const auto errrhs = (P.transpose() * rhs.col(0)) - rhsloc.col(cell_id);
    EXPECT_NEAR(errrhs.cwiseAbs().maxCoeff(), 0.0, 3e-16);

    // ////////////////////////////////////////////////////////////
    // Face integrals
    // ////////////////////////////////////////////////////////////

    const auto& IF = int_simplexify.getFaceIntegrals();
    const auto& IFqfree = int_qfree.getFaceIntegrals();
    Eigen::Map<const Eigen::MatrixXd> IA(&IF(0, 0, 0), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> IAqfree(
        &IFqfree(0, 0, 0), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> IAref(
        &IAloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    EXPECT_NEAR((IA - IAqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    internal::compare(IA, IAref, P, 1e-13);

    Eigen::Map<const Eigen::MatrixXd> SA(&IF(0, 0, 1), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> SAqfree(
        &IFqfree(0, 0, 1), ndof_loc, ndof_loc);
    Eigen::Map<const Eigen::MatrixXd> SAref(
        &SAloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    EXPECT_NEAR((SA - SAqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    internal::compare(SA, SAref, P, 1e-13);

    const auto& rhsF = int_simplexify.getRhsFaceIntegrals();
    const auto errrhsF = (P.transpose() * rhsF.col(0)) - rhslocF.col(cell_id);
    EXPECT_NEAR(errrhsF.cwiseAbs().maxCoeff(), 0.0, 4e-14);

    // ////////////////////////////////////////////////////////////
    // Face integrals neighbor
    // ////////////////////////////////////////////////////////////

    const auto& IFn = int_simplexify.getFaceIntegralsNeigh();
    const auto& IFn_qfree = int_qfree.getFaceIntegralsNeigh();
    const auto cell_id_str = std::to_string(cell_id);
    const auto IAnloc =
        io::readCSVToEigenMatrix(mat_path + "IAn_loc_" + cell_id_str + ".txt");
    const auto SAnloc =
        io::readCSVToEigenMatrix(mat_path + "SAn_loc_" + cell_id_str + ".txt");
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      Eigen::Map<const Eigen::MatrixXd> IAn(
          &IFn(0, 0, 2, ni), ndof_loc, ndof_loc);
      Eigen::Map<const Eigen::MatrixXd> IAn_qfree(
          &IFn_qfree(0, 0, 2, ni), ndof_loc, ndof_loc);
      Eigen::Map<const Eigen::MatrixXd> IAnref(
          &IAnloc(0, ni * ndof_loc), ndof_loc, ndof_loc);
      EXPECT_NEAR((IAn - IAn_qfree).cwiseAbs().maxCoeff(), 0.0, 2e-14);
      internal::compare(IAn, IAnref, P, 1e-13);
      //
      Eigen::Map<const Eigen::MatrixXd> SAn(
          &IFn(0, 0, 3, ni), ndof_loc, ndof_loc);
      Eigen::Map<const Eigen::MatrixXd> SAn_qfree(
          &IFn_qfree(0, 0, 3, ni), ndof_loc, ndof_loc);
      Eigen::Map<const Eigen::MatrixXd> SAnref(
          &SAnloc(0, ni * ndof_loc), ndof_loc, ndof_loc);
      EXPECT_NEAR((SAn - SAn_qfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
      internal::compare(SAn, SAnref, P, 1e-13);
    }
  }
}

TEST(AssembleTest, Test2D_DG_Global) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");

  const index_t order = 2;
  const auto P = internal::computePermutationMatrix(order);

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpressionKb<Dim>(order, 10.0);
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) { return 10.0 * (pt[0] * pt[1]); }, order);
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = force * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_F),
      std::tuple(&wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA));

  const auto ndof = dof_handler.ndofs();
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(ndof, ndof);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(ndof);
  const Eigen::Index ndof_loc = fe_space.getBasis().size();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_simplexify.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = Eigen::Map<const Eigen::VectorXi>{
        dof_handler.getCellToDof()[cell_id].data(), ndof_loc};
    const auto& I = int_qfree.getIntegrals();
    A(ii, ii) += internal::applyMatPermutation(&I(0, 0, 0), P);
    const auto& IF = int_qfree.getFaceIntegrals();
    A(ii, ii) += internal::applyMatPermutation(&IF(0, 0, 0), P);
    A(ii, ii) += internal::applyMatPermutation(&IF(0, 0, 0), P).transpose();
    A(ii, ii) += internal::applyMatPermutation(&IF(0, 0, 1), P);
    rhs(ii) += internal::applyVecPermutation(
        &int_simplexify.getRhsIntegrals()(0, 0), P);
    rhs(ii) += internal::applyVecPermutation(
        &int_simplexify.getRhsFaceIntegrals()(0, 0), P);

    const auto& IFn = int_simplexify.getFaceIntegralsNeigh();
    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = Eigen::Map<const Eigen::VectorXi>{
          dof_handler.getCellToDof()[neigh_cell_id].data(), ndof_loc};
      A(ii, iin) += internal::applyMatPermutation(&IFn(0, 0, 0, ni), P);
      A(iin, ii) +=
          internal::applyMatPermutation(&IFn(0, 0, 0, ni), P).transpose();
      A(ii, iin) += internal::applyMatPermutation(&IFn(0, 0, 1, ni), P);
    }
  }

  {
    const auto Aglob_ref =
        io::readCSVToEigenMatrix(path + "laplacian/A_glob.txt");
    const double errA = (A - Aglob_ref).cwiseAbs().maxCoeff();
    EXPECT_NEAR(errA, 0.0, 1e-11);
  }

  {
    const auto Fglob_ref =
        io::readCSVToEigenMatrix(path + "laplacian/F_glob.txt");
    const double errF = (rhs - Fglob_ref).cwiseAbs().maxCoeff();
    EXPECT_NEAR(errF, 0.0, 1e-11);
  }
}

TEST(AssembleTest, Test3D_DG_Global) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 3;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  const auto mesh = geometry::mesh3d::readVTU<real_t, index_t>(
      path + "mesh/mesh_tet_384p.vtu");

  const index_t order = 2;

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) {
        return 12.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]) * std::sin(2 * M_PI * pt[2]);
      },
      order);
  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]) *
               std::sin(2 * M_PI * pt[2]);
      },
      order);
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  const auto check = [&](auto wf, index_t nid = 0) {
    const double err =
        (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf, nid))
            .cwiseAbs()
            .maxCoeff();
    EXPECT_NEAR(err, 0.0, 1e-10);
  };

  const auto total_dofs = dof_handler.ndofs();
  const Eigen::Index ndof_loc = fe_space.getBasis().size();
  Eigen::MatrixXd system_matrix = Eigen::MatrixXd::Zero(total_dofs, total_dofs);
  Eigen::VectorXd force_vec = Eigen::VectorXd::Zero(total_dofs);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = Eigen::Map<const Eigen::VectorXi>{
        dof_handler.getCellToDof()[cell_id].data(), ndof_loc};

    system_matrix(ii, ii) += int_qfree.getIntegral(&wf_stiff);
    system_matrix(ii, ii) += int_qfree.getIntegral(&wf_IA);
    system_matrix(ii, ii) += int_qfree.getIntegral(&wf_IA).transpose();
    system_matrix(ii, ii) += int_qfree.getIntegral(&wf_SA);

    force_vec(ii) += int_smplx.getIntegral(&wf_F);
    force_vec(ii) += int_smplx.getIntegral(&wf_F_dirichlet);

    check(&wf_stiff);
    check(&wf_mass);
    check(&wf_IA);
    check(&wf_SA);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = Eigen::Map<const Eigen::VectorXi>{
          dof_handler.getCellToDof()[neigh_cell_id].data(), ndof_loc};

      system_matrix(ii, iin) += int_qfree.getIntegral(&wf_IAn, ni);
      system_matrix(iin, ii) += int_qfree.getIntegral(&wf_IAn, ni).transpose();
      system_matrix(ii, iin) += int_qfree.getIntegral(&wf_SAn, ni);

      check(&wf_IAn, ni);
      check(&wf_SAn, ni);
    }
  }

  const std::string mat_path = path + "/laplacian/";
  const auto test =
      [&mat_path](const auto& mat, const std::string& filename, double tol) {
        Eigen::SparseMatrix<double> system_matrix_F;
        std::cout << "Loading: " << (mat_path + filename) << std::endl;
        Eigen::loadMarket(system_matrix_F, mat_path + filename);
        Eigen::MatrixXd dense_system_matrix_F =
            Eigen::MatrixXd(system_matrix_F);
        const double max = dense_system_matrix_F.cwiseAbs().maxCoeff();
        const double err_system_matrix =
            (dense_system_matrix_F - mat).cwiseAbs().maxCoeff();
        EXPECT_NEAR(err_system_matrix, 0.0, tol * max);
      };
  test(system_matrix, "system_matrix_3D_120_p2.mtx", 1e-8);
  test(force_vec, "rhs_3D_120_p2.mtx", 1e-3);
}

}  // namespace vulpes
