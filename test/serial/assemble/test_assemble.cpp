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

#include <iostream>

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
  const auto ndof = (order + 1) * (order + 2) / 2;
  std::size_t idx = 0;
  Eigen::VectorXi p(ndof);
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

TEST(AssembleTest, Test2D_DG) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  const int32_t order = 2;
  //
  const std::string path = "/workspaces/vulpes/test/data/";
  //
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "Mesh_P_20.vtk");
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

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, dof_handler, std::tuple(&stiff, &mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));

  assemble::WeakFormIntegratorQFree integrator_qfree(
      mesh, dof_handler, std::tuple(&stiff, &mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  const auto Aloc = io::readCSVToEigenMatrix(path + "A_loc.txt");
  const auto Mloc = io::readCSVToEigenMatrix(path + "Mprj_loc.txt");
  const auto rhsloc = io::readCSVToEigenMatrix(path + "F_loc.txt");
  const auto IAloc = io::readCSVToEigenMatrix(path + "IA_loc_self.txt");
  const auto SAloc = io::readCSVToEigenMatrix(path + "SA_loc_self.txt");
  const auto rhslocF = io::readCSVToEigenMatrix(path + "F_loc_bnd.txt");

  const auto ndof = (order + 1) * (order + 2) / 2;
  // recover the Matlab permutation
  const auto P = internal::computePermutationMatrix(order);

  std::cout << std::setprecision(17) << std::scientific;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    integrator_qfree.integrate(cell_id);
    // ////////////////////////////////////////////////////////////
    // Volume integrals
    // ////////////////////////////////////////////////////////////
    const auto& I = integrator_simplexify.getIntegrals();
    const auto& Iqfree = integrator_qfree.getIntegrals();

    Eigen::Map<const Eigen::MatrixXd> A(&I(0, 0, 0), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> Aqfree(&Iqfree(0, 0, 0), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> Aref(
        &Aloc(0, cell_id * ndof), ndof, ndof);
    EXPECT_NEAR((A - Aqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    internal::compare(A, Aref, P, 1e-13);

    Eigen::Map<const Eigen::MatrixXd> M(&I(0, 0, 1), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> Mqfree(&Iqfree(0, 0, 1), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> Mref(
        &Mloc(0, cell_id * ndof), ndof, ndof);
    EXPECT_NEAR((M - Mqfree).cwiseAbs().maxCoeff(), 0.0, 1e-15);
    internal::compare(M, Mref, P, 1e-15);

    const auto& rhs = integrator_simplexify.getRhsIntegrals();
    const auto errrhs = (P.transpose() * rhs.col(0)) - rhsloc.col(cell_id);
    EXPECT_NEAR(errrhs.cwiseAbs().maxCoeff(), 0.0, 3e-16);

    // ////////////////////////////////////////////////////////////
    // Face integrals
    // ////////////////////////////////////////////////////////////

    const auto& IF = integrator_simplexify.getFaceIntegrals();
    const auto& IFqfree = integrator_qfree.getFaceIntegrals();
    Eigen::Map<const Eigen::MatrixXd> IA(&IF(0, 0, 0), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> IAqfree(&IFqfree(0, 0, 0), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> IAref(
        &IAloc(0, cell_id * ndof), ndof, ndof);
    EXPECT_NEAR((IA - IAqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    internal::compare(IA, IAref, P, 1e-13);

    Eigen::Map<const Eigen::MatrixXd> SA(&IF(0, 0, 1), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> SAqfree(&IFqfree(0, 0, 1), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> SAref(
        &SAloc(0, cell_id * ndof), ndof, ndof);
    EXPECT_NEAR((SA - SAqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    internal::compare(SA, SAref, P, 1e-13);

    const auto& rhsF = integrator_simplexify.getRhsFaceIntegrals();
    const auto errrhsF = (P.transpose() * rhsF.col(0)) - rhslocF.col(cell_id);
    EXPECT_NEAR(errrhsF.cwiseAbs().maxCoeff(), 0.0, 4e-14);

    // ////////////////////////////////////////////////////////////
    // Face integrals neighbor
    // ////////////////////////////////////////////////////////////

    const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
    const auto& IFn_qfree = integrator_qfree.getFaceIntegralsNeigh();
    const auto cell_id_str = std::to_string(cell_id);
    const auto IAnloc =
        io::readCSVToEigenMatrix(path + "IAn_loc_" + cell_id_str + ".txt");
    const auto SAnloc =
        io::readCSVToEigenMatrix(path + "SAn_loc_" + cell_id_str + ".txt");
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      Eigen::Map<const Eigen::MatrixXd> IAn(&IFn(0, 0, 2, ni), ndof, ndof);
      Eigen::Map<const Eigen::MatrixXd> IAn_qfree(
          &IFn_qfree(0, 0, 2, ni), ndof, ndof);
      Eigen::Map<const Eigen::MatrixXd> IAnref(
          &IAnloc(0, ni * ndof), ndof, ndof);
      EXPECT_NEAR((IAn - IAn_qfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
      internal::compare(IAn, IAnref, P, 1e-13);
      //
      Eigen::Map<const Eigen::MatrixXd> SAn(&IFn(0, 0, 3, ni), ndof, ndof);
      Eigen::Map<const Eigen::MatrixXd> SAn_qfree(
          &IFn_qfree(0, 0, 3, ni), ndof, ndof);
      Eigen::Map<const Eigen::MatrixXd> SAnref(
          &SAnloc(0, ni * ndof), ndof, ndof);
      EXPECT_NEAR((SAn - SAn_qfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
      internal::compare(SAn, SAnref, P, 1e-13);
    }
  }
}

}  // namespace vulpes
