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
Eigen::MatrixXd computePermutationMatrix(int32_t order) {
  const auto ndof = (order + 1) * (order + 2) / 2;
  std::size_t idx = 0;
  Eigen::MatrixXd P = Eigen::MatrixXd::Zero(ndof, ndof);
  for (int i = 0; i < order + 1; ++i) {
    for (int j = 0; j < order + 1; ++j) {
      if (i + j > order) {
        continue;
      }
      const auto p = monomial::getLinearIndex<2, int32_t>({i, j});
      P(idx, p) = 1.0;
      idx++;
    }
  }
  return P;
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
  auto uv = u * v;
  auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_IA = fe::inner(fe::n(u), fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = fe::inner(fe::n(u), fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = gamma * u * fe::neigh(v);

  dofs::DofHandler dof_handler(mesh);

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, dof_handler, std::tuple(&gradugradv, &uv),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  const auto Aloc = io::readCSVToEigenMatrix(path + "A_loc.txt");
  const auto Mloc = io::readCSVToEigenMatrix(path + "Mprj_loc.txt");
  const auto IAloc = io::readCSVToEigenMatrix(path + "IA_loc_self.txt");
  const auto SAloc = io::readCSVToEigenMatrix(path + "SA_loc_self.txt");

  const auto ndof = (order + 1) * (order + 2) / 2;
  // recover the Matlab permutation
  const auto P = internal::computePermutationMatrix(order);

  std::cout << std::setprecision(17) << std::scientific;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    // ////////////////////////////////////////////////////////////
    // Volume integrals
    // ////////////////////////////////////////////////////////////
    const auto& I = integrator_simplexify.getIntegrals();

    Eigen::Map<const Eigen::MatrixXd> A(&I(0, 0, 0), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> Aref(
        &Aloc(0, cell_id * ndof), ndof, ndof);
    const auto errMatA = A - P.transpose() * Aref * P;
    const auto errA = errMatA.cwiseAbs().maxCoeff();
    EXPECT_NEAR(errA, 0.0, 1e-13);

    Eigen::Map<const Eigen::MatrixXd> M(&I(0, 0, 1), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> Mref(
        &Mloc(0, cell_id * ndof), ndof, ndof);
    const auto errMatM = M - P.transpose() * Mref * P;
    const auto errM = errMatM.cwiseAbs().maxCoeff();
    EXPECT_NEAR(errM, 0.0, 1e-15);

    // ////////////////////////////////////////////////////////////
    // Face integrals
    // ////////////////////////////////////////////////////////////

    const auto& IF = integrator_simplexify.getFaceIntegrals();
    Eigen::Map<const Eigen::MatrixXd> IA(&IF(0, 0, 0), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> IAref(
        &IAloc(0, cell_id * ndof), ndof, ndof);
    const auto errMatIA = IA - P.transpose() * IAref * P;
    const auto errIA = errMatIA.cwiseAbs().maxCoeff();
    EXPECT_NEAR(errIA, 0.0, 1e-13);

    Eigen::Map<const Eigen::MatrixXd> SA(&IF(0, 0, 1), ndof, ndof);
    Eigen::Map<const Eigen::MatrixXd> SAref(
        &SAloc(0, cell_id * ndof), ndof, ndof);
    const auto errMatSA = SA - P.transpose() * SAref * P;
    const auto errSA = errMatSA.cwiseAbs().maxCoeff();
    EXPECT_NEAR(errSA, 0.0, 1e-13);

    // ////////////////////////////////////////////////////////////
    // Face integrals neighbor
    // ////////////////////////////////////////////////////////////

    const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
    const auto cell_id_str = std::to_string(cell_id);
    const auto IAnloc =
        io::readCSVToEigenMatrix(path + "IAn_loc_" + cell_id_str + ".txt");
    const auto SAnloc =
        io::readCSVToEigenMatrix(path + "SAn_loc_" + cell_id_str + ".txt");
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      Eigen::Map<const Eigen::MatrixXd> IAn(&IFn(0, 0, 2, ni), ndof, ndof);
      Eigen::Map<const Eigen::MatrixXd> IAnref(
          &IAnloc(0, ni * ndof), ndof, ndof);
      const auto errMatIAn = IAn - P.transpose() * IAnref * P;
      const auto errIAn = errMatIAn.cwiseAbs().maxCoeff();
      EXPECT_NEAR(errIAn, 0.0, 1e-13);
      Eigen::Map<const Eigen::MatrixXd> SAn(&IFn(0, 0, 3, ni), ndof, ndof);
      Eigen::Map<const Eigen::MatrixXd> SAnref(
          &SAnloc(0, ni * ndof), ndof, ndof);
      const auto errMatSAn = SAn - P.transpose() * SAnref * P;
      const auto errSAn = errMatSAn.cwiseAbs().maxCoeff();
      EXPECT_NEAR(errSAn, 0.0, 1e-13);
    }
  }
}

}  // namespace vulpes
