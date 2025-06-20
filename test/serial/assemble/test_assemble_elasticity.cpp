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

TEST(AssembleTest, Test2D_DG_ElasticityLocal) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  //
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");
  const index_t order = 1;
  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  fe::FeExpressionConstant<Dim> lambda(1.0);
  fe::FeExpressionConstant<Dim> twice_mu(1.0);
  fe::FeExpressionConstant<Dim> lambda_plus_twice_mu(2.0);
  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));

  auto n = fe::normal(fe_space);
  auto wf_IT = twice_mu * fe::inner(fe::symgrad(u), fe::outer(v, n)) +
               lambda * (fe::trsymgrad(u) * fe::inner(v, n));
  auto wf_S = lambda_plus_twice_mu * fe::inner(u, v);
  auto wf_ITn =
      twice_mu * fe::inner(fe::symgrad(u), fe::outer(fe::neigh(v), n)) +
      lambda * (fe::trsymgrad(u) * fe::inner(fe::neigh(v), n));

  // `ondiag` is not strictly needed, it just makes simplixification integrals
  // faster by signaling to compute only the diagonal blocks of the matrix
  // It has no effect if you employ qfree integration
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));
  auto wf_Sn = lambda_plus_twice_mu * fe::inner(u, fe::neigh(v));

  const Eigen::Index ndof = fe_space.getBasis().size() * Dim;

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_simplexify.integrate(cell_id);
    int_qfree.integrate(cell_id);

    const auto cell_id_str = std::to_string(cell_id);

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_stiff);
      const auto Alocq = int_qfree.getIntegral(&wf_stiff);
      const double err1 = (Alocq - Aloc).cwiseAbs().maxCoeff();
      const auto Aloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/A_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Aloc_ref - Aloc).cwiseAbs().maxCoeff();
      EXPECT_NEAR(err1, 0.0, 1e-14);
      EXPECT_NEAR(err2, 0.0, 1e-14);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_mass);
      const auto Mlocq = int_qfree.getIntegral(&wf_mass);
      const double err1 = (Mlocq - Mloc).cwiseAbs().maxCoeff();
      const auto Mloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/M_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Mloc_ref - Mloc).cwiseAbs().maxCoeff();
      EXPECT_NEAR(err1, 0.0, 1e-14);
      EXPECT_NEAR(err2, 0.0, 1e-14);
    }

    /////////////////////////////////////////////////////////////////////////

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_IT);
      const auto Alocq = int_qfree.getIntegral(&wf_IT);
      const double err1 = (Alocq - Aloc).cwiseAbs().maxCoeff();
      const auto Aloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/IT_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Aloc_ref - Aloc).cwiseAbs().maxCoeff();
      EXPECT_NEAR(err1, 0.0, 1e-14);
      EXPECT_NEAR(err2, 0.0, 1e-14);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_S);
      const auto Mlocq = int_qfree.getIntegral(&wf_S);
      const double err1 = (Mloc - Mlocq).cwiseAbs().maxCoeff();
      const auto Mloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/S_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Mloc_ref - Mloc).cwiseAbs().maxCoeff();
      EXPECT_NEAR(err1, 0.0, 1e-14);
      EXPECT_NEAR(err2, 0.0, 1e-14);
    }

    /////////////////////////////////////////////////////////////////////////

    const auto ITn_ref_all = io::readCSVToEigenMatrix(
        path + "elasticity/ITn_loc_ela_" + cell_id_str + ".txt");
    const auto Sn_ref_all = io::readCSVToEigenMatrix(
        path + "elasticity/Sn_loc_ela_" + cell_id_str + ".txt");
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      {
        const auto ITn = int_simplexify.getIntegral(&wf_ITn, ni);
        const auto ITnq = int_qfree.getIntegral(&wf_ITn, ni);
        Eigen::Map<const Eigen::MatrixXd> ITn_ref{
            ITn_ref_all.data() + ndof * ndof * ni, ndof, ndof};
        const double err1 = (ITn - ITnq).cwiseAbs().maxCoeff();
        const double err2 = (ITn - ITn_ref).cwiseAbs().maxCoeff();
        EXPECT_NEAR(err1, 0.0, 1e-14);
        EXPECT_NEAR(err2, 0.0, 1e-14);
      }
      {
        const auto Sn = int_simplexify.getIntegral(&wf_Sn, ni);
        const auto Snq = int_qfree.getIntegral(&wf_Sn, ni);
        Eigen::Map<const Eigen::MatrixXd> Sn_ref{
            Sn_ref_all.data() + ndof * ndof * ni, ndof, ndof};
        const double err1 = (Sn - Snq).cwiseAbs().maxCoeff();
        const double err2 = (Sn - Sn_ref).cwiseAbs().maxCoeff();
        EXPECT_NEAR(err1, 0.0, 1e-14);
        EXPECT_NEAR(err2, 0.0, 1e-14);
      }
    }
  }
}

}  // namespace vulpes
